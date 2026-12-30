#!/usr/bin/env python3
"""Deployed Modal Serverless GPU Server for Agentic HALO (Cost-Optimized vLLM FP8).

Provides two persistent Modal classes (scale-to-zero when idle):
  1. OLMo32BServer (L40S 48GB, max_containers=2, scaledown_window=90s, @modal.concurrent(max_inputs=8)):
     - Runs allenai/OLMo-2-0325-32B via vLLM FP8 (Ada Lovelace native FP8 Tensor Cores + prefix caching!)
       pinned to compatible transformers<5 so vLLM boots cleanly (~2-5s/batch vs ~40s hf_8bit).
     - Automatic loud-logged fallback to HF bitsandbytes 8-bit (float16) if vLLM ever fails.
     - Co-resident Desklib AI detector (1.7 GiB VRAM) on the same GPU for 40ms batched pre-scoring!
     - Methods: sample_batch(...), sample_and_score(...), score_desklib(text), score_desklib_batch(texts), health()
  2. ScorerWorker (gpu=["L40S", "L4", "A10", "T4"]):
     - Full-document bidirectional NLI (DeBERTa-v3-large), sliding-window BGE, sliding-window Desklib.

Deploy once:
  .venv/bin/modal deploy halo_engine/modal_server.py
"""
from __future__ import annotations

import asyncio
import glob
import os
import re
import threading
import time
import uuid
from typing import Any

import modal

APP_NAME = "halo-olmo32b-server"
OLMO_32B_ID = "allenai/OLMo-2-0325-32B"
OLMO_FP8_DIR = "/cache/hf/olmo2-32b-fp8"
OLMO_AWQ_DIR = "/cache/hf/olmo2-32b-awq"
OLMO_FP8_HF_ID = os.environ.get("HALO_OLMO_FP8_REPO", "lumineiary/OLMo-2-0325-32B-FP8-Dynamic")
OLMO_AWQ_HF_ID = os.environ.get("HALO_OLMO_AWQ_REPO", "lumineiary/OLMo-2-0325-32B-AWQ-W4A16")
DESKLIB_ID = "desklib/ai-text-detector-v1.01"
NLI_MODEL_ID = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
BGE_MODEL_ID = "BAAI/bge-small-en-v1.5"

def _optional_hf_secrets() -> list[modal.Secret]:
    if os.environ.get("HALO_NO_HF_SECRET") == "1":
        return []
    if not modal.is_local():
        return [modal.Secret.from_name("huggingface-secret")] if os.environ.get("HF_TOKEN") else []
    try:
        s = modal.Secret.from_name("huggingface-secret")
        s.hydrate()
        return [s]
    except Exception:
        return []


# Auto-attach `huggingface-secret` when present in the user's Modal workspace; cleanly skip otherwise
HF_SECRETS = _optional_hf_secrets()

app = modal.App(APP_NAME)

hf_vol = modal.Volume.from_name(
    "hip-bench-v3-hf-cache",
    create_if_missing=True,
    version=2,
)

# Pin vLLM 0.9.2 with transformers==4.52.4 (avoids aimv2 config collision introduced in transformers>=4.53
# and transformers 5.x breaks, while keeping full Olmo2ForCausalLM + dynamic FP8 support on L40S).
olmo_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "vllm==0.9.2",
        "transformers>=4.51.0,<4.53.0",
        "accelerate>=1.0.0",
        "bitsandbytes>=0.45.0",
        "sentencepiece",
        "protobuf",
        "safetensors",
        "huggingface_hub>=0.27.0,<1.0.0",
        "numpy<2.3",
    )
    .env(
        {
            "HF_HOME": "/cache/hf",
            "TOKENIZERS_PARALLELISM": "false",
            "VLLM_USE_V1": "0",
        }
    )
)

scorer_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.5.0,<2.8.0",
        "transformers==4.52.4",
        "accelerate>=1.0.0",
        "sentencepiece",
        "protobuf",
        "safetensors",
        "huggingface_hub>=0.27.0,<1.0.0",
        "numpy<2.3",
    )
    .env(
        {
            "HF_HOME": "/cache/hf",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
)


def _model_cached(model_id: str, pattern: str = "*.safetensors") -> bool:
    slug = f"models--{model_id.replace('/', '--')}"
    base = os.path.join("/cache/hf/hub", slug)
    if not os.path.isdir(base):
        return False
    return bool(glob.glob(os.path.join(base, "snapshots", "*", pattern)))


def _desklib_cached() -> bool:
    return _model_cached(DESKLIB_ID, "model.safetensors")


def _load_desklib_on_cuda():
    import torch
    import torch.nn as nn
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    class _DesklibNet(nn.Module):
        def __init__(self, config: Any) -> None:
            super().__init__()
            self.model = AutoModel.from_config(config)
            self.classifier = nn.Linear(config.hidden_size, 1)

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
            h = self.model(input_ids, attention_mask=attention_mask)[0]
            mask = attention_mask.unsqueeze(-1).expand(h.size()).float()
            pooled = torch.sum(h * mask, dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)
            return self.classifier(pooled)

    tok = AutoTokenizer.from_pretrained(DESKLIB_ID)
    cfg = AutoConfig.from_pretrained(DESKLIB_ID)
    net = _DesklibNet(cfg)
    sd = load_file(hf_hub_download(DESKLIB_ID, "model.safetensors"))
    net.load_state_dict(sd, strict=False)
    net.to("cuda").eval()
    return net, tok


def _sliding_chunks(tok: Any, text: str, win: int, stride: int) -> list[str]:
    ids = tok(text, add_special_tokens=False)["input_ids"]
    if len(ids) <= win:
        return [text]
    chunks = []
    for s in range(0, len(ids), stride):
        chunks.append(tok.decode(ids[s : s + win], skip_special_tokens=True))
        if s + win >= len(ids):
            break
    return chunks


def _dtype_kwarg(dtype_val: Any) -> dict[str, Any]:
    import transformers

    major = int(transformers.__version__.split(".")[0])
    return {"dtype": dtype_val} if major >= 5 else {"torch_dtype": dtype_val}


def _clean_cont(text: str) -> str:
    s = (text or "").strip()
    if "\n\n" in s:
        head = s.split("\n\n", 1)[0].strip()
        if len(head.split()) >= 12:
            s = head
    return re.sub(r"\s*\n+\s*", " ", s).strip()


def _join_preview(cur_para: str, steer: str, cand: str) -> str:
    st_s = (steer or "").strip()
    c_s = (cand or "").strip()
    if st_s and c_s:
        chunk = (st_s + c_s) if c_s[0] in ".,;:!?)’'\"" else (st_s + " " + c_s)
    else:
        chunk = st_s or c_s
    cp = (cur_para or "").strip()
    return (cp + " " + chunk).strip() if cp else chunk


@app.cls(
    gpu="L40S",
    image=olmo_image,
    volumes={"/cache/hf": hf_vol},
    secrets=HF_SECRETS,
    max_containers=1,
    scaledown_window=45,
    startup_timeout=1200,
    timeout=1800,
)
@modal.concurrent(max_inputs=12)
class OLMo32BServer:
    @modal.enter()
    async def enter(self) -> None:
        import torch

        t0 = time.time()
        self._desk_lock = asyncio.Lock()
        self._sync_lock = threading.Lock()
        self.backend = "unknown"
        self.vllm_error = ""
        self.async_engine = None
        self.llm = None
        self.hf_model = None
        self.hf_tok = None

        # 1. Primary fast path: pre-quantized FP8_DYNAMIC from local Volume if present, else public HF repo
        fp8_cfg = os.path.join(OLMO_FP8_DIR, "config.json")
        fp8_model = OLMO_FP8_DIR if os.path.exists(fp8_cfg) else OLMO_FP8_HF_ID
        self.model_path = fp8_model
        used_hf_download = not os.path.exists(fp8_cfg)
        try:
            from vllm.engine.arg_utils import AsyncEngineArgs
            from vllm.engine.async_llm_engine import AsyncLLMEngine

            print(f"[OLMo32BServer] Loading pre-quantized {fp8_model} via AsyncLLMEngine FP8 + prefix caching on L40S ...", flush=True)
            engine_args = AsyncEngineArgs(
                model=fp8_model,
                dtype="bfloat16",
                max_model_len=2048,
                max_num_seqs=24,
                gpu_memory_utilization=0.84,
                enable_prefix_caching=True,
                enforce_eager=False,
                trust_remote_code=False,
                disable_log_requests=True,
            )
            self.async_engine = AsyncLLMEngine.from_engine_args(engine_args)
            self.backend = "vllm_fp8_async"
        except Exception as e:
            self.vllm_error = f"vllm_fp8_async {type(e).__name__}: {e}"
            print(f"[OLMo32BServer] AsyncLLMEngine FP8 init failed ({self.vllm_error}); trying vLLM bitsandbytes NF4 ...", flush=True)
            torch.cuda.empty_cache()

        # 2. Fast backup: sync vLLM bitsandbytes 4-bit NF4 + prefix caching on L40S
        if self.async_engine is None and self.llm is None:
            try:
                from vllm import LLM

                print(f"[OLMo32BServer] Loading {OLMO_32B_ID} via vLLM bitsandbytes NF4 + prefix caching on L40S ...", flush=True)
                self.llm = LLM(
                    model=OLMO_32B_ID,
                    quantization="bitsandbytes",
                    load_format="bitsandbytes",
                    dtype="bfloat16",
                    max_model_len=2048,
                    max_num_seqs=16,
                    gpu_memory_utilization=0.82,
                    enable_prefix_caching=True,
                    enforce_eager=False,
                    trust_remote_code=False,
                )
                self.backend = "vllm_bnb4"
            except Exception as e:
                prev = (self.vllm_error + " | ") if self.vllm_error else ""
                self.vllm_error = f"{prev}vllm_bnb4 {type(e).__name__}: {e}"
                print(f"[OLMo32BServer] vLLM bnb4 init failed ({self.vllm_error}); falling back to HF 8-bit LLM.int8() ...", flush=True)
                torch.cuda.empty_cache()

        # 3. Last-resort fallback: HF 8-bit LLM.int8()
        if self.async_engine is None and self.llm is None:
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

            self.hf_tok = AutoTokenizer.from_pretrained(OLMO_32B_ID)
            if self.hf_tok.pad_token_id is None:
                self.hf_tok.pad_token = self.hf_tok.eos_token
            self.hf_model = AutoModelForCausalLM.from_pretrained(
                OLMO_32B_ID,
                quantization_config=BitsAndBytesConfig(load_in_8bit=True),
                torch_dtype=torch.float16,
                device_map="auto",
                low_cpu_mem_usage=True,
            )
            self.hf_model.eval()
            self.backend = "hf_8bit"

        # 4. Load co-resident Desklib AI detector (~1.7 GiB VRAM, fp32)
        need_commit = used_hf_download or (not _desklib_cached()) or (self.backend != "vllm_fp8_async")
        self.desk_net, self.desk_tok = _load_desklib_on_cuda()
        if need_commit:
            hf_vol.commit()
        vram = torch.cuda.memory_allocated() / (1024 ** 3)
        print(
            f"[OLMo32BServer] READY backend={self.backend} continuous={self.async_engine is not None} "
            f"vol_commit={need_commit} in {time.time() - t0:.1f}s | torch_vram={vram:.1f} GiB",
            flush=True,
        )

    async def _generate_async(
        self,
        prefixes: list[str],
        n_per_prefix: int,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        stop_seqs: list[str],
    ) -> list[str]:
        if not prefixes:
            return []
        if self.async_engine is not None:
            from vllm import SamplingParams

            sp = SamplingParams(
                n=n_per_prefix,
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_new_tokens,
                stop=stop_seqs,
            )

            async def _run_one(pref: str) -> list[str]:
                req_id = f"halo-{uuid.uuid4().hex}"
                final_out = None
                async for req_out in self.async_engine.generate(pref, sp, req_id):
                    final_out = req_out
                if final_out is None:
                    return []
                return [_clean_cont(comp.text) for comp in final_out.outputs]

            chunks = await asyncio.gather(*[_run_one(p) for p in prefixes])
            return [text for chunk in chunks for text in chunk]

        return await asyncio.to_thread(
            self._generate_sync_locked,
            prefixes,
            n_per_prefix,
            max_new_tokens,
            temperature,
            top_p,
            stop_seqs,
        )

    def _generate_sync_locked(
        self,
        prefixes: list[str],
        n_per_prefix: int,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        stop_seqs: list[str],
    ) -> list[str]:
        with self._sync_lock:
            out_texts: list[str] = []
            if self.backend.startswith("vllm") and self.llm is not None:
                from vllm import SamplingParams

                sp = SamplingParams(
                    n=n_per_prefix,
                    temperature=temperature,
                    top_p=top_p,
                    max_tokens=max_new_tokens,
                    stop=stop_seqs,
                )
                req_outs = self.llm.generate(prefixes, sp, use_tqdm=False)
                for req in req_outs:
                    for comp in req.outputs:
                        out_texts.append(_clean_cont(comp.text))
            else:
                import torch

                prompts = [p for pref in prefixes for p in ([pref] * n_per_prefix)]
                tok = self.hf_tok
                model = self.hf_model
                orig_pad = tok.padding_side
                tok.padding_side = "left"
                device = next(model.parameters()).device
                bs = min(12, len(prompts))
                for i in range(0, len(prompts), bs):
                    batch = prompts[i : i + bs]
                    enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=1400)
                    enc.pop("token_type_ids", None)
                    enc = enc.to(device)
                    plen = enc["input_ids"].shape[1]
                    with torch.no_grad():
                        gen = model.generate(
                            **enc,
                            max_new_tokens=max_new_tokens,
                            do_sample=True,
                            temperature=temperature,
                            top_p=top_p,
                            pad_token_id=tok.pad_token_id,
                            eos_token_id=tok.eos_token_id,
                        )
                    for row in gen:
                        out_texts.append(_clean_cont(tok.decode(row[plen:], skip_special_tokens=True)))
                tok.padding_side = orig_pad
            return out_texts

    def _score_desklib_sync(self, texts: list[str]) -> list[float]:
        import torch

        if not texts:
            return []
        enc = self.desk_tok(texts, padding=True, truncation=True, max_length=768, return_tensors="pt").to("cuda")
        with torch.no_grad():
            logits = self.desk_net(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).squeeze(-1)
            probs = torch.sigmoid(logits).float().cpu().tolist()
        if isinstance(probs, float):
            probs = [probs]
        return [round(float(p), 4) for p in probs]

    @modal.method()
    async def health(self) -> dict[str, Any]:
        import torch

        return {
            "ok": True,
            "backend": self.backend,
            "vllm_error": self.vllm_error,
            "continuous_batching": self.async_engine is not None,
            "max_num_seqs": 24 if self.async_engine is not None else 16,
            "model": OLMO_32B_ID,
            "model_path": getattr(self, "model_path", OLMO_FP8_HF_ID) if self.backend.startswith("vllm_fp8") else OLMO_32B_ID,
            "gpu": torch.cuda.get_device_name(0),
        }

    @modal.method()
    async def sample_batch(
        self,
        prefixes: list[str],
        n_per_prefix: int = 5,
        max_new_tokens: int = 140,
        temperature: float = 1.10,
        top_p: float = 0.95,
    ) -> list[str]:
        t0 = time.time()
        out = await self._generate_async(
            prefixes,
            n_per_prefix,
            max_new_tokens,
            temperature,
            top_p,
            stop_seqs=["\n\n\n", "\n---"],
        )
        print(
            f"[OLMo32BServer] sample_batch({len(prefixes)}p x {n_per_prefix}, max={max_new_tokens}, T={temperature}) -> {len(out)} in {time.time()-t0:.2f}s ({self.backend})",
            flush=True,
        )
        return out

    @modal.method()
    async def sample_and_score(
        self,
        prompt: str,
        cur_para: str = "",
        steer: str = "",
        n: int = 5,
        max_new_tokens: int = 140,
        temperature: float = 1.10,
        top_p: float = 0.95,
    ) -> dict[str, Any]:
        """Single-RPC continuous-batched generation + batched prospective-paragraph Desklib pre-scoring."""
        t0 = time.time()
        # Steered prompts never start a new paragraph on token 1, so stopping at \n\n cuts wasted 2nd-paragraph decode cleanly.
        stop_seqs = ["\n\n", "\n---"] if (steer or "").strip() else ["\n\n\n", "\n---"]
        cands = await self._generate_async(
            [prompt],
            n,
            max_new_tokens,
            temperature,
            top_p,
            stop_seqs=stop_seqs,
        )
        kept = [c for c in cands if c and len(c.split()) >= 5]
        previews = [_join_preview(cur_para, steer, c) for c in kept]
        if previews:
            async with self._desk_lock:
                scores = self._score_desklib_sync(previews)
        else:
            scores = []
        elapsed = round(time.time() - t0, 3)
        print(
            f"[OLMo32BServer] sample_and_score(n={n}, max={max_new_tokens}, T={temperature}, stop={stop_seqs[0]!r}) -> {len(kept)} cands in {elapsed:.2f}s ({self.backend})",
            flush=True,
        )
        return {
            "candidates": kept,
            "desklib_scores": scores,
            "gpu_sec": elapsed,
            "backend": self.backend,
        }

    @modal.method()
    async def score_desklib(self, text: str) -> float:
        if not text.strip():
            return 1.0
        async with self._desk_lock:
            return self._score_desklib_sync([text])[0]

    @modal.method()
    async def score_desklib_batch(self, texts: list[str]) -> list[float]:
        async with self._desk_lock:
            return self._score_desklib_sync(texts)


@app.cls(
    gpu="L40S",
    image=olmo_image,
    volumes={"/cache/hf": hf_vol},
    secrets=HF_SECRETS,
    max_containers=2,
    scaledown_window=90,
    startup_timeout=1200,
    timeout=1800,
)
@modal.concurrent(max_inputs=8)
class OLMo32BAWQServer:
    @modal.enter()
    def enter(self) -> None:
        import torch
        from vllm import LLM

        t0 = time.time()
        self._lock = threading.Lock()
        self.backend = "unknown"
        self.vllm_error = ""
        self.llm = None

        awq_cfg = os.path.join(OLMO_AWQ_DIR, "config.json")
        awq_model = OLMO_AWQ_DIR if os.path.exists(awq_cfg) else OLMO_AWQ_HF_ID
        self.model_path = awq_model
        used_hf_download = not os.path.exists(awq_cfg)

        try:
            print(f"[OLMo32BAWQServer] Loading pre-quantized {awq_model} via vLLM Marlin W4A16 + prefix caching on L40S ...", flush=True)
            self.llm = LLM(
                model=awq_model,
                dtype="bfloat16",
                max_model_len=2048,
                max_num_seqs=16,
                gpu_memory_utilization=0.78,
                enable_prefix_caching=True,
                enforce_eager=False,
                trust_remote_code=False,
            )
            self.backend = "vllm_awq4"
        except Exception as e:
            self.vllm_error = f"vllm_awq4 {type(e).__name__}: {e}"
            print(f"[OLMo32BAWQServer] vLLM AWQ4 init FAILED ({self.vllm_error})", flush=True)
            raise

        need_commit = used_hf_download or (not _desklib_cached())
        self.desk_net, self.desk_tok = _load_desklib_on_cuda()
        if need_commit:
            hf_vol.commit()
        vram = torch.cuda.memory_allocated() / (1024 ** 3)
        print(
            f"[OLMo32BAWQServer] READY backend={self.backend} in {time.time() - t0:.1f}s | torch_vram={vram:.1f} GiB",
            flush=True,
        )

    def _generate_locked(
        self,
        prefixes: list[str],
        n_per_prefix: int,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
    ) -> list[str]:
        if not prefixes:
            return []
        from vllm import SamplingParams

        sp = SamplingParams(
            n=n_per_prefix,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_new_tokens,
            stop=["\n\n\n", "\n---"],
        )
        out_texts: list[str] = []
        for req in self.llm.generate(prefixes, sp, use_tqdm=False):
            for comp in req.outputs:
                out_texts.append(_clean_cont(comp.text))
        return out_texts

    def _score_desklib_locked(self, texts: list[str]) -> list[float]:
        import torch

        if not texts:
            return []
        enc = self.desk_tok(texts, padding=True, truncation=True, max_length=768, return_tensors="pt").to("cuda")
        with torch.no_grad():
            logits = self.desk_net(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).squeeze(-1)
            probs = torch.sigmoid(logits).float().cpu().tolist()
        if isinstance(probs, float):
            probs = [probs]
        return [round(float(p), 4) for p in probs]

    @modal.method()
    def health(self) -> dict[str, Any]:
        import torch

        return {
            "ok": True,
            "backend": self.backend,
            "vllm_error": self.vllm_error,
            "model": OLMO_32B_ID,
            "model_path": getattr(self, "model_path", OLMO_AWQ_HF_ID),
            "gpu": torch.cuda.get_device_name(0),
        }

    @modal.method()
    def sample_batch(
        self,
        prefixes: list[str],
        n_per_prefix: int = 6,
        max_new_tokens: int = 150,
        temperature: float = 1.12,
        top_p: float = 0.95,
    ) -> list[str]:
        t0 = time.time()
        with self._lock:
            out = self._generate_locked(prefixes, n_per_prefix, max_new_tokens, temperature, top_p)
        print(
            f"[OLMo32BAWQServer] sample_batch({len(prefixes)}p x {n_per_prefix}, max={max_new_tokens}, T={temperature}) -> {len(out)} in {time.time()-t0:.2f}s ({self.backend})",
            flush=True,
        )
        return out

    @modal.method()
    def sample_and_score(
        self,
        prompt: str,
        cur_para: str = "",
        steer: str = "",
        n: int = 6,
        max_new_tokens: int = 150,
        temperature: float = 1.12,
        top_p: float = 0.95,
    ) -> dict[str, Any]:
        t0 = time.time()
        with self._lock:
            cands = self._generate_locked([prompt], n, max_new_tokens, temperature, top_p)
            kept = [c for c in cands if c and len(c.split()) >= 5]
            previews = [_join_preview(cur_para, steer, c) for c in kept]
            scores = self._score_desklib_locked(previews) if previews else []
        elapsed = round(time.time() - t0, 3)
        print(
            f"[OLMo32BAWQServer] sample_and_score(n={n}, max={max_new_tokens}, T={temperature}) -> {len(kept)} cands in {elapsed:.2f}s ({self.backend})",
            flush=True,
        )
        return {
            "candidates": kept,
            "desklib_scores": scores,
            "gpu_sec": elapsed,
            "backend": self.backend,
        }

    @modal.method()
    def score_desklib(self, text: str) -> float:
        if not text.strip():
            return 1.0
        with self._lock:
            return self._score_desklib_locked([text])[0]

    @modal.method()
    def score_desklib_batch(self, texts: list[str]) -> list[float]:
        with self._lock:
            return self._score_desklib_locked(texts)


@app.cls(
    gpu=["T4", "L4", "A10", "L40S"],
    image=scorer_image,
    volumes={"/cache/hf": hf_vol},
    secrets=HF_SECRETS,
    max_containers=1,
    scaledown_window=60,
    startup_timeout=600,
    timeout=900,
)
class ScorerWorker:
    @modal.enter()
    def enter(self) -> None:
        self._desk_net = None
        self._desk_tok = None

    def _ensure_desklib(self) -> bool:
        if self._desk_net is not None and self._desk_tok is not None:
            return False
        need_commit = not _desklib_cached()
        self._desk_net, self._desk_tok = _load_desklib_on_cuda()
        if need_commit:
            hf_vol.commit()
        return need_commit

    @modal.method()
    def score_desklib(self, text: str) -> float:
        import torch

        if not (text or "").strip():
            return 1.0
        self._ensure_desklib()
        enc = self._desk_tok([text], padding=True, truncation=True, max_length=768, return_tensors="pt").to("cuda")
        with torch.no_grad():
            logits = self._desk_net(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).squeeze(-1)
            prob = float(torch.sigmoid(logits).float().cpu().item())
        return round(prob, 4)

    @modal.method()
    def score_all(self, orig_map: dict[str, str], entries: list[dict[str, Any]]) -> dict[str, list[float]]:
        import gc
        import numpy as np
        import torch
        import torch.nn.functional as F
        from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

        need_commit = any(
            not _model_cached(mid)
            for mid in (NLI_MODEL_ID, BGE_MODEL_ID, DESKLIB_ID)
        )

        # Free cached Desklib if score_desklib ran earlier on this container so DeBERTa-v3-large fits cleanly on T4 (16 GiB).
        if self._desk_net is not None or self._desk_tok is not None:
            del self._desk_net, self._desk_tok
            self._desk_net = None
            self._desk_tok = None
            gc.collect()
            torch.cuda.empty_cache()

        print(f"[ScorerWorker] Loading NLI {NLI_MODEL_ID} ...", flush=True)
        nli_tok = AutoTokenizer.from_pretrained(NLI_MODEL_ID)
        nli_model = AutoModelForSequenceClassification.from_pretrained(
            NLI_MODEL_ID, **_dtype_kwarg(torch.float16)
        ).to("cuda").eval()
        id2label = {int(k): str(v).lower() for k, v in nli_model.config.id2label.items()}
        ent_idx = next(k for k, v in id2label.items() if "entail" in v)
        con_idx = next(k for k, v in id2label.items() if "contradict" in v)
        nli_ent, nli_con_mean, nli_con_max = [], [], []
        for e in entries:
            if e["run_name"] == "ORIGINAL":
                nli_ent.append(1.0); nli_con_mean.append(0.0); nli_con_max.append(0.0)
                continue
            orig_doc = orig_map[e["topic"]]
            cps = [p.strip() for p in re.split(r"\n\s*\n", e["text"].strip()) if p.strip()]
            if not cps:
                nli_ent.append(0.0); nli_con_mean.append(1.0); nli_con_max.append(1.0)
                continue
            enc = nli_tok([orig_doc] * len(cps), cps, padding=True, truncation=True, max_length=1024, return_tensors="pt").to("cuda")
            with torch.no_grad():
                pr = F.softmax(nli_model(**enc).logits.float(), dim=-1).cpu().numpy()
            nli_ent.append(round(float(np.mean(pr[:, ent_idx])), 4))
            nli_con_mean.append(round(float(np.mean(pr[:, con_idx])), 4))
            nli_con_max.append(round(float(np.max(pr[:, con_idx])), 4))
        del nli_model, nli_tok
        gc.collect(); torch.cuda.empty_cache()

        print(f"[ScorerWorker] Loading BGE {BGE_MODEL_ID} (batched bs=16) ...", flush=True)
        bge_tok = AutoTokenizer.from_pretrained(BGE_MODEL_ID)
        bge_model = AutoModel.from_pretrained(BGE_MODEL_ID).to("cuda").eval()

        def embed_many(texts: list[str]) -> list[torch.Tensor]:
            all_chunks: list[str] = []
            spans: list[tuple[int, int]] = []
            for s in texts:
                chs = _sliding_chunks(bge_tok, s, 450, 380)
                spans.append((len(all_chunks), len(all_chunks) + len(chs)))
                all_chunks.extend(chs)
            vec_parts: list[torch.Tensor] = []
            for i in range(0, len(all_chunks), 16):
                batch = all_chunks[i : i + 16]
                enc = bge_tok(batch, padding=True, truncation=True, max_length=512, return_tensors="pt").to("cuda")
                with torch.no_grad():
                    vec_parts.append(F.normalize(bge_model(**enc).last_hidden_state[:, 0], p=2, dim=1))
            all_vecs = torch.cat(vec_parts, dim=0) if vec_parts else torch.empty((0, 384), device="cuda")
            return [F.normalize(all_vecs[a:b].mean(dim=0, keepdim=True), p=2, dim=1) for a, b in spans]

        orig_keys = list(orig_map.keys())
        orig_emb_list = embed_many([orig_map[k] for k in orig_keys])
        orig_embs = dict(zip(orig_keys, orig_emb_list))
        non_orig_idx = [i for i, e in enumerate(entries) if e["run_name"] != "ORIGINAL"]
        non_orig_embs = embed_many([entries[i]["text"] for i in non_orig_idx]) if non_orig_idx else []
        emb_by_idx = dict(zip(non_orig_idx, non_orig_embs))
        bge_sims = [
            1.0 if e["run_name"] == "ORIGINAL" else round(float((orig_embs[e["topic"]] @ emb_by_idx[i].T).item()), 4)
            for i, e in enumerate(entries)
        ]
        del bge_model, bge_tok
        gc.collect(); torch.cuda.empty_cache()

        print(f"[ScorerWorker] Loading Desklib {DESKLIB_ID} (batched bs=8) ...", flush=True)
        desk_net, desk_tok = _load_desklib_on_cuda()
        all_desk_chunks: list[str] = []
        desk_spans: list[tuple[int, int]] = []
        for e in entries:
            chs = _sliding_chunks(desk_tok, e["text"].strip(), 720, 512)
            desk_spans.append((len(all_desk_chunks), len(all_desk_chunks) + len(chs)))
            all_desk_chunks.extend(chs)
        chunk_probs: list[float] = []
        for i in range(0, len(all_desk_chunks), 8):
            batch = all_desk_chunks[i : i + 8]
            enc = desk_tok(batch, padding="max_length", truncation=True, max_length=768, return_tensors="pt").to("cuda")
            with torch.no_grad():
                logits = desk_net(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).squeeze(-1)
                ps = torch.sigmoid(logits).float().cpu().tolist()
                if isinstance(ps, float):
                    ps = [ps]
                chunk_probs.extend(float(p) for p in ps)
        desk_probs = [
            round(float(np.mean(chunk_probs[a:b])), 4) if b > a else 1.0
            for a, b in desk_spans
        ]
        self._desk_net, self._desk_tok = desk_net, desk_tok

        if need_commit:
            hf_vol.commit()
        return {
            "nli_entail_mean": nli_ent,
            "nli_contra_mean": nli_con_mean,
            "nli_contra_max": nli_con_max,
            "bge_sim": bge_sims,
            "desklib_ai": desk_probs,
        }
