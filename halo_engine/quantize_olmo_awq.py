#!/usr/bin/env python3
"""One-time offline 4-bit AWQ (W4A16 symmetric, Marlin-ready) quantization of OLMo-2-0325-32B.

Converts allenai/OLMo-2-0325-32B (bf16 ~64 GiB) into a compressed-tensors W4A16
checkpoint (~17-19 GiB on disk) saved permanently on Modal Volume
`hip-bench-v3-hf-cache` at `/cache/hf/olmo2-32b-awq`.

Reuses the exact same image pins as `quantize_olmo_fp8.py` (zero image rebuild).

Run once:
  .venv/bin/modal run halo_engine/quantize_olmo_awq.py
"""
from __future__ import annotations

import json
import os
import shutil
import time
from typing import Any

import modal

APP_NAME = "halo-olmo32b-quantize-awq"
OLMO_32B_ID = "allenai/OLMo-2-0325-32B"
OUT_DIR = "/cache/hf/olmo2-32b-awq"
TMP_DIR = "/cache/hf/olmo2-32b-awq.tmp"

app = modal.App(APP_NAME)

hf_vol = modal.Volume.from_name(
    "hip-bench-v3-hf-cache",
    create_if_missing=True,
    version=2,
)

# Exact same pip spec as quantize_olmo_fp8.py to reuse cached image layer!
quant_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.5.0,<2.8.0",
        "transformers>=4.51.0,<4.53.0",
        "llmcompressor==0.6.0",
        "compressed-tensors==0.10.2",
        "accelerate>=1.0.0",
        "safetensors",
        "sentencepiece",
        "protobuf",
        "huggingface_hub>=0.27.0,<1.0.0",
        "numpy<2.0",
        "pyarrow<19.0.0",
        "datasets<3.6.0",
    )
    .env(
        {
            "HF_HOME": "/cache/hf",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
)


def _dir_safetensors_stats(path: str) -> tuple[int, float]:
    total_bytes = 0
    shards = 0
    for root, _, files in os.walk(path):
        for fn in files:
            if fn.endswith(".safetensors"):
                shards += 1
                total_bytes += os.path.getsize(os.path.join(root, fn))
    return shards, total_bytes / (1024 ** 3)


def _is_valid_awq_dir(path: str) -> tuple[bool, dict[str, Any]]:
    cfg_path = os.path.join(path, "config.json")
    if not os.path.exists(cfg_path):
        return False, {"reason": "missing config.json"}
    try:
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
    except Exception as e:
        return False, {"reason": f"bad config.json: {e}"}
    shards, size_gib = _dir_safetensors_stats(path)
    has_qcfg = "quantization_config" in cfg
    ok = has_qcfg and (14.0 <= size_gib <= 23.0) and shards > 0
    return ok, {
        "has_quantization_config": has_qcfg,
        "shards": shards,
        "size_gib": round(size_gib, 2),
        "quant_method": (cfg.get("quantization_config") or {}).get("quant_method"),
    }


@app.function(
    gpu="H100",
    cpu=8,
    memory=65536,
    image=quant_image,
    volumes={"/cache/hf": hf_vol},
    timeout=2400,
)
def quantize_olmo_awq(force: bool = False) -> dict[str, Any]:
    import torch
    from datasets import load_dataset
    from llmcompressor import oneshot
    from llmcompressor.modifiers.awq import AWQMapping, AWQModifier
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()

    if not force:
        ok, stats = _is_valid_awq_dir(OUT_DIR)
        if ok:
            print(f"[quantize-awq] Valid AWQ4 checkpoint already exists at {OUT_DIR}: {stats}", flush=True)
            return {"status": "cached", "out_dir": OUT_DIR, "elapsed_sec": round(time.time() - t0, 1), **stats}

    if os.path.exists(TMP_DIR):
        shutil.rmtree(TMP_DIR)
    if os.path.exists(OUT_DIR):
        shutil.rmtree(OUT_DIR)

    print(f"[quantize-awq] Loading {OLMO_32B_ID} in bf16 on {torch.cuda.get_device_name(0)} ...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(OLMO_32B_ID)
    model = AutoModelForCausalLM.from_pretrained(
        OLMO_32B_ID,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        low_cpu_mem_usage=True,
    )
    load_sec = round(time.time() - t0, 1)
    vram_load = torch.cuda.memory_allocated() / (1024 ** 3)
    print(f"[quantize-awq] Loaded in {load_sec}s (vram={vram_load:.1f} GiB). Preparing wikitext-2 calibration ...", flush=True)

    # Check if Olmo2ForCausalLM is in AWQ_MAPPING_REGISTRY
    in_registry = False
    try:
        from llmcompressor.modifiers.awq import mappings as awq_mappings_mod

        reg = getattr(awq_mappings_mod, "AWQ_MAPPING_REGISTRY", {})
        in_registry = "Olmo2ForCausalLM" in reg
        print(f"[quantize-awq] AWQ_MAPPING_REGISTRY keys={sorted(list(reg.keys()))[:20]} | Olmo2={in_registry}", flush=True)
    except Exception as e:
        print(f"[quantize-awq] Could not inspect AWQ_MAPPING_REGISTRY: {e}", flush=True)

    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    ds = ds.filter(lambda row: len((row.get("text") or "").strip()) >= 200)
    ds = ds.shuffle(seed=42).select(range(min(256, len(ds))))

    def _tokenize(sample: dict[str, Any]) -> dict[str, Any]:
        return tokenizer(
            sample["text"],
            padding=False,
            max_length=1024,
            truncation=True,
            add_special_tokens=False,
        )

    ds = ds.map(_tokenize, remove_columns=ds.column_names)
    n_cal = len(ds)
    print(f"[quantize-awq] Prepared {n_cal} calibration samples. Running AWQModifier(W4A16) oneshot ...", flush=True)

    t_q = time.time()
    awq_kwargs: dict[str, Any] = {
        "targets": "Linear",
        "scheme": "W4A16",
        "ignore": ["lm_head"],
        "duo_scaling": True,
    }
    if not in_registry:
        # Olmo2 uses post-norm + GQA (no pre-attn input_layernorm before qkv, v_proj!=o_proj).
        # Smooth SwiGLU up_proj -> down_proj across all 64 layers (~65% of model weights).
        awq_kwargs["mappings"] = [
            AWQMapping(
                smooth_layer="re:.*up_proj$",
                balance_layers=["re:.*down_proj$"],
            )
        ]
        print("[quantize-awq] Using explicit Olmo2 mapping: re:.*up_proj$ -> re:.*down_proj$", flush=True)

    recipe = AWQModifier(**awq_kwargs)
    oneshot(
        model=model,
        dataset=ds,
        recipe=recipe,
        max_seq_length=1024,
        num_calibration_samples=n_cal,
    )
    quant_sec = round(time.time() - t_q, 1)
    print(f"[quantize-awq] oneshot finished in {quant_sec}s. Saving compressed to {TMP_DIR} ...", flush=True)

    t_s = time.time()
    os.makedirs(TMP_DIR, exist_ok=True)
    model.save_pretrained(TMP_DIR, save_compressed=True)
    tokenizer.save_pretrained(TMP_DIR)
    save_sec = round(time.time() - t_s, 1)
    print(f"[quantize-awq] Saved in {save_sec}s. Verifying checkpoint ...", flush=True)

    ok, stats = _is_valid_awq_dir(TMP_DIR)
    if not ok:
        raise RuntimeError(f"AWQ4 compression verification failed at {TMP_DIR}: {stats}")

    os.replace(TMP_DIR, OUT_DIR)
    hf_vol.commit()
    total_sec = round(time.time() - t0, 1)
    print(
        f"[quantize-awq] DONE in {total_sec}s (load={load_sec}s, quant={quant_sec}s, save={save_sec}s) | {stats}",
        flush=True,
    )
    return {
        "status": "quantized",
        "out_dir": OUT_DIR,
        "elapsed_sec": total_sec,
        "load_sec": load_sec,
        "quant_sec": quant_sec,
        "save_sec": save_sec,
        "in_registry": in_registry,
        "num_cal_samples": n_cal,
        **stats,
    }


@app.local_entrypoint()
def main(force: bool = False) -> None:
    res = quantize_olmo_awq.remote(force=force)
    print(json.dumps(res, indent=2))
