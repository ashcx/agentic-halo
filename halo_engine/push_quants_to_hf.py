#!/usr/bin/env python3
"""Stream pre-quantized OLMo-2-0325-32B FP8 and AWQ4 checkpoints directly from
Modal Volume (`hip-bench-v3-hf-cache`) to public Hugging Face repos — zero local
download or upload bandwidth required.

Requires Modal Secret `huggingface-secret` containing `HF_TOKEN` (with Write scope):
  modal secret create huggingface-secret HF_TOKEN=hf_...

Run:
  .venv/bin/modal run halo_engine/push_quants_to_hf.py
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import modal

app = modal.App("halo-push-quants-to-hf")

hf_vol = modal.Volume.from_name("hip-bench-v3-hf-cache", version=2)

upload_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "huggingface_hub>=0.30.0,<1.0.0",
        "hf_transfer>=0.1.9",
    )
    .env(
        {
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
        }
    )
)

FP8_README = """---
license: apache-2.0
base_model: allenai/OLMo-2-0325-32B
base_model_relation: quantized
quantized_by: lumineiary
tags:
  - olmo2
  - fp8
  - compressed-tensors
  - vllm
  - llm-compressor
library_name: vllm
---

# OLMo-2-0325-32B-FP8-Dynamic

Pre-quantized **8-bit dynamic FP8 (`FP8_DYNAMIC`)** weights for [`allenai/OLMo-2-0325-32B`](https://huggingface.co/allenai/OLMo-2-0325-32B), created with `llmcompressor==0.6.0` in `compressed-tensors` format (~31 GiB across 7 safetensors shards).

Designed to load directly on single **48 GB Ada/Hopper GPUs (e.g., NVIDIA L40S, H100)** via **vLLM** without online quantization OOMs while preserving full `bfloat16` KV cache and base-model prose quality.

## Quickstart (vLLM)

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="lumineiary/OLMo-2-0325-32B-FP8-Dynamic",
    dtype="bfloat16",
    max_model_len=2048,
    enable_prefix_caching=True,
)
out = llm.generate(
    ["In 1983, Sony introduced"],
    SamplingParams(temperature=1.10, top_p=0.95, max_tokens=140),
)
print(out[0].outputs[0].text)
```

## Quantization Details
- **Base model:** `allenai/OLMo-2-0325-32B` (Apache 2.0)
- **Method:** `QuantizationModifier(targets="Linear", scheme="FP8_DYNAMIC", ignore=["lm_head"])` via `llmcompressor==0.6.0`
- **Format:** `compressed-tensors` (`safetensors`)
- **Size:** ~31 GiB (fits comfortably on a single 48 GB L40S with `gpu_memory_utilization=0.84` and `bfloat16` KV cache)
- **Project:** Used in [Agentic HALO](https://github.com/ashcx/agentic-halo)
"""

AWQ_README = """---
license: apache-2.0
base_model: allenai/OLMo-2-0325-32B
base_model_relation: quantized
quantized_by: lumineiary
tags:
  - olmo2
  - awq
  - w4a16
  - 4-bit
  - compressed-tensors
  - vllm
  - llm-compressor
library_name: vllm
---

# OLMo-2-0325-32B-AWQ-W4A16

Pre-quantized **4-bit `W4A16`** weights for [`allenai/OLMo-2-0325-32B`](https://huggingface.co/allenai/OLMo-2-0325-32B), created with `llmcompressor==0.6.0` in `compressed-tensors` format (~17 GiB across 4 safetensors shards) for vLLM Marlin W4A16 kernels.

## Quickstart (vLLM)

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="lumineiary/OLMo-2-0325-32B-AWQ-W4A16",
    dtype="bfloat16",
    max_model_len=2048,
    enable_prefix_caching=True,
)
out = llm.generate(
    ["In 1983, Sony introduced"],
    SamplingParams(temperature=1.10, top_p=0.95, max_tokens=140),
)
print(out[0].outputs[0].text)
```

## Quantization Details & Engineering Note
- **Base model:** `allenai/OLMo-2-0325-32B` (Apache 2.0)
- **Method:** `AWQModifier(scheme="W4A16", targets=["Linear"], ignore=["lm_head"])` via `llmcompressor==0.6.0` calibrated on 256 WikiText-2 sequences (2048 seq len).
- **Important note:** `Olmo2ForCausalLM` is not in `llmcompressor==0.6.0`'s default `AWQ_MAPPING_REGISTRY`, so custom `up_proj -> down_proj` AWQ smoothing was applied while the remaining linear projections (attention Q/K/V/O and gate/up) are group-128 symmetric W4A16 quantized. In our head-to-head [Agentic HALO benchmarks](https://github.com/ashcx/agentic-halo), this runs ~35% faster on L40S than FP8, while [`lumineiary/OLMo-2-0325-32B-FP8-Dynamic`](https://huggingface.co/lumineiary/OLMo-2-0325-32B-FP8-Dynamic) delivers noticeably cleaner prose quality.
- **Format:** `compressed-tensors` (`safetensors`, ~17 GiB, fits on a single 24 GB L4 / 48 GB L40S)
"""


@app.function(
    cpu=8,
    memory=16384,
    timeout=3600,
    image=upload_image,
    volumes={"/cache/hf": hf_vol},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def upload_one(local_dir: str, repo_id: str, readme_text: str) -> dict:
    from huggingface_hub import HfApi

    t0 = time.time()
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        raise RuntimeError("HF_TOKEN not found in Modal Secret 'huggingface-secret'.")

    src = Path(local_dir)
    if not src.is_dir():
        raise RuntimeError(f"Checkpoint directory not found on volume: {local_dir}")

    files = sorted(p.name for p in src.iterdir() if p.is_file())
    total_gb = sum(p.stat().st_size for p in src.iterdir() if p.is_file()) / (1024 ** 3)
    print(f"[upload_one] Preparing {repo_id} from {local_dir} ({len(files)} files, {total_gb:.2f} GiB) ...", flush=True)

    (src / "README.md").write_text(readme_text, encoding="utf-8")

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=False)

    api.upload_large_folder(
        folder_path=str(src),
        repo_id=repo_id,
        repo_type="model",
        num_workers=8,
        ignore_patterns=[".cache/**", "*.tmp"],
    )

    elapsed = round(time.time() - t0, 1)
    remote_files = api.list_repo_files(repo_id=repo_id, repo_type="model")
    print(f"[upload_one] DONE {repo_id} ({len(remote_files)} remote files) in {elapsed}s", flush=True)
    return {
        "repo_id": repo_id,
        "url": f"https://huggingface.co/{repo_id}",
        "total_gib": round(total_gb, 2),
        "remote_files": len(remote_files),
        "elapsed_sec": elapsed,
    }


@app.local_entrypoint()
def main():
    jobs = [
        ("/cache/hf/olmo2-32b-fp8", "lumineiary/OLMo-2-0325-32B-FP8-Dynamic", FP8_README),
        ("/cache/hf/olmo2-32b-awq", "lumineiary/OLMo-2-0325-32B-AWQ-W4A16", AWQ_README),
    ]
    handles = [upload_one.spawn(d, r, md) for d, r, md in jobs]
    for h in handles:
        res = h.get()
        print("UPLOADED:", res, flush=True)
