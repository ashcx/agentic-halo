#!/usr/bin/env python3
"""One-time offline FP8_DYNAMIC quantization of allenai/OLMo-2-0325-32B.

Converts the unquantized bf16 (~64 GiB) base checkpoint into a compressed-tensors
FP8_DYNAMIC checkpoint (~32.5 GiB on disk) saved directly onto the persistent
Modal Volume `hip-bench-v3-hf-cache` at `/cache/hf/olmo2-32b-fp8`.

Run once:
  .venv/bin/modal run halo_engine/quantize_olmo_fp8.py
"""
from __future__ import annotations

import json
import os
import shutil
import time
from typing import Any

import modal

APP_NAME = "halo-olmo32b-quantize-fp8"
OLMO_32B_ID = "allenai/OLMo-2-0325-32B"
OUT_DIR = "/cache/hf/olmo2-32b-fp8"
TMP_DIR = "/cache/hf/olmo2-32b-fp8.tmp"

app = modal.App(APP_NAME)

hf_vol = modal.Volume.from_name(
    "hip-bench-v3-hf-cache",
    create_if_missing=True,
    version=2,
)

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


def _is_valid_fp8_dir(path: str) -> tuple[bool, dict[str, Any]]:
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
    ok = has_qcfg and (25.0 <= size_gib <= 42.0) and shards > 0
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
    timeout=1800,
)
def quantize_olmo_fp8(force: bool = False) -> dict[str, Any]:
    import torch
    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import QuantizationModifier
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()

    if not force:
        ok, stats = _is_valid_fp8_dir(OUT_DIR)
        if ok:
            print(f"[quantize] Valid FP8 checkpoint already exists at {OUT_DIR}: {stats}", flush=True)
            return {"status": "cached", "out_dir": OUT_DIR, "elapsed_sec": round(time.time() - t0, 1), **stats}

    # Clean stale temp dir (and invalid/forced out dir)
    if os.path.exists(TMP_DIR):
        print(f"[quantize] Removing stale {TMP_DIR} ...", flush=True)
        shutil.rmtree(TMP_DIR)
    if os.path.exists(OUT_DIR):
        print(f"[quantize] Removing existing {OUT_DIR} (force={force}) ...", flush=True)
        shutil.rmtree(OUT_DIR)

    print(f"[quantize] Loading {OLMO_32B_ID} in bf16 on {torch.cuda.get_device_name(0)} ...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(OLMO_32B_ID)
    model = AutoModelForCausalLM.from_pretrained(
        OLMO_32B_ID,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        low_cpu_mem_usage=True,
    )
    load_sec = round(time.time() - t0, 1)
    vram_load = torch.cuda.memory_allocated() / (1024 ** 3)
    print(f"[quantize] Loaded in {load_sec}s (vram={vram_load:.1f} GiB). Running FP8_DYNAMIC oneshot ...", flush=True)

    t_q = time.time()
    recipe = QuantizationModifier(
        targets="Linear",
        scheme="FP8_DYNAMIC",
        ignore=["lm_head"],
    )
    oneshot(model=model, recipe=recipe)
    quant_sec = round(time.time() - t_q, 1)
    print(f"[quantize] oneshot finished in {quant_sec}s. Saving compressed to {TMP_DIR} ...", flush=True)

    t_s = time.time()
    os.makedirs(TMP_DIR, exist_ok=True)
    model.save_pretrained(TMP_DIR, save_compressed=True)
    tokenizer.save_pretrained(TMP_DIR)
    save_sec = round(time.time() - t_s, 1)
    print(f"[quantize] Saved in {save_sec}s. Verifying checkpoint ...", flush=True)

    ok, stats = _is_valid_fp8_dir(TMP_DIR)
    if not ok:
        raise RuntimeError(f"FP8 compression verification failed at {TMP_DIR}: {stats}")

    os.replace(TMP_DIR, OUT_DIR)
    hf_vol.commit()
    total_sec = round(time.time() - t0, 1)
    print(
        f"[quantize] DONE in {total_sec}s (load={load_sec}s, quant={quant_sec}s, save={save_sec}s) | {stats}",
        flush=True,
    )
    return {
        "status": "quantized",
        "out_dir": OUT_DIR,
        "elapsed_sec": total_sec,
        "load_sec": load_sec,
        "quant_sec": quant_sec,
        "save_sec": save_sec,
        **stats,
    }


@app.local_entrypoint()
def main(force: bool = False) -> None:
    res = quantize_olmo_fp8.remote(force=force)
    print(json.dumps(res, indent=2))
