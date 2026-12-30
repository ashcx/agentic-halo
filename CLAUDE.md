# Agentic HALO — Coding Agent Instructions

When asked to write, rewrite, paraphrase, or humanize an essay, article, speech, or report in this repository, **read and follow [`.agents/skills/halo-writer/SKILL.md`](.agents/skills/halo-writer/SKILL.md)** from Stage -1 through Stage 4.

- Stage -1 automatically checks Python/Modal authentication and deploys `halo_engine/modal_server.py` (which loads the public pre-quantized 8-bit `OLMo-2-32B` model from Hugging Face—no quantization step needed).
- Always keep `./halo` receipt-locked (`--min-copy 0.85`, `0` em-dashes, `<= 1%` Stage-3 microfix).
