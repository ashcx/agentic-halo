# Agentic HALO

**Autoregressive Base-LM Writing & Paraphrasing With Pre-2023 Human Style Primers, Modal vLLM FP8 Continuous Batching, and Receipt-Locked Verification.**

Agentic HALO separates **planning and fact curation** (handled by a coding/writing agent) from **surface token generation** (handled by an unaligned, zero-RLHF base language model: `allenai/OLMo-2-0325-32B` in lossless `FP8_DYNAMIC`). Instead of rewriting text with an instruction-tuned LLM—which leaves strong RLHF statistical fingerprints—the agent steers a base model with short `0–4` word prompts and compiles the final essay from contiguous, cryptographically receipt-locked base-LM spans (`88–96%` base-LM copy rate).

Built through a 10-phase empirical study (`v0` → `v9`, **44 commercial detector evaluations** logged in [`research_archive/`](research_archive/)), inspired by **HIP** (*Base Models Look Human to AI Detectors*, `arXiv:2605.19516`) and **HALO** (*Agents Can Use Base Models to Evade AI Detection*, `arXiv:2609.31876`).

---

## Key Results (`v9: T9_FP8_SweetSpot`)

Evaluated across 3 benchmark essays (**Camcorders**, **mRNA Vaccines**, **Tokyo Zoning**), comparing the original AI drafts against our best configurations (`AI%` — lower is better):

| Run | Engine / Key Settings | Pangram AI% (Cam / mRNA / Tokyo) | GPTZero AI% (Cam / mRNA / Tokyo) | ZeroGPT AI% (Cam / mRNA / Tokyo) | Avg Copy | NLI Contra | Prose Quality |
|---|---|---:|---:|---:|---:|---:|---|
| `ORIGINAL` | Source AI drafts | — | — | — | 0.00 | 0.000 | Dense textbook (`FKGL 13–18`) |
| `T5` | `hf_8bit`, `T=1.13–1.22`, `0` EmD, `~$1.35/essay` | `0 / 0 / 0` (**0.0%**) | `0 / 6 / 4` (3.3%) | `0 / 0 / 37.1` (12.4%) | 0.924 | 0.0030 | Good mRNA, jerky Camcorders, ESL Tokyo |
| `T6` | `vllm_fp8`, `T=1.06`, `18/18` microfix, `$0.25/essay` | `17 / 0 / 0` (5.7%) | `0 / 0 / 0` (**0.0%**) | `66.8 / 3.6 / 49.6` (40.0%) | 0.864 | 0.0034 | Clean, enjoyable prose |
| `T7a` | `vllm_fp8`, `T=1.12`, `6/2/2` EmD, `$0.53/essay` | `44 / 27 / 0` (23.7%) | `8 / 10 / 2` (6.7%) | `15 / 37 / 69` (40.3%) | 0.896 | 0.0029 | Clean prose, bloated 6 paras |
| `T8` | `vllm_fp8`, `T=1.15`, loose floor, `$0.21/essay` | `0 / 0 / 19` (6.3%) | `10 / 19 / 0` (9.7%) | `0 / 14 / 82` (32.0%) | 0.868 | 0.0045 | Awkward purple phrases & choppy stubs |
| **`T9`** | **`vllm_fp8_async`, `T=1.10`, `0` EmD, strict native floor** | **`0 / 0 / 0` (0.0%)** | **`0 / 8 / 0` (2.7%)** | **`26 / 55 / 0` (27.0%)** | **0.895** | **0.0031** | **Clean magazine prose; Tokyo `0/0/0` sweep** |

### Honest Limitations & Empirical Findings
1. **Supervised Open-Weight Classifiers (`Originality.ai`):** On `T9` Tokyo (`0%` Pangram / `0%` GPTZero / `0%` ZeroGPT), Originality.ai flagged `88%` AI while scoring the verified 2006 human primer (`tokyo.txt`) at `98%` Human. This confirms that aggressive supervised classifiers trained on open-weight models and paraphrasers can still detect the combination of post-2023 base-LM smoothness (`OLMo-2-0325-32B`) and heavy Best-of-N selection.
2. **Prose Craft vs. Frontier LLMs:** Purely on writing craft, `T9` essays are more readable and human-paced than dense AI originals (`FKGL 9–13` vs. `13–18`), roughly **85–90% of the way to publication-ready**, with small draft-level blemishes (occasional contractions, loose transitions) best cleaned up by a 5-minute human read-through.
3. **1-to-1 LLM Token Contamination:** Editing even `16.1%` of words with an instruction-tuned LLM immediately re-contaminates Pangram/GPTZero/ZeroGPT; Stage-3 microfixes must stay `<= 1%` (strictly mechanical fixes) and preserve `copy_rate >= 0.85`.
4. **FP8 vs. 4-bit AWQ (`T7a` vs. `T7b`):** Lossless `FP8_DYNAMIC` beat `W4A16` AWQ on raw lexical richness (`MATTR-100`) and subjective readability across all 3 topics because `Olmo2ForCausalLM` is missing from `llmcompressor`'s AWQ smoothing registry (leaving 6/7 linear layers as unsmoothed RTN 4-bit).

Full experiment logs and all 44 commercial evaluations live in [`research_archive/RESEARCH_LOG.md`](research_archive/RESEARCH_LOG.md) and [`research_archive/commercial_evals.csv`](research_archive/commercial_evals.csv).

---

## Architecture

```mermaid
flowchart LR
    S0["Stage 0: Style Primer\n(Pre-2023 English primary source)"] --> S1["Stage 1: Architect\n(Fact ledger + narrative arc)"]
    S1 --> S2["Stage 2: Autoregressive Curation\n(Parallel section writers + ./halo continue)"]
    S2 <--> GPU["Modal L40S: OLMo-2-32B FP8\nAsyncLLMEngine + Prefix Cache + Desklib"]
    S2 --> S3["Stage 3: Read-Aloud Audit\n(<=1% microfix scored on Modal T4)"]
    S3 --> S4["Stage 4: Receipt-Locked Build\n(SHA-256 + >=0.85 copy + 0 8-gram leaks)"]
```

### Zero-Loss Compute Optimizations (`halo_engine/modal_server.py`)
- **`vllm.AsyncLLMEngine` continuous batching** on a single `L40S` (`max_containers=1`, `max_num_seqs=24`, lossless `FP8_DYNAMIC` weights + `bfloat16` KV cache) — measured **`2.64×` 3-way concurrent speedup** (`11.42s` combined vs. `30.11s` serialized, `6.26–7.01s/batch`).
- **Steered `\n\n` early-stop** to avoid decoding discarded second paragraphs.
- **Append-only `800w` rolling draft window** for near-100% vLLM KV prefix-cache reuse across `p1–p7`.
- **T4-first batched `ScorerWorker`** (`gpu=["T4", "L4", "A10", "L40S"]`) for Stage-3 `microfix` Desklib checks (`diff = 0.0000` parity vs. L40S, eliminating L40S cold wakeups) and 18-essay NLI/BGE/Desklib scoring in `45.4s` (`~$0.007`).

---

## Quickstart (Modal Serverless GPUs)

### 1. Prerequisites
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
modal setup
```

### 2. Pre-Quantize `OLMo-2-0325-32B` to `FP8_DYNAMIC` Once (~5 min on H100, ~$0.31)
Saves the `31 GiB` compressed-tensors checkpoint to the persistent Modal Volume `hip-bench-v3-hf-cache`:
```bash
modal run halo_engine/quantize_olmo_fp8.py
```

### 3. Deploy the Inference & Scoring Server
```bash
modal deploy halo_engine/modal_server.py
./halo health
```

### 4. Run the Autoregressive HALO Workflow
```bash
# Initialize a run directory with a plan, source, and pre-2023 style primer
./halo init runs/camcorders \
  --plan benchmarks/plans/01_tech_history_camcorders.plan.json \
  --source benchmarks/sources/01_tech_history_camcorders.txt \
  --style-primer benchmarks/primers/camcorders.txt \
  --mode autoregressive --server fp8

# Sample K=5 continuations at T=1.10 with binary [PASS] / [FAIL:AI-TONE] Desklib gate
./halo continue runs/camcorders --steer "Sony's 1983 Betamovie" --new-para --n 5 --temp 1.10 --max-tokens 140

# Append using CLI-enforced SystemRandom selection among ALL clean passing candidates
./halo append runs/camcorders --options '[{"choice":"C0","quote":"..."},{"choice":"C3","quote":"..."}]'

# Check progress, copy rate, em-dashes, and fact ledger coverage
./halo status runs/camcorders

# Optional ultra-sparing Stage-3 mechanical microfix (scored on T4)
./halo microfix runs/camcorders --para p5 --text-file /tmp/edit_p5.txt

# Compile final output strictly from SHA-256 verified receipts
./halo build runs/camcorders --out outputs/camcorders.txt
```

See [`.agents/skills/halo-writer/SKILL.md`](.agents/skills/halo-writer/SKILL.md) for the complete agent skill protocol (Stage 0 dynamic primer discovery through Stage 4 compilation).

---

## Repository Structure

```text
.
├── halo                            # Local CLI entrypoint
├── halo_engine/
│   ├── cli.py                      # Autoregressive continuation, append, undo, microfix, build, score
│   ├── modal_server.py             # Modal AsyncLLMEngine FP8 server + T4 ScorerWorker
│   ├── text_ops.py                 # Copy-rate verification, 8-gram leak checks, microfix diff guardrails
│   ├── quantize_olmo_fp8.py        # One-time offline FP8_DYNAMIC quantization script
│   └── quantize_olmo_awq.py        # Offline W4A16 AWQ quantization script (benchmarked in T7b)
├── .agents/skills/halo-writer/
│   └── SKILL.md                    # Agent skill instructions for end-to-end essay/report drafting
├── benchmarks/
│   ├── sources/                    # 3 benchmark source essays
│   ├── plans/                      # Macro re-outlines & fact ledgers
│   ├── primers/                    # Verified pre-2023 English-original style primers + sources.json
│   └── outputs/                    # T5–T9 final .txt essays + scores_v9.json
└── research_archive/
    ├── RESEARCH_LOG.md             # Full v0–v9 empirical findings (#1–#14)
    ├── commercial_evals.csv        # 44 commercial detector evaluations joined with automated metrics
    └── commercial_evals.json       # Same dataset in JSON
```

---

## License
MIT — see [`LICENSE`](LICENSE). Intended for academic research into AI-detection robustness, base-model prose quality, and human-in-the-loop writing workflows.
