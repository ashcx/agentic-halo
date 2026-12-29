# Research Log: Iterative Base-Model Paraphrasing (HIP) vs. Span-Verified Base-LM Orchestration (HALO)

Comprehensive experimental record across phases **v0 → v1 → v2 → v2.5 → v3 → v3.2 → v4 → v5** (2026-12-26 to 2026-12-29), grounded in exact JSON logs stored in this workspace.
Reference papers:
- **HIP:** Xu et al., *"Base Models Look Human To AI Detectors"* (`arXiv:2605.19516`, local PDF: `2605.19516_Base_Models_Look_Human_To_AI_Detectors.pdf`)
- **HALO:** Dhingra et al., *"Agents Can Use Base Models to Evade AI Detection"* (`arXiv:2609.31876`, local PDF: `2609.31876_Agents_Can_Use_Base_Models_To_Evade_AI_Detection.pdf`)

---

## 1. Experimental Lineage

| Phase | Infrastructure | Core Hypothesis Tested | Data Location |
|---|---|---|---|
| **v0** | Colab (4-bit) | Replicate HIP across Qwen3 `0.6B–8B` & Llama-3 `8B` (R1/R2/R5/R10 + base 4-shot) | `hip_bench/` |
| **v1** | Colab (`bf16` full precision) | Eliminate quantization drift; expand to 10 × 600–1000w essays; test FactGuard, Ping-Pong, ZeroShotSelect; blinded 5-topic qualitative audit (55 ratings) | `hip_bench_bf16/` |
| **v2** | Colab L4 (`228.1 min`, 9/10 tracks) | Paragraph chunking + `FactGuard v2` (EntF1, anti-bloat, DeBERTa-v3 NLI); controlled `A0` (Llama-only) vs `A1` (Ping-Pong) ablation; 1-pass `HALO-Lite` (`Llama-3-8B`, `OLMo-2-32B`, `Gemma-2-27B`) | `hip_bench_v2/outputs/` |
| **v2.5** | Local A/B | Minimal post-HIP surgical fact repair on 3/3 commercial winner `A0_R6` *Tokyo* (`8_A0_R6_tokyo_zoning__surgical_repair.txt`) | `hip_bench_v2/representative/` |
| **v3** | Modal (`L40S` 48GB + `L4` 24GB) | Decoupled async `gpt-6.1-terra` (`effort="low"`, `max_output_tokens=32768`) judging `K=6` HIP (`Llama-3-8B` vs `Qwen3-14B` `bf16`) vs. true span-verified HALO (`OLMo-2-32B` 8-bit, `T=1.05`) | `hip_bench_v3/outputs/` |
| **v3.2** | Modal (`L40S` ×3, `83.2 min`) | Stage-1 macro re-outlining (`gpt-6.1-terra:medium`, `$0.049`, `65.4%` cache hit) + Stage-2 structured verbatim span-splicing (`gpt-6-luna:high`, `$0.639`, `81.5%` cache hit) + co-resident `Desklib` gate on `OLMo-2-32B` 8-bit (`T3v2`) | `hip_bench_v3/outputs/T3v2_*`, `scores_v3v2.json` |
| **v4** | Deployed Modal `OLMo32BServer` (`$0` OpenAI API) | First reusable Agentic HALO (`halo-writer` skill + `./halo` CLI + 3 parallel subscription subagents + guarded Stage-3 `microfix` + receipt lock) (`T4_Agentic_HALO`) | `hip_bench_v4/outputs/`, `halo_engine/` |
| **v5** | Deployed Modal `OLMo32BServer` (`$0` OpenAI API) | Autoregressive Best-of-K Continuation (`./halo continue` + `./halo append`) conditioned on verified pre-2023 human style primers + `0–4`w plain steers (`T5_Autoregressive_HALO`) | `hip_bench_v5/outputs/`, `style_primers/` |

---

## 2. Exact Quantitative Tables

### 2.1 v1 `bf16` Baseline & Blinded 5-Topic Qualitative Audit (Same 5 Topics)
*`QualScore`, `Craft`, and `Fact` come from `hip_bench_bf16/quality_eval_summary.json` (55 blinded ratings across 11 methods × 5 topics: 0 better, 0 comparable, 8 slightly_worse [all R2], 47 much_worse [all R5/R6/R10]).*

| Run (v1 `bf16`, 5-topic mean) | Para | WRat | FKGL | ERec | EPrec | EF1 | HN | R-L | BiDiv | Burst | Sty | Desk | Fake | QualScore | Craft | Fact (1–5) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ORIGINAL` | 6.2 | 1.00 | 16.0 | 100.0% | 100.0% | 100.0% | 0.0 | 1.000 | 0.000 | 0.428 | 0.208 | 93.3% | 96.3% | 98.2* | 98.2 | 5.00* |
| `novel__HIP_FactGuard_Llama8B_R2` | 1.0 | 1.20 | 13.6 | 90.9% | 80.4% | 85.2% | 5.6 | 0.375 | 0.874 | 0.481 | 0.168 | 25.4% | 73.9% | — | — | — |
| `novel__HIP_FactGuard_Llama8B_R5` | 1.0 | 1.25 | 11.7 | 90.7% | 74.2% | 81.1% | 7.8 | 0.297 | 0.910 | 0.527 | 0.150 | 33.8% | 77.7% | — | — | — |
| `novel__HIP_FactGuard_Qwen4B_R5` | 1.0 | 1.14 | 12.6 | 91.5% | 80.6% | 85.3% | 5.2 | 0.340 | 0.892 | 0.490 | 0.172 | 40.5% | 83.4% | — | — | — |
| `novel__HIP_PingPong_8B_R2` | 1.0 | 1.24 | 14.0 | 88.1% | 80.3% | 83.8% | 5.0 | 0.390 | 0.873 | 0.471 | 0.249 | 47.3% | 80.8% | — | — | — |
| `novel__HIP_PingPong_8B_R4` | 1.0 | 1.24 | 13.1 | 83.9% | 74.8% | 78.9% | 5.8 | 0.316 | 0.905 | 0.536 | 0.145 | 30.3% | 82.2% | — | — | — |
| `novel__HIP_PingPong_8B_R6` | 1.0 | 1.27 | 12.4 | 77.6% | 70.8% | 73.9% | 6.2 | 0.279 | 0.916 | 0.582 | 0.127 | 43.6% | 74.2% | — | — | — |

**Blinded quality metric correlations (`n=55`):**
- **`ROUGE-L F1` vs. Blinded `QualScore`:** Pearson `r = +0.670`, Spearman `ρ = +0.702` (#1 quality predictor)
- **`ROUGE-1 F1` vs. Blinded `QualScore`:** `r = +0.597`, `ρ = +0.607`
- **`bigram_div` vs. Blinded `QualScore`:** `r = -0.567`, `ρ = -0.590`
- **`bge_sim` vs. Blinded `QualScore`:** `r = +0.467`, `ρ = +0.470`
- **`word_ratio` vs. Blinded `QualScore`:** `r = -0.402`, `ρ = -0.387`
- **`FRE` (Flesch Reading Ease) vs. Blinded `QualScore`:** `r = -0.306`, `ρ = -0.272` *(anti-correlated: choppy degraded rewrites artificially raise reading ease!)*

### 2.2 v2 Chunked `FactGuard v2` & `HALO-Lite` (5 Topics, 31 Paragraphs)
*Note: `B4_HALO_Gemma3_27B_4bit` errored on first forward pass (`bitsandbytes/nn/modules.py:498`: `assert module.weight.shape[1] == 1` — `transformers 5.x` incompatibility with pre-quantized `unsloth/gemma-3-27b-pt-unsloth-bnb-4bit`). Logged in `hip_bench_v2/outputs/errors.json`.*

| Run (v2 Colab L4, 5-topic mean) | Para | WRat | FKGL | ERec | EPrec | EF1 | HN | R-L | NLIc (m/max) | BGE | BiDiv | Burst | Sty | Desk | Fake |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ORIGINAL` | 6.2 | 1.00 | 16.0 | 100.0% | 100.0% | 100.0% | 0.0 | 1.000 | 0.000/0.000 | 1.000 | 0.000 | 0.428 | 0.208 | 93.3% | 96.3% |
| `A0_Chunked_FGv2_Llama8B_R5` | 6.2 | 1.11 | 10.9 | 94.5% | 89.4% | 91.9% | 2.4 | 0.354 | 0.008/0.043 | 0.960 | 0.887 | 0.585 | 0.087 | 24.0% | 73.6% |
| `A0_Chunked_FGv2_Llama8B_R6` | 6.2 | 1.12 | 10.6 | 94.5% | 88.5% | 91.4% | 2.0 | 0.339 | 0.006/0.027 | 0.959 | 0.893 | 0.605 | 0.069 | 18.1% | 80.3% |
| `A0_Chunked_FGv2_Llama8B_adapt` | 6.2 | 1.12 | 11.1 | 94.5% | 89.2% | 91.7% | 2.0 | 0.351 | 0.006/0.034 | 0.958 | 0.889 | 0.562 | 0.105 | 11.6% | 70.7% |
| `A1_Chunked_FGv2_PingPong_R5` | 6.2 | 1.06 | 11.2 | 88.6% | 88.0% | 88.0% | 2.0 | 0.336 | 0.006/0.025 | 0.954 | 0.902 | 0.538 | 0.105 | 34.7% | 76.3% |
| `A1_Chunked_FGv2_PingPong_R6` | 6.2 | 1.03 | 11.2 | 90.1% | 86.3% | 88.0% | 2.6 | 0.325 | 0.005/0.019 | 0.954 | 0.911 | 0.542 | 0.123 | 21.3% | 62.3% |
| `A1_Chunked_FGv2_PingPong_adapt` | 6.2 | 1.07 | 11.5 | 87.8% | 86.0% | 86.6% | 2.0 | 0.328 | 0.005/0.019 | 0.959 | 0.909 | 0.561 | 0.105 | 14.2% | 73.0% |
| `B1_HALO_Llama3_8B_bf16` | 6.2 | 0.95 | 12.4 | 91.3% | 88.3% | 89.7% | 1.8 | 0.363 | 0.003/0.010 | 0.964 | 0.871 | 0.389 | 0.266 | 77.5% | 93.0% |
| `B2_HALO_OLMo2_32B_4bit` | 6.2 | 0.95 | 12.7 | 93.8% | 90.2% | 91.9% | 1.0 | 0.416 | 0.001/0.003 | 0.965 | 0.842 | 0.365 | 0.298 | 86.2% | 91.3% |
| `B3_HALO_Gemma2_27B_4bit` | 6.2 | 0.97 | 12.5 | 89.8% | 86.5% | 87.9% | 0.4 | 0.304 | 0.006/0.014 | 0.964 | 0.894 | 0.332 | 0.320 | 97.9% | 99.7% |

**Controlled Ping-Pong Drift Ablation (`A0` vs `A1` round logs at R6):**
| Round | `A0` Model | `A0` EntF1 | `A0` BiDiv | `A1` Model | `A1` EntF1 | `A1` BiDiv |
|---:|---|---:|---:|---|---:|---:|
| R1 | `Llama3-8B-HIP` | 93.0% | 0.779 | `Llama3-8B-HIP` | 92.0% | 0.771 |
| R2 | `Llama3-8B-HIP` | 91.0% | 0.842 | `Qwen3-8B-HIP` | 84.2% | 0.862 |
| R3 | `Llama3-8B-HIP` | 91.4% | 0.870 | `Llama3-8B-HIP` | 83.9% | 0.883 |
| R4 | `Llama3-8B-HIP` | 92.2% | 0.887 | `Qwen3-8B-HIP` | 84.0% | 0.897 |
| R5 | `Llama3-8B-HIP` | 89.9% | 0.892 | `Llama3-8B-HIP` | 82.0% | 0.908 |
| R6 | `Llama3-8B-HIP` | 88.6% | 0.900 | `Qwen3-8B-HIP` | 84.5% | 0.919 |

### 2.3 v2.5 Post-HIP Surgical Repair A/B (`07_urban_architecture_tokyo_zoning`)
| Version | Words | Word Change vs Raw | Exact `BiDiv` vs Orig | minPara `BiDiv` | `Burst` CV | Pangram | GPTZero | ZeroGPT |
|---|---:|---:|---:|---:|---:|---|---|---|
| Raw `A0_Chunked_FGv2_Llama8B_R6` | 784 | 0.0% | 0.9352 | 0.9000 | 0.5883 | **100% H** | **90% H (10% AI)** | **0% AI** |
| Repaired `8_A0_R6_tokyo_zoning__surgical_repair.txt` | 748 | **16.1%** | 0.9240 | 0.8952 | 0.5674 | **82% H (18% AI)** | **78% H (22% AI)** | **47% AI** |

### 2.4 v3 Modal `L40S` Pilot (`gpt-6.1-terra`, `effort="low"`, `max_output_tokens=32768`)

**Scoreboard (`hip_bench_v3/outputs/scores_v3.json`):**
| Run (v3 Modal `L40S`) | Topic | P | WRat | FKGL | EF1 | HN | R-L | BiDiv | minPara BiD | Burst | NLIc | Desklib |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ORIGINAL` | camcorders | 6 | 1.00 | 13.2 | 100.0% | 0 | 1.000 | 0.000 | 0.000 | 0.409 | 0.000 | 91.8% |
| `ORIGINAL` | mrna | 6 | 1.00 | 18.4 | 100.0% | 0 | 1.000 | 0.000 | 0.000 | 0.462 | 0.000 | 99.1% |
| `ORIGINAL` | tokyo | 7 | 1.00 | 17.4 | 100.0% | 0 | 1.000 | 0.000 | 0.000 | 0.377 | 0.000 | 99.9% |
| `T1_HIP_LunaJudged_Llama8B` | camcorders | 6 | 1.17 | 9.5 | 88.4% | 5 | 0.344 | 0.891 | 0.847 | 0.496 | 0.001 | 5.8% |
| `T1_HIP_LunaJudged_Llama8B` | mrna | 6 | 1.11 | 12.8 | 95.1% | 1 | 0.470 | 0.805 | 0.000 | 0.466 | 0.001 | 7.4% |
| `T1_HIP_LunaJudged_Llama8B` | tokyo | 7 | 1.14 | 11.2 | 82.8% | 5 | 0.344 | 0.912 | 0.850 | 0.568 | 0.001 | 28.1% |
| `T2_HIP_LunaJudged_Qwen14B` | camcorders | 6 | 1.23 | 11.6 | 89.1% | 6 | 0.349 | 0.897 | 0.815 | 0.403 | 0.000 | 28.8% |
| `T2_HIP_LunaJudged_Qwen14B` | mrna | 6 | 1.17 | 15.1 | 95.2% | 2 | 0.479 | 0.799 | 0.000 | 0.729 | 0.001 | 6.8% |
| `T2_HIP_LunaJudged_Qwen14B` | tokyo | 7 | 1.15 | 12.0 | 87.3% | 4 | 0.381 | 0.890 | 0.820 | 0.494 | 0.000 | 46.0% |
| `T3_HALO_SpanVerified_OLMo32B` | camcorders | 6 | 1.31 | 11.1 | 84.1% | 9 | 0.341 | 0.878 | 0.810 | 0.426 | 0.002 | 15.2% |
| `T3_HALO_SpanVerified_OLMo32B` | mrna | 6 | 1.31 | 12.4 | 83.6% | 0 | 0.297 | 0.887 | 0.857 | 0.476 | 0.002 | 13.5% |
| `T3_HALO_SpanVerified_OLMo32B` | tokyo | 7 | 1.38 | 11.3 | 76.4% | 4 | 0.299 | 0.896 | 0.878 | 0.420 | 0.002 | 57.0% |

**Track Telemetry & API Spend (estimated at `$1/M` in, `$5/M` out for `gpt-6.1-terra`):**
| Track | GPU / Quant | Wall Time | Key Telemetry | API Calls | Tokens (In / Out / Rsn) | Est. API Cost |
|---|---|---:|---|---:|---:|---:|
| `T1_HIP_LunaJudged_Llama8B` | L40S `bf16` merged | 8.7 min | pass `34.5%` (246/713), sandwich `8`, avgR `6.89` | 157 | 186,995 / 34,918 / 15,993 | $0.362 |
| `T2_HIP_LunaJudged_Qwen14B` | L40S `bf16` merged | 18.5 min | pass `33.2%` (238/716), sandwich `11`, avgR `7.21` | 169 | 197,510 / 35,879 / 16,431 | $0.377 |
| `T3_HALO_SpanVerified_OLMo32B` | L40S `8-bit LLM.int8()` | 54.8 min | avg copy_rate `0.663` (min `0.447`), AI 8-gram leaks `0` | 216 | 451,843 / 38,425 / 12,797 | $0.644 |

### 2.5 v3.2 Upgraded Span-Splicing HALO (`T3v2` vs. `T3` Baseline)

**Scoreboard (`hip_bench_v3/outputs/scores_v3v2.json`, full-doc NLI):**
| Run | Topic | P | WRat | FKGL | EF1 | HN | R-L | BiDiv | Burst | NLIc | Desklib | Avg Copy |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `T3_HALO_SpanVerified_OLMo32B` | camcorders | 6 | 1.31 | 11.1 | 84.1% | 9 | 0.341 | 0.878 | 0.426 | 0.002 | 15.2% | 0.618 |
| `T3_HALO_SpanVerified_OLMo32B` | mrna | 6 | 1.31 | 12.4 | 83.6% | 0 | 0.297 | 0.887 | 0.476 | 0.002 | 13.5% | 0.691 |
| `T3_HALO_SpanVerified_OLMo32B` | tokyo | 7 | 1.38 | 11.3 | 76.4% | 4 | 0.299 | 0.896 | 0.420 | 0.001 | 57.0% | 0.678 |
| `T3v2_HALO_Splice_OLMo32B` | camcorders | 6 | 1.16 | 10.4 | 62.4% | 4 | 0.177 | 0.949 | 0.504 | 0.005 | 45.4% | 0.966 |
| `T3v2_HALO_Splice_OLMo32B` | mrna | 6 | 1.21 | 11.8 | 60.5% | 6 | 0.177 | 0.934 | 0.843 | 0.002 | 2.1% | 0.890 |
| `T3v2_HALO_Splice_OLMo32B` | tokyo | 6 | 1.12 | 13.2 | 42.3% | 3 | 0.134 | 0.971 | 0.598 | 0.002 | 55.1% | 0.984 |

**`T3v2` Telemetry & Caching:**
- Stage-1 Re-Outliner (`gpt-6.1-terra:medium`): `7` calls, `12,552` in (`65.4%` cached), `8,849` out (`1,136` reasoning), **`$0.049`**. Outline coverage: camcorders `100%`, mRNA `90%`, tokyo `63.6%`.
- Stage-2 Span-Splicer (`gpt-6-luna:high`): `143` calls, `762,243` in (`81.5%` cached), `1,237,430` out (**`1,165,910` reasoning = 94.2%**), **`$0.639`**.
- `avg_copy_rate = 0.947` (`min 0.840`), `0` AI 8-gram leaks, `0` fabricated press attributions, total wall time `83.2 min` across `max_containers=3` `L40S` GPUs (`34.5 GiB` VRAM each).

---

## 3. Complete Commercial Detector Ground-Truth Table
Structured copies saved at `research_archive/commercial_evals.json` and `research_archive/commercial_evals.csv`.

| Phase | Run | Topic | Pangram | GPTZero | ZeroGPT | BiDiv (minP) | Desk | Copy/SW |
|---|---|---|---|---|---|---:|---:|---|
| v1_bf16 | `novel__HIP_FactGuard_Llama8B_R2` | 5-topic mean | not_reported | flagged_ai_paraphrased | flagged_ai_paraphrased | 0.874 | 25.4% | — |
| v1_bf16 | `novel__HIP_FactGuard_Llama8B_R5` | 5-topic mean | human | human | human | 0.910 | 33.8% | — |
| v1_bf16 | `novel__HIP_PingPong_8B_R6` | 5-topic mean | human | human | human | 0.916 | 43.6% | — |
| v1_bf16 | `novel__HIP_FactGuard_Qwen4B_R5` | camcorders | 100%_ai | human | human | 0.873 | 52.0% | — |
| v2_colab | `B1_HALO_Llama3_8B_bf16` | zoning | strongly_ai | strongly_ai | strongly_ai | 0.873 (0.762) | 96.6% | — |
| v2_colab | `B2_HALO_OLMo2_32B_4bit` | vaccines | strongly_ai | strongly_ai | strongly_ai | 0.849 (0.792) | 91.3% | — |
| v2_colab | `A0_Chunked_FGv2_Llama8B_adapt` | hydrothermal | not_reported | mixed_50_50 | human | 0.872 (0.837) | 4.9% | — |
| v2_colab | `A1_Chunked_FGv2_PingPong_adapt` | camcorders | 66%_ai | 88%_human | 52%_ai | 0.901 (0.823) | 13.2% | — |
| v2_colab | `A0_Chunked_FGv2_Llama8B_R6` | vaccines | 100%_human | 100%_originally_ai_paraphrased | 74%_ai | 0.911 (0.869) | 35.6% | — |
| v2_colab | `A0_Chunked_FGv2_Llama8B_R6` | zoning | 100%_human | 90%_human | 0%_ai_human | 0.935 (0.900) | 12.0% | — |
| v2.5_ab_repair | `A0_R6_tokyo_surgical_repair_8` | zoning | 18%_ai | 78%_human | 47%_ai | 0.924 (0.895) | — | — |
| v3_modal | `T1_HIP_LunaJudged_Llama8B` | camcorders | 87%_human | 89%_human_1_sent_ai | 0%_ai_human | 0.891 (0.847) | 5.8% | sw=2 |
| v3_modal | `T1_HIP_LunaJudged_Llama8B` | zoning | 49%_ai | 100%_ai | 100%_ai | 0.912 (0.850) | 28.1% | sw=4 |
| v3_modal | `T1_HIP_LunaJudged_Llama8B` | vaccines | 39%_ai | 100%_ai | 100%_ai | 0.805 (0.000) | 7.4% | sw=2 |
| v3_modal | `T2_HIP_LunaJudged_Qwen14B` | camcorders | 76%_human_paraphrased | 86%_human_1_sent_ai | 0%_ai_human | 0.897 (0.815) | 28.8% | sw=5 |
| v3_modal | `T2_HIP_LunaJudged_Qwen14B` | zoning | 81%_human | 54%_ai_paraphrased | 49.6%_ai_mixed | 0.890 (0.820) | 46.0% | sw=3 |
| v3_modal | `T2_HIP_LunaJudged_Qwen14B` | vaccines | 56%_human | 66%_ai_paraphrased | 100%_ai | 0.799 (0.000) | 6.8% | sw=3 |
| v3_modal | `T3_HALO_SpanVerified_OLMo32B` | camcorders | 100%_human | 90%_human | 0%_ai_human | 0.878 (0.810) | 15.2% | copy=0.62 |
| v3_modal | `T3_HALO_SpanVerified_OLMo32B` | vaccines | 100%_human | 100%_ai_possible_paraphrase | 0%_ai_human | 0.887 (0.857) | 13.5% | copy=0.69 |
| v3_modal | `T3_HALO_SpanVerified_OLMo32B` | zoning | 94%_human_6%_ai | 62%_human_35%_ai_3%_mixed | 66.1%_ai | 0.896 (0.878) | 57.0% | copy=0.68 |
| v3.2_modal | `T3v2_HALO_Splice_OLMo32B` | camcorders | 57%_human_43%_ai | 87%_human_13%_ai_lines_at_end | 0%_ai_human | 0.949 | 45.4% | copy=0.97 |
| v3.2_modal | `T3v2_HALO_Splice_OLMo32B` | vaccines | 86%_human_14%_ai | 89%_human | 0%_ai_human | 0.934 | 2.1% | copy=0.89 |
| v3.2_modal | `T3v2_HALO_Splice_OLMo32B` | zoning | 100%_human | 100%_human | 0%_ai_human | 0.971 | 55.1% | copy=0.98 |
| v4_agentic_halo | `T4_Agentic_HALO` | camcorders | 60%_human_40%_ai | 39%_human_61%_ai | 42.2%_ai | 0.913 | 5.1% | copy=0.82 |
| v4_agentic_halo | `T4_Agentic_HALO` | vaccines | 82%_human_18%_ai_at_end | 96%_human_4%_ai | 0%_ai_human | 0.924 | 1.9% | copy=0.79 |
| v4_agentic_halo | `T4_Agentic_HALO` | zoning | 83%_human_17%_ai_one_area | 89%_human_11%_ai_p6_flagged | 86.1%_ai | 0.910 | 6.0% | copy=0.82 |
| v5_autoregressive_halo | `T5_Autoregressive_HALO` | camcorders | **100%_human_0%_ai** | **99%_human_1%_mixed** | **0%_ai_human** | 0.909 | 1.5% | copy=0.90 |
| v5_autoregressive_halo | `T5_Autoregressive_HALO` | vaccines | **100%_human_0%_ai** | **94%_human_6%_ai** | **0%_ai_human** | 0.937 | 5.7% | copy=0.92 |
| v5_autoregressive_halo | `T5_Autoregressive_HALO` | zoning | **100%_human_0%_ai** | **96%_human_4%_ai** | 37.1%_ai | 0.957 | 2.5% | copy=0.95 |
| v6_polished_autoregressive_halo | `T6_Polished_Autoregressive_HALO` | camcorders | 83%_human_17%_ai | **100%_human** | 66.8%_ai | 0.916 | **1.6%** | copy=0.85 |
| v6_polished_autoregressive_halo | `T6_Polished_Autoregressive_HALO` | vaccines | **100%_human_0%_ai** | **100%_human** | **3.6%_ai** | 0.936 | **1.7%** | copy=0.89 |
| v6_polished_autoregressive_halo | `T6_Polished_Autoregressive_HALO` | zoning | **100%_human_0%_ai** | **100%_human** | 49.6%_ai | 0.943 | **1.4%** | copy=0.86 |
| v7_fp8_vs_awq4 | `T7a_FP8_HALO` | camcorders | 56%_human_44%_ai | 92%_human_8%_ai | 15%_ai | 0.949 | **1.1%** | copy=0.89 |
| v7_fp8_vs_awq4 | `T7a_FP8_HALO` | vaccines | 73%_human_27%_ai | 90%_human_10%_ai | 37%_ai | 0.945 | **0.5%** | copy=0.89 |
| v7_fp8_vs_awq4 | `T7a_FP8_HALO` | zoning | **100%_human_0%_ai** | 98%_human_2%_ai | 69%_ai | 0.951 | **0.5%** | copy=0.91 |
| v7_fp8_vs_awq4 | `T7b_AWQ4_HALO` | camcorders | 79%_human_21%_ai | 98%_human_2%_ai | **0%_ai_human** | 0.947 | 3.2% | copy=0.88 |
| v7_fp8_vs_awq4 | `T7b_AWQ4_HALO` | vaccines | 73%_human_27%_ai | 97%_human_3%_ai | 31%_ai | 0.940 | **0.3%** | copy=0.92 |
| v7_fp8_vs_awq4 | `T7b_AWQ4_HALO` | zoning | **100%_human_0%_ai** | **100%_human** | 43%_ai | 0.943 | 1.4% | copy=0.89 |
| v8_fp8_random_select | `T8_FP8_RandomSelect` | camcorders | **100%_human_0%_ai** | 90%_human_10%_ai | **0%_ai_human** | 0.934 | **0.5%** | copy=0.86 |
| v8_fp8_random_select | `T8_FP8_RandomSelect` | vaccines | **100%_human_0%_ai** | 81%_human_19%_ai | 14%_ai | 0.933 | 2.4% | copy=0.88 |
| v8_fp8_random_select | `T8_FP8_RandomSelect` | zoning | 81%_human_19%_ai | **100%_human** | 82%_ai | 0.959 | **0.2%** | copy=0.87 |
| v9_fp8_sweetspot | `T9_FP8_SweetSpot` | camcorders | **100%_human_0%_ai** | **100%_human** | 26%_ai | 0.951 | 5.0% | copy=0.88 |
| v9_fp8_sweetspot | `T9_FP8_SweetSpot` | vaccines | **100%_human_0%_ai** | 92%_human_8%_ai | 55%_ai | 0.924 | 3.2% | copy=0.89 |
| v9_fp8_sweetspot | `T9_FP8_SweetSpot` | zoning | **100%_human_0%_ai** | **100%_human** | **0%_ai_human** | 0.956 | **1.0%** | copy=0.91 |

---

## 4. Ten Key Empirical Findings & Negative Results

1. **Multi-Round Precision & Quality-Evasion Tradeoff (v1):**
   Blinded evaluation proved `ROUGE-L F1` (`r = +0.670`) predicts human-perceived rewrite quality far better than readability formulas (`FRE` was *anti-correlated*, `r = -0.306`, because choppy degraded prose raises ease scores). R2 preserved quality (`55.6`) but was flagged as AI-paraphrased; R5/R6 passed 4/4 commercial detectors but collapsed to 1 wall-of-text paragraph (`QualScore 47.2 / 34.8`).

2. **Paragraph Chunking Fixed Structure, But Ping-Pong Caused a Round-2 Drift Cliff (v2 `A0` vs `A1`):**
   Chunking + `FactGuard v2` restored `6.2/6.2` paragraphs, lifted `EntF1` (`81.1% → 91.9%`), cut bloat (`1.25 → 1.03–1.12`), and dropped `NLI_contra` to `0.005–0.008`. Controlled `A0` vs `A1` ablation proved alternating into `Qwen3-8B-HIP` triggered an immediate **`-7.9 pp` EntF1 drop at Round 2 (`92.0% → 84.2%`)** while `A0` stayed at `88.6–93.0%` through R6.

3. **Local Proxy Calibration (`min_para BiDiv` + `Desklib`; `FakeSpot` Invalidated):**
   Across real commercial checks, **`FakeSpot` was uninformative noise** (`92% AI` on `A0_R6` *Tokyo* when Pangram/GPTZero/ZeroGPT scored 90–100% Human). **`Desklib`** and **`min_para BiDiv`** tracked real detector outcomes cleanly: `A0_R6` *Tokyo* (every paragraph `BiDiv >= 0.900`, `Desklib 12.0%`) swept 3/3 commercial detectors; `A0_R6` *mRNA* (P3–P5 stalled at `0.869–0.890`, `Desklib 35.6%`) failed GPTZero + ZeroGPT.

4. **The 1-to-1 LLM Contamination Law (v2.5 A/B & v3 Replication):**
   Editing **`16.1%`** of words across 6/7 paragraphs in `8_A0_R6_tokyo_zoning__surgical_repair.txt` — even in deliberately casual voice with zero em-dashes and preserved `BiDiv = 0.924` / `Burst = 0.567` — caused **Pangram `0% → 18% AI`**, **GPTZero `10% → 22% AI`**, and **ZeroGPT `0% → 47% AI`**. This replicated directly in v3:
   - `T1` *Camcorders* (post-repair paragraphs got 5 HIP rounds) → `87% H` Pangram / `11%` GPTZero / `0%` ZeroGPT.
   - `T1` *Tokyo* (`P6` got only 1 post-repair HIP round) → `49% AI` Pangram / `100%` GPTZero / `100%` ZeroGPT.
   - `T1`/`T2` *mRNA* (`P3` stalled after R2 repair with 0 post-repair passes) → `39–44% AI` Pangram / `66–100%` GPTZero / `100%` ZeroGPT.

5. **`HALO-Lite` (0/6) vs. True Span-Verified HALO (`98.0%` Avg Pangram Human) on Identical `OLMo-2-32B` Weights:**
   Structured `Notes → Draft` prompting (`v2 B2`, `T=0.85`) pushed even a zero-RLHF 32B base model into low-perplexity encyclopedia mode (`Burst 0.17–0.39`, `Desklib 91–99%`, **0/6 commercial pass**). Switching to **true HALO (`v3 T3`, natural mid-essay prefixes at `T=1.05` + verbatim span verification, `0` AI 8-gram leaks)** flipped results to **`100% / 100% / 94%` Human on Pangram** and **`0% / 0%` AI on ZeroGPT** (*camcorders* & *mRNA*) — **even at only `0.663` mean `copy_rate`!** Crucially, per-paragraph logs explain *exactly* why AI flags appeared at the end:
   - `T3` *Tokyo*: `P1–P4` averaged `0.747` base-LM `copy_rate`, while **`P5–P7` fell to `0.558, 0.583, 0.615`** (~40% `gpt-6.1-terra` tokens).
   - `T3` *mRNA*: `P1–P5` averaged `0.718`, while **`P6` fell to `0.558`**.

6. **Model-Family & Scale Findings (HIP Ceiling):**
   Both `Qwen3-8B-HIP` (v2) and **`Qwen3-14B-Base-HIP` in full `bf16` (v3 `T2`)** underperformed `Llama-3-8B-HIP` (`T1`) on speed (`18.5 min` vs `8.7 min`), judge pass rate (`33.2%` vs `34.5%`), sandwich repairs (`11` vs `8`), and `Desklib` (`28.8–46.0%` vs `5.8–28.1%`), confirming the synthetic mid-training penalty noted in `arXiv:2609.31876` Table 5. More broadly, `Llama-3-8B-HIP` hits a hard **prose-quality & paraphrase ceiling** (choppiness, stuttering, *"likely paraphrased"* flags), making **True HALO (`OLMo-2-32B`)** the clearly superior path forward.

7. **Judge-Design & Systems Lessons:**
   - **Reasoning `max_output_tokens` starvation:** Responses API caps *reasoning + visible output* together (`2048` truncated `gpt-6-luna` `high` mid-JSON; raising to `32768` eliminated all truncations).
   - **Strict Unicode diacritic deadlock:** `gpt-6.1-terra` rejected 100% of `mrna P3` candidates on both `T1` and `T2` largely because `Karikó` dropped its `ó` accent (`Karik` / `Kariko`). Always whitelist benign diacritic stripping and restore proper nouns deterministically afterward.
   - **Best-of-N RLHF polish leakage:** Judges should enforce **negative constraints only** (`PASS/FAIL` facts/grammar), never rank by eloquence, while local evasion metrics select among passing candidates.
   - **Modal Serverless GPU win:** Decoupling async CPU `AsyncOpenAI` orchestration from warm `L40S` workers cut Track 1 from `~45 min` (Colab) → **`8.7 min`** (Modal, `~$1.38` API total across all 3 tracks), with **zero `A100-80GB` required** (`Qwen3-14B` ran full `bf16`, `OLMo-2-32B` ran `8-bit LLM.int8()`). Note: specify GPU fallback lists (`gpu=["L40S", "L4", "A10", "T4"]`) to avoid queue stalls (`L4` alone stalled >11 min).

8. **Macro Re-Outlining + High-Copy Splicing Broke GPTZero & ZeroGPT, While Revealing the `OLMo-2` SEO-Prose & Seam-Quality Traps (v3.2 `T3v2`):**
   - **Commercial breakthroughs:** `T3v2` lifted 3-essay average **GPTZero Human from `51% → 92%` (+41 pp)** and dropped **ZeroGPT AI from `22% → 0%` (`0% / 0% / 0%` sweep)**. *Tokyo* swept **`100%` GPTZero / `100%` Pangram / `0%` ZeroGPT**, and *mRNA* became the **first run in the entire study to break GPTZero's 100% AI-paraphrase wall (`0% → 89% Human`)**.
   - **Why *Camcorders* regressed on Pangram (`100% → 57% H / 43% AI`) despite `0.97` `copy_rate`:** Per-paragraph logs showed P1–P4 passed `Desklib` (`0.005–0.078`), while **P5 + P6 (`38.4%` of the essay) failed `Desklib` (`0.832`, `0.746`)** even at `0.99` verbatim `copy_rate`—and the fallback `score_key` ranked `copy_rate` *above* `-desklib`, actively picking the `0.99` AI-sounding drafts! Same on *mRNA*: only P1 failed `Desklib` (`0.380`, `19.5%` of essay), matching Pangram's `14% AI`. **Takeaway:** `copy_rate` alone is insufficient because post-2023 base models (`OLMo-2-32B`) can emit low-entropy SEO/summary prose unless gated by `Desklib` and narrative-register prefixes.
   - **Craft & factuality tradeoffs of rigid `0.95` splicing:** `_find_verbatim_snap` stripped trailing periods on fallback matches and `_smart_join` concatenated raw boundaries (`".; yet"`, `"single unit. and shoot"`, lowercase starts). Without an entity-recall gate or span-level fact verifier, `EntF1` plunged (`84/84/76% → 62/61/42%`) and `OLMo-2-32B` imported external hallucinations (`JR East` operating the Tokaido Shinkansen, `"Japan's rapid population growth"`, `"Aminco-Berkey"`, `"the Center's collection"`, `"Moderna's flu vaccine did not go into the clinic"`). Meanwhile, mRNA's over-aggressive re-outline opened cold on niche jargon (`"RNases degrade naked RNA in minutes"`), whereas Tokyo's concrete scene hook (Ikebukuro station) read naturally and swept 3/3 detectors.

9. **Jigsaw-Puzzle Sharding + Long LLM Glues + GPT-4 Prefix Echoing (v4 `T4_Agentic_HALO`):**
   - **Major wins (`$0` OpenAI API):** `T4` lifted 3-essay `EntF1` from `55.6% → 89.4%` (`92.0% / 87.0% / 89.3%`), dropped full-doc `Desklib` to `5.1% / 1.9% / 6.0%`, eliminated every OLMo factual hallucination and punctuation scar, and pushed *mRNA* to **`96%` Human GPTZero / `0%` ZeroGPT** with a clean Karikó human-story opening.
   - **Exact forensic cause of remaining commercial flags:** Segment provenance inspection showed that lowering `copy_rate` to `0.78` without a hard cap on `glue` length while packing 5–6 facts/paragraph caused subagents to type **6–12 word frontier-LLM glue clauses** (`mRNA p6` ended with an 11-word 100%-subagent glue sentence matching Pangram's `18%` "at the end" flag; *Tokyo* opened every paragraph with 6–12w LLM glues driving `86.1%` ZeroGPT; *Camcorders* chopped OLMo into ~10w shards with 6–7 glues/para driving `61%` GPTZero / `40%` Pangram / `42.2%` ZeroGPT). Moreover, dense paired-em-dash prefixes caused `OLMo-2-32B` to mirror "old GPT-4" syntax in *Tokyo* `p6`.
   - **Architectural pivot (`T5_Autoregressive_HALO`):** Replace jigsaw-puzzle sharding with **Autoregressive Best-of-K Continuation** conditioned on **verified pre-2023 human style primers** matched to the essay's genre on an unrelated topic (`--style-primer`), steering beat-by-beat with tiny `0–3` word plain nudges and appending 1–3 contiguous untouched OLMo sentences per step.

10. **Autoregressive Continuation + Pre-2023 Human Primers Achieved 100% Pangram & 96.3% Avg GPTZero Human Across All 3 Essays (v5 `T5_Autoregressive_HALO`):**
    - **Commercial breakthrough (`$0` OpenAI API):** `T5` swept **100% Human (0% AI) on Pangram across all 3 essays**, **`99% / 94% / 96%` Human on GPTZero**, and **`0% / 0%` ZeroGPT** on *Camcorders* & *mRNA* (`37.1%` on *Tokyo*), with full-doc `Desklib` at `1.5% / 5.7% / 2.5%` (3.2% avg), `copy_rate = 0.903–0.945`, and `0` em-dashes.
    - **Prose-craft & corpus-register diagnosis:** *mRNA* (conditioned on a formal 2017 NIH/PMC review at `T=1.08`) earned high user praise (*"excellent, easy to read"*) while passing 3/3 detectors—proving sloppy prose is NOT required for evasion. *Tokyo* sounded awkward/ESL because `OLMo-2-32B`'s urbanist-blog pretraining tail + `T=1.15–1.20` + an overly sensitive `+0.08` microfix delta cap let forum idioms (`"don't do neighborhood input"`, `"with a hand in rail"`, missing verbs) survive. *Camcorders* felt jerky because `p2–p6` all opened with `"In <year>,"` steers.
    - **Systems cost diagnosis (`T5` → `T6`):** `vllm 0.9.2` conflicted with `transformers 5.27`, silently falling back to slow `hf_8bit` (`~40s/batch`), and lack of inline `Desklib` pre-scoring caused `119/187` (64%) wasted batches (~`$1.35/essay`). Fixing `vLLM FP8` + prefix caching on 1 shared `L40S` + inline batched `Desklib` pre-scoring + `n=6, max_tokens=95` targets a ~15–20× GPU cost reduction (~`$0.05–$0.10/essay`) while keeping lossless FP8 precision.

11. **Pre-Quantized `vLLM FP8` Cut Cost 5.4× & Hit 100% GPTZero, While Lower `T=1.06` / Short `95`-Token Chunks / Heavy Microfixing Created a Prose-vs-ZeroGPT Tradeoff (v6 `T6_Polished_Autoregressive_HALO`):**
    - **Systems win:** Pre-quantizing `OLMo-2-0325-32B` once offline via `llmcompressor==0.6.0` (`FP8_DYNAMIC`, `30.99 GiB` on `/cache/hf/olmo2-32b-fp8`, `279.3s` H100 `~$0.31` one-time) unlocked native `vLLM FP8` + prefix caching on `L40S` (`5.3s` warm, `7.89s/batch` incl. inline Desklib vs `~40s/batch` in `T5`), cutting total 3-essay GPU cost from **`~$4.05` (`$1.35/essay`) → `$0.757` (`$0.252/essay`)**.
    - **Commercial & craft outcomes:** GPTZero jumped to **`100% / 100% / 100%` Human** (vs `99/94/96%` in `T5`), full-doc `Desklib` halved to **`1.6% / 1.7% / 1.4%`** (best ever), `BGE` peaked at `0.959`, and the user strongly preferred `T6` prose (Tokyo `FKGL` rose `9.9 → 13.2`). *mRNA* cleanly swept 3/3 (`100%` GPTZero, `100%` Pangram, `3.6%` ZeroGPT), while *Camcorders* regressed (`83%` Pangram, `66.8%` ZeroGPT) and *Tokyo* ZeroGPT crept (`37.1% → 49.6%`).
    - **Exact 3-variable root cause (`draft_state.json`):** (a) Dropping `--temp` to `1.06` (`Camcorders` flat `1.06` on 28/28 chunks vs `T5`'s `1.17`) smoothed token perplexity — nicer to read, easier for ZeroGPT to flag; (b) cutting `--max-tokens` to `95` shrunk chunks to `21.4–23.9w` (more steer seams); (c) applying Stage-3 `microfix` to `18/18` paragraphs (`3.0–3.6%` vs `0–0.5%` in `T5`) dragged post-MF `copy_rate` down to `0.849` (*Camcorders*) / `0.858` (*Tokyo*). **Fix tested in `T7`:** `--temp 1.12`, `--max-tokens 150`, `copy_rate >= 0.90`, sparing `<= 1%` microfix, plus head-to-head `FP8` vs `4-bit AWQ`.

12. **`FP8` vs `AWQ4` Raw-Pool Gap & The Best-of-N RLHF Selection Leakage / Goodhart Discovery (v7 `T7a_FP8_HALO` vs `T7b_AWQ4_HALO`):**
    - **`FP8` vs `AWQ4` prose & raw pool:** User strongly preferred `FP8`'s character and readability; raw candidate pools (`2,812` cands before curation) confirmed `FP8` beat `AWQ4` on all 3 topics in `MATTR-100` (`0.809/0.797/0.838` vs `0.781/0.786/0.806`) and usable `Desk <= 0.20` rate (`80.4%/83.0%/88.4%` vs `72.1%/80.6%/62.9%`). Two causes: `Olmo2ForCausalLM` is missing from `llmcompressor==0.6.0`'s `AWQ_MAPPING_REGISTRY` (leaving 6/7 linear layers including attention as unsmoothed RTN 4-bit), plus 4-bit tail-logit noise at `T=1.12`. Decision: **standardize on lossless `vllm_fp8` on Modal** (and `Q6_K`/MLX-6bit on Apple Silicon).
    - **Why AI detection rose despite `copy_rate 0.88–0.92`:** Forensic correlation matrix across all 12 `T5–T7b` essays revealed three dominant signals directly matching `arXiv:2609.31876` (HALO Tables 1, 4, 6 & Appendix B — where raw unselected `OLMo-2-32B` scores `3.3%` Pangram 4, yet Opus-selected HALO at `p=0.90` jumps to `24.2%`):
      1. **Em-dashes (`r(PG)=+0.725`, `r(GZ)=+0.562`):** Relaxing the `T5` `0`-em-dash ban let `T7a Camcorders` slip 6 em-dashes → `44%` Pangram AI (vs `0` em-dashes in `T5` → `0% / 0% / 0%`).
      2. **Best-of-N RLHF selection leakage & Desklib Goodharting (`r(mean_p_desk, PG)=-0.692`, `r(batches, Mean3)=+0.592`):** Inspecting `76–107` batches (`455–640` candidates) and minimizing exact inline `Desklib` down to `0.004` steered `OLMo-2` straight back toward frontier-LLM polish.
      3. **Dense long paragraphs/sentences (`r(max_sw, PG)=+0.515`, `r(paras, PG)=-0.546`):** Packing into 6 paragraphs (`167–197w`, `maxS=46w`) raised Pangram flags vs `T5`'s 7 breathable paragraphs.
    - **Fix tested in `T8_FP8_RandomSelect`:** Binary Desklib gate (`PASS` vs `FAIL:AI-TONE`, hiding exact decimals), CLI-enforced **Filter-Then-Random-Pick** (`--options` random choice via `SystemRandom`), hard `0` em-dash rejection, `T=1.15`, `--n 5 --max-tokens 135`, 7 breathable paragraphs (`~95–135w`, `maxS<=32w`), and `<= 1%` sparing microfix.

13. **Binary Desklib + Random Selection Slashed Cost 2.48× & Restored 0% Pangram, While Revealing the `T=1.15` / Low-Floor / Short-Chunk Prose Regression (v8 `T8_FP8_RandomSelect`):**
    - **Major evasion & cost wins:** Restoring hard `0` em-dashes + binary `[PASS]` Desklib + `SystemRandom` `--options` selection snapped **Pangram back to `0%` AI on both *Camcorders* and *mRNA*** (`100% / 100% / 81%` Human; ZeroGPT `0% / 14% / 82%`, GPTZero `10% / 19% / 0%` AI; full-doc `Desklib` `0.45% / 2.41% / 0.21%`) while cutting FP8 cost **2.48×** (`$0.529 → $0.213/essay`, `139` batches total, `25.9%` waste vs `70.6%` in `T7a`).
    - **Exact 3 root causes of `T8`'s awkward prose & GPTZero creep:** (1) `T=1.15` pushed `OLMo-2-32B` into jarring purple phrases (`"workday millions hurtle in"`, `"urbanistically positive"`); (2) an overly permissive native-English floor before `--options` let typos (`"with a an adapter"`) and abstract policy-boilerplate wrapups (*Tokyo* p6–p7) enter the random pool; (3) stitching **5–8 tiny `15w` stubs per paragraph** (`40` chunks in *Camcorders*, `8` in *mRNA* `p7`) dropped `copy_rate` to `0.857–0.880` and introduced choppiness.
    - **Sweet-spot fix (`T9_FP8_SweetSpot`):** **`T=1.10`** (`1.09–1.11`, escalate to `1.14` only if 0 `[PASS]`), **`--n 5 --max-tokens 140`**, **Two-Gate strict native-English floor BEFORE `--options` random pick**, **2–4 longer contiguous chunks/para (`30–50w`, `Copy >= 0.90`)**, concrete grounded steers, hard `0` em-dashes, and zero-quality-impact `AsyncLLMEngine` continuous batching on `max_containers=1` L40S + `\n\n` early-stop + `scaledown_window=45`.

14. **`T9_FP8_SweetSpot` Achieved 0% Pangram Across All 3 Essays, 97.3% Avg GPTZero Human, & a 0%/0%/0% Sweep on Tokyo With Clean FP8 Prose — Plus Zero-Loss Compute Wins & Originality.ai Base-LM Limit (v9 `T9_FP8_SweetSpot`):**
    - **Best overall prose + academic-detector result:** `T9` swept **0% AI on Pangram across all 3 essays (`100% / 100% / 100%` Human)** and hit **`0% / 8% / 0%` AI on GPTZero (`97.3%` avg Human)**, while **Tokyo Zoning achieved a perfect `0% / 0% / 0%` sweep** (Pangram / GPTZero / ZeroGPT) after re-rolling `p4–p7` with `3` contiguous chunks, `0–2` word steers, and `0.926–0.957` copy rate (`0.908` essay avg, `0` em-dashes, `0` parens). Full-doc `Desklib` landed in the non-Goodharted `1.0%–5.0%` band (`3.1%` avg), `mRNA` hit `EF1 = 86.6%` (`0.14%` T4 microfix), and `NLI_contra` stayed at `0.002–0.005`.
    - **Zero-loss compute architecture verified:** Moving `OLMo32BServer` to `vllm.AsyncLLMEngine` (`max_containers=1`, `max_num_seqs=24`, lossless `FP8_DYNAMIC` weights + `bfloat16` KV cache, steered `\n\n` early-stop, `scaledown_window=45`) achieved **`2.64×` 3-way concurrent speedup** (`11.42s` combined vs `30.11s` serialized) and dropped per-batch GPU time to `6.26–7.01s/b`. Moving `ScorerWorker` to `gpu=["T4", "L4", "A10", "L40S"]` with batched BGE/Desklib hit **`diff = 0.0000` Desklib parity** vs L40S, eliminated Stage-3 L40S wakeups, and scored 18 essays in `45.4s` (`~$0.007`). Remaining waste (`53–79%`) traced to `mRNA p1` cold-start primer bleed (`64` batches) and prose-style `--context` 8-gram echoes.
    - **Honest ceiling & Originality.ai control finding:** Originality.ai flagged `T9` Tokyo at `88%` AI while scoring the 2006 human Marc Levinson primer (`tokyo.txt`) at `98%` Human—confirming that high-recall supervised classifiers trained on open-weight models and paraphrasers can still detect the combination of post-2023 base-LM smoothness (`OLMo-2-0325-32B` at `T=1.10`) and heavy frontier-LLM selection (`Best-of-700`, `3/25` random picks). For practical academic/editorial work, anchoring on Pangram + GPTZero + a brief human proofread avoids a counterproductive detector whack-a-mole.

---

## 5. Raw Data & Artifact Inventory

| Path | Contents |
|---|---|
| `corpus/` | Original benchmark essays |
| `hip_bench/` | v0 4-bit HIP runs (Qwen3 0.6B–8B, Llama-3-8B, base 4-shot) |
| `hip_bench_bf16/` | v1 full `bf16` HIP (38 runs × 10 essays), `scores.json`, `quality_quant.json`, `qual_eval/`, `quality_eval_summary.json` |
| `hip_bench_v2/fact_sheets.json` | 5 audited essays (31 paragraphs) + zero-leak fact sheets |
| `hip_bench_v2/colab_files/` | `run_hip_v2.py`, `score_hip_v2.py`, helper scripts |
| `hip_bench_v2/outputs/` | Extracted v2 Colab results: 9 run JSONs, `scores_v2.json`, `errors.json`, 45 `.txt` essays |
| `hip_bench_v2/representative/` | Representative median `.txt` essays + `7_A0_R6` vs `8_A0_R6` surgical-repair A/B pair |
| `hip_bench_v3/modal_hip_v3.py` | Modal `L40S`/`L4` async runner for `T1`, `T2`, `T3`, `SCORE` |
| `hip_bench_v3/modal_halo_v2.py` | Modal `L40S` ×3 runner for `T3v2` (macro re-outlining + structured verbatim span-splicing + co-resident Desklib) |
| `hip_bench_v3/outputs/` | `T1_*.json`, `T2_*.json`, `T3_*.json`, `T3v2_*.json`, `scores_v3.json`, `scores_v3v2.json`, `.txt` essays in `texts/` |
| `hip_bench_v3/hip_v3_luna_pilot.ipynb` | Standalone Colab fallback notebook *(scrub hardcoded API key before any public sharing!)* |
| `research_archive/commercial_evals.{json,csv}` | All 29 commercial detector evaluations joined with automated metrics |
| `research_archive/RESEARCH_LOG.md` | This document |
| `2605.19516_*.pdf`, `2609.31876_*.pdf` | Reference papers (HIP and HALO) |

*(Recommended next iteration: **Agentic HALO Skill + CLI (`T3v3`)** — replace external API orchestrator with the frontier host agent + parallel section subagents driving a shared Modal vLLM `OLMo-2-32B` FP8 + co-resident `Desklib` endpoint, enforcing code-verified receipts: fixed punctuation seam cleaner, `copy_rate >= 0.82–0.85` with `-desklib` ranked ABOVE extra copy_rate, `>= 85%` per-paragraph entity recall, unverified-entity span warnings, readable opening hooks, and a read-only whole-document editorial audit with targeted re-splicing.)*
