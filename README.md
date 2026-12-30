# Agentic HALO

**A research tool for rewriting and drafting essays that read naturally and avoid standard AI-writing fingerprints—without sacrificing factual accuracy.**

---

## Why This Exists (In Plain English)

Modern chatbots like ChatGPT and Claude are heavily trained to sound polite, structured, and polished. That polish leaves a distinct statistical "AI accent"—predictable phrasing, tidy sentence rhythms, and favorite punctuation habits—that AI detectors easily spot. Even asking a chatbot to *"rewrite this to sound human"* usually fails, because the chatbot is still writing with the exact same accent.

**Agentic HALO** splits the job in two:
1. **A smart AI agent acts as the editor** — it plans the outline, keeps track of every fact, and checks that nothing is invented or garbled. It **almost never writes the prose itself**.
2. **An unpolished "base" AI model (`OLMo-2-32B`) writes the actual sentences** — because a raw base model hasn't been trained to talk like a chatbot, its writing naturally looks much closer to real human text. We also show it a short, real **pre-2023 human writing sample** (on an unrelated topic) so it mirrors natural rhythm and tone.

The result is a piece of writing where **~90% of the words come directly from the base model**, verified word-for-word before the final document is assembled.

*Built across 10 rounds of testing (`v0` → `v9`, **44 real detector checks** logged in [`research_archive/`](research_archive/)), inspired by two research papers: **HIP** (`arXiv:2605.19516`) and **HALO** (`arXiv:2609.31876`).*

---

## Results Across 3 Test Essays

We tested every version of the system on the same three AI-written essays (**History of Camcorders**, **How mRNA Vaccines Work**, and **Why Tokyo Keeps Rent Affordable**) and ran the outputs through three major AI detectors.

*Lower AI% is better (`0%` = judged 100% human).*

| Version | What Changed | Pangram AI% (Cam / mRNA / Tokyo) | GPTZero AI% (Cam / mRNA / Tokyo) | ZeroGPT AI% (Cam / mRNA / Tokyo) | How It Reads |
|---|---|---:|---:|---:|---|
| `T5` | First working version with pre-2023 human style samples | `0 / 0 / 0` (**0% avg**) | `0 / 6 / 4` (3.3% avg) | `0 / 0 / 37` (12.4% avg) | Good mRNA, choppy Camcorders, awkward Tokyo |
| `T6` | Faster 8-bit cloud setup + smoother writing settings | `17 / 0 / 0` (5.7% avg) | `0 / 0 / 0` (**0% avg**) | `67 / 4 / 50` (40.0% avg) | Clean, enjoyable prose |
| `T7a` | Longer chunks, relaxed punctuation rules (allowed em-dashes) | `44 / 27 / 0` (23.7% avg) | `8 / 10 / 2` (6.7% avg) | `15 / 37 / 69` (40.3% avg) | Clean prose, but long heavy paragraphs |
| `T8` | Banned em-dashes + random pick among passing drafts | `0 / 0 / 19` (6.3% avg) | `10 / 19 / 0` (9.7% avg) | `0 / 14 / 82` (32.0% avg) | Mix of clean lines and weird phrasing |
| **`T9` (Best)** | **Balanced creativity + strict readability filter + longer smooth chunks** | **`0 / 0 / 0` (0% avg)** | **`0 / 8 / 0` (2.7% avg)** | **`26 / 55 / 0` (27.0% avg)** | **Clean magazine-style prose; Tokyo hit `0 / 0 / 0`** |

You can read all the source essays and final `T9` outputs yourself in [`benchmarks/outputs/T9_FP8_SweetSpot/`](benchmarks/outputs/T9_FP8_SweetSpot/).

---

## Honest Limitations & What We Learned

This project is an honest experiment, not magic. Here is what actually worked and where the limits are:

1. **It won't fool every detector on earth (`Originality.ai`):** Our best Tokyo essay scored **0% AI** on Pangram, GPTZero, and ZeroGPT—yet **Originality.ai** still flagged it at **88% AI** (while scoring our real 2006 human writing sample at **98% Human**). Aggressive classifiers trained specifically on open-weight AI models and paraphrasers can still detect subtle patterns in base models and heavy AI filtering.
2. **Writing quality is ~85–90% of the way to finished:** Compared to the original AI drafts, `T9` is much easier and more pleasant to read (shorter sentences, concrete examples, less robotic phrasing). However, it reads like a strong **first draft**—you'll still want a 5-minute human read-through to smooth out a few rough transitions or casual words before submitting anything formal.
3. **Don't let a chatbot "polish" the draft afterward:** In a controlled test, editing just **16%** of a clean essay with a normal AI immediately drove Pangram from `0% → 18%`, GPTZero from `10% → 22%`, and ZeroGPT from `0% → 47%`. Any automated final fix is capped at `<= 1%` of words (strictly tiny typos/capitalization).
4. **8-bit beats 4-bit for writing quality:** Compressing the 32B base model to 4-bit made it cheaper to run, but noticeably degraded sentence flow and vocabulary. Running it at **8-bit (FP8)** preserved natural prose while still cutting cloud GPU costs by more than 5× compared to our early setup.

Full experiment notes and all 44 detector evaluations are in [`research_archive/RESEARCH_LOG.md`](research_archive/RESEARCH_LOG.md) and [`research_archive/commercial_evals.csv`](research_archive/commercial_evals.csv).

---

## How It Works

```mermaid
flowchart LR
    S0["1. Pick a Style Sample\nFind a real pre-2023 human passage\nin the same genre (unrelated topic)"] --> S1["2. Plan the Facts\nBreak the old outline into a fresh\nstructure + fact checklist"]
    S1 --> S2["3. Draft With the Base Model\nNudge OLMo-2-32B with 0-4 words,\ngenerate 5 options, keep clean ones"]
    S2 <--> GPU["Cloud GPU (Modal)\nRuns OLMo-2-32B + fast AI-tone check"]
    S2 --> S3["4. Final Check & Lock\nTiny typo fixes (<=1%) + verify\n>=85% came verbatim from base model"]
```

- **Why a pre-2023 style sample?** Showing the base model 1–2 paragraphs of real pre-AI human writing (from a newspaper, book, or academic journal on a completely different topic) sets its rhythm and vocabulary without copying any facts.
- **Why random selection among passing drafts?** If an AI editor always picks the single "prettiest" option out of dozens of tries, its own chatbot taste leaks back into the essay. Filtering out bad drafts first—then picking randomly among the clean ones—breaks that bias.
- **Speed & cost (for developers):** The Modal server (`halo_engine/modal_server.py`) uses continuous batching (`vLLM AsyncLLMEngine`) so multiple essays or report sections share **one** `L40S` GPU (`2.6×` faster when drafting 3 essays at once, `~6–7s` per batch) and offloads small scoring checks to a cheap `T4` GPU.

---

## Quickstart (Easiest: Copy-Paste One Skill Into Your Coding Agent)

**No paid LLM API key required.** If you already use a coding agent (**Claude Code, Antigravity, Cursor, Codex, or Gemini CLI**) on a normal subscription, **one self-bootstrapping skill** handles everything—cloning the repo, installing Python dependencies, walking you through Modal's 1-click sign-in (**`$30/mo` free GPU credits** = ~85–150 essays/month free), deploying the pre-quantized 8-bit `OLMo-2-32B` model, and rewriting your essay:

### Option A: Copy-Paste Straight Into Any Coding Agent
Copy the contents of [`.agents/skills/halo-writer/SKILL.md`](.agents/skills/halo-writer/SKILL.md) (or point your agent directly to the raw skill URL):
```text
https://raw.githubusercontent.com/ashcx/agentic-halo/main/.agents/skills/halo-writer/SKILL.md
```
Then tell your agent:
> *"Follow the halo-writer skill (starting from Stage -1 setup) to rewrite `my_essay.txt`."*

Your agent will automatically set up `.venv`, prompt you once for Modal's 1-click browser login, deploy the cloud GPU server (~5 seconds, pulling [`lumineiary/OLMo-2-0325-32B-FP8-Dynamic`](https://huggingface.co/lumineiary/OLMo-2-0325-32B-FP8-Dynamic) directly from Hugging Face—**no quantization step needed**), and draft the essay.

### Option B: 1-Click Cloud Terminal (GitHub Codespaces)
Don't want Python locally? Open a free browser terminal pre-installed with `modal`:

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/ashcx/agentic-halo)

Then run one command:
```bash
./setup.sh
```

### Pre-Quantized Models on Hugging Face
Both compressed versions of `OLMo-2-0325-32B` are hosted publicly on Hugging Face so new users skip model compression completely:
- **8-bit FP8 (Default — cleanest prose):** [`lumineiary/OLMo-2-0325-32B-FP8-Dynamic`](https://huggingface.co/lumineiary/OLMo-2-0325-32B-FP8-Dynamic) (~31 GB)
- **4-bit AWQ (Faster/smaller):** [`lumineiary/OLMo-2-0325-32B-AWQ-W4A16`](https://huggingface.co/lumineiary/OLMo-2-0325-32B-AWQ-W4A16) (~17 GB)

*(Optional)* For faster authenticated Hugging Face downloads in Modal, save a free HF token once (`modal_server.py` auto-detects it when present and skips it cleanly when absent):
```bash
modal secret create huggingface-secret HF_TOKEN=hf_your_token_here
```

### Manual CLI Commands (For Developers)
```bash
# 1. One-command setup & Modal deploy
./setup.sh

# 2. Start a new project with your outline, source draft, and pre-2023 style sample
./halo init runs/camcorders \
  --plan benchmarks/plans/01_tech_history_camcorders.plan.json \
  --source benchmarks/sources/01_tech_history_camcorders.txt \
  --style-primer benchmarks/primers/camcorders.txt \
  --mode autoregressive --server fp8

# 3. Ask the base model for 5 natural continuations from a short 0-4 word nudge
./halo continue runs/camcorders --steer "Sony's 1983 Betamovie" --new-para --n 5 --temp 1.10 --max-tokens 140

# 4. Pass all clean, accurate options so the tool picks randomly among them
./halo append runs/camcorders --options '[{"choice":"C0","quote":"..."},{"choice":"C3","quote":"..."}]'

# 5. Check word count, base-model %, and remaining facts
./halo status runs/camcorders

# 6. (Optional) Apply a tiny mechanical typo fix (capped at <=1% of words)
./halo microfix runs/camcorders --para p5 --text-file /tmp/edit_p5.txt

# 7. Compile the verified final text file
./halo build runs/camcorders --out outputs/camcorders.txt
```

---

## What's in This Repo

```text
.
├── halo                            # Command-line tool for running the workflow
├── halo_engine/
│   ├── cli.py                      # Main CLI commands (init, continue, append, build, score)
│   ├── modal_server.py             # Cloud GPU server (OLMo-2-32B + lightweight scoring worker)
│   ├── text_ops.py                 # Safety checks (copy %, leak checks, typo-fix limits)
│   ├── quantize_olmo_fp8.py        # One-time 8-bit model compression script
│   └── quantize_olmo_awq.py        # 4-bit model compression script (used in our comparison test)
├── .agents/skills/halo-writer/
│   └── SKILL.md                    # Step-by-step instructions for AI agents running this tool
├── benchmarks/
│   ├── sources/                    # The 3 original AI-written test essays
│   ├── plans/                      # Outlines and fact checklists for each essay
│   ├── primers/                    # Verified pre-2023 human writing samples + source links
│   └── outputs/                    # Final essays from T5 through T9 + automated scores
└── research_archive/
    ├── RESEARCH_LOG.md             # Full story of all 10 experiment rounds (v0–v9)
    ├── commercial_evals.csv        # Spreadsheet of all 44 commercial detector results
    └── commercial_evals.json       # Same dataset in JSON format
```

---

## License

MIT — see [`LICENSE`](LICENSE). Shared for research into AI-detection behavior, base-model prose quality, and human-in-the-loop writing workflows.
