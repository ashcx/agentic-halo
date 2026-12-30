---
name: halo-writer
description: >-
  Self-bootstrapping skill to write or rewrite essays, creative pieces, speeches,
  and multi-section 2,500-10,000 word reports using Autoregressive Agentic HALO.
  Automatically provisions the repo, Python venv, Modal login, and pre-quantized
  OLMo-2-32B FP8 Modal GPU server on first use, then runs dynamic pre-2023 human
  style primer discovery, macro re-outlining, parallel autoregressive continuation,
  native-English read-aloud microfixing, and receipt-locked compilation.
---

# Agentic HALO Writer (`halo-writer`) — Self-Bootstrapping Skill

Produce high-craft, clean, native-English essays, reports, fiction, or spoken scripts (500 to 10,000+ words) written overwhelmingly from **contiguous, untouched `OLMo-2-32B` continuations** (`copy_rate >= 0.88–0.96`) conditioned on **dynamically discovered, verified pre-2023 English-original primary-source style primers**—with **automatic first-time Modal provisioning**.

---

## Stage -1: Automatic Environment & Modal Provisioning (Run First Every Session!)

Before drafting anything, verify that the local CLI and Modal GPU backend are ready. All steps below are **idempotent**—skip anything already set up.

1. **Locate or clone the `agentic-halo` repo (`HALO_DIR`):**
   - Check if `./halo` and `./halo_engine/modal_server.py` exist in the current directory (`HALO_DIR="."`) or in `./agentic-halo` (`HALO_DIR="./agentic-halo"`).
   - If neither exists, clone the repo automatically:
     ```bash
     git clone https://github.com/ashcx/agentic-halo.git agentic-halo
     ```
     and use `HALO_DIR="./agentic-halo"` for all commands below.

2. **Install the lightweight Python virtual environment (`modal` only):**
   - If `"$HALO_DIR/.venv/bin/modal"` does not exist, run:
     ```bash
     python3 -m venv "$HALO_DIR/.venv" && "$HALO_DIR/.venv/bin/pip" install -q -r "$HALO_DIR/requirements.txt"
     ```

3. **Check Modal authentication (1-click browser login if needed):**
   - Run a non-interactive auth check:
     ```bash
     "$HALO_DIR/.venv/bin/modal" profile current
     ```
   - If it succeeds (exit `0`), continue immediately.
   - If it fails (not logged in yet), tell the user:
     > Modal gives every personal account **$30/month in free GPU credits** (~85–150 essays/month free, scales to $0 when idle). Please complete the 1-click browser sign-in after I run `modal setup`, then reply **"done"** so I can finish deploying your GPU server.
     Run `"$HALO_DIR/.venv/bin/modal" setup` (or print the exact command if interactive browser launch isn't available) and wait for confirmation before proceeding to Step 4.

4. **Deploy the Modal GPU server automatically (skips quantization!):**
   - Check if `halo-olmo32b-server` is already deployed:
     ```bash
     "$HALO_DIR/.venv/bin/modal" app list | grep -q "halo-olmo32b-server"
     ```
   - If not deployed yet, deploy it right now (~5 seconds):
     ```bash
     "$HALO_DIR/.venv/bin/modal" deploy "$HALO_DIR/halo_engine/modal_server.py"
     ```
     - **No H100 quantization step is required!** `modal_server.py` automatically downloads the public pre-quantized 8-bit weights (`lumineiary/OLMo-2-0325-32B-FP8-Dynamic`, ~31 GB) directly from Hugging Face onto the user's Modal Volume on first boot and caches them permanently.
     - *(Optional)* If the user already has a Modal Secret named `huggingface-secret` (`HF_TOKEN=...`), `modal_server.py` auto-attaches it for faster authenticated downloads; otherwise it runs cleanly with anonymous public downloads.

5. **Verify server health once:**
   - Run:
     ```bash
     "$HALO_DIR/halo" health
     ```
   - Confirm `"ok": true` and `"backend": "vllm_fp8_async"`.
   - *(Note to user on brand-new workspaces: the very first health/generation call downloads the 31 GB FP8 model onto their Modal Volume in ~60–90 seconds once, then caches it permanently. Subsequent cold starts take ~45–60s, warm batches take ~6–7s, and GPUs scale back to `$0` after 45s idle.)*

Once healthy, immediately proceed to **Stage 0**.

---

## Stage 0: Dynamic Primary-Source Style Primer Discovery (Master Agent)

**NEVER hardcode or reuse a static sample library.** For every project, analyze the target document's genre, register, tone, audience, and intent, then **search the internet fresh** for **1 or 2 confirmed pre-2023, originally-English primary-source samples** (1–2 paragraphs each, capped at **`<= 260 words` total** to avoid wasting prefill tokens) — always on **unrelated topics** so zero facts bleed across:

- **Reputable journalism / tech / business / history:** originally-English newspapers or magazines (e.g., *The Atlantic*, *The New Yorker*, *Smithsonian*, *The Economist*, *IEEE Spectrum* pre-2023).
- **Academic / university / research papers:** pre-2023 peer-reviewed English-original journal articles or monographs in the exact discipline (e.g., *Nature*, *Science*, *NIH/PMC* reviews, *IEEE*, university press books; strip inline citation numbers like `[1]`/`(2)`). Avoid magazine/trade-book primers for formal academic work so OLMo doesn't pick up contractions or casual slang.
- **Policy / economics / analytical reports:** reputable English-original periodicals, books, or research institutions (e.g., *The Economist*, *Brookings*, *Federal Reserve*, or user-provided past reports).
- **Fiction / creative writing:** published pre-2023 originally-English novels or short stories matching POV, tense, and atmosphere.
- **Speeches / spoken-word scripts:** verified pre-2023 originally-English speech transcripts matching tone, register, and intent.

**STRICT DISQUALIFIERS (ALWAYS BANNED):**
- Casual blogs, Substack personal blogs, Reddit, X/Twitter, forums, Hacker News, or unedited web comments.
- **Any translated source** (must be originally written in English to prevent translated/ESL cadence).
- Chatty op-eds stuffed with filler (`"But let's start by..."`) or heavy decorative parentheses `( ... )` when writing formal prose.

Save the chosen excerpt(s) to `<run_dir_root>/primers/<topic>.txt` and record source URL, publisher, publication date `< 2023`, and English-original confirmation in `sources.json`.

---

## Stage 1: Architect (Master Agent)

Create `plan.json` with a fresh, grounded narrative arc and a complete `fact_ledger`:
1. **Break AI Essay Scaffolding:** Reorder/regroup beats away from any source draft's structure.
2. **Readable Opening Hook:** Start with a concrete scene, person, or clear framing—**never** open cold on unexplained niche jargon.
3. **Breathable Pacing:** Spread beats naturally across **6–8+ paragraphs** (2–4 sentences / 1–3 facts per paragraph) rather than cramming 6 dates into 90 words.
4. Initialize with `--mode autoregressive` and `--style-primer`:
   ```bash
   ./halo init <run_dir> --plan <plan.json> --source <source.txt> --style-primer <primer.txt> --mode autoregressive
   ```

---

## Stage 2: Parallel Section Autoregressive Continuation (Subagents)

Fan out **1 subagent per essay or report section** in parallel (`invoke_subagent`) when writing multi-section documents or multiple essays — all concurrent requests continuous-batch on the single warm `L40S` GPU (`2.6×` faster!). Each writer builds its section sequentially using `./halo continue` and `./halo append`:

1. **Generate `K = 5` Continuations With Binary `[PASS]` / `[FAIL:AI-TONE]` Gate:**
   ```bash
   ./halo continue <run_dir> --steer "Sony countered" --n 5 --temp 1.10 --max-tokens 140
   # Add --new-para when starting a fresh paragraph
   # Reuse one concise fragment-bullet --context "Short phrase; key number." across chunks of a paragraph
   # (or omit --context when OLMo already knows the beat) so vLLM KV prefix caching hits!
   ```
   - **Default temperature: `T = 1.10`** (`1.09–1.11` sweet spot: clean, idiomatic FP8 prose while preserving natural token entropy).
   - Escalate to `--temp 1.14` **only** if **0** candidates show `[PASS]`.
   - **Concrete, short steers (`0–2` words preferred!) & fragment-bullet `--context`:** `--steer` is code-capped at `0–4` plain words with zero em-dashes, and **`0–2` word steers (or unsteered `--steer ""` on continuation chunks)** push `copy_rate` to **`0.92–0.96`**. Pass short **phrase/fragment bullets** in `--context` (NOT full polished prose sentences) so OLMo never triggers `8GRAM LEAK` echoes, and anchor `p1` with a clear topic-specific opener to prevent cold-start primer bleed. **NEVER start consecutive paragraphs with the same syntactic template** (e.g., avoid `In 1984,` → `In 1995,` → `In 2000,`).
   - **Breathable pacing:** Target **7 paragraphs (`~95–135` words each)**, crisp sentences (`<= 32w`), zero bloated `170–197w` walls.
   - **Longer contiguous chunks (`2–3` chunks/para ideal, max `4`; `35–55w` / 2–3 sentences each, `Copy >= 0.90`):** NEVER stitch 5–8 tiny 15w stubs. Keep **hard `0` em-dashes**.

2. **Two-Gate Strict Native-English Floor BEFORE `--options` Random Pick:**
   Each candidate prints `[C0 | PASS]` or `[C0 | FAIL:AI-TONE]` (exact Desklib numbers are intentionally hidden to prevent Best-of-N RLHF selection leakage!) plus `[!]` tags (`NEW ENTITIES`, `EM-DASH`, `PARENS`, `LONG SENT >32w`, `ORPHAN`, `8GRAM LEAK`).
   - **Gate 1 (Hard anti-AI & fact checks):** Reject candidates with `FAIL:AI-TONE`, **any em-dash (`—` or ` -- `)**, factual errors, wrong dates/chemistry, chronology jumps, orphan web text, 8-gram leaks, or bloated `>32w` run-ons.
   - **Gate 2 (Strict native-English read-aloud floor):** **Hard-FAIL** any candidate with typos (`"with a an"`), weird/purple diction (`"workday millions hurtle in"`, `"urbanistically positive"`), ESL idioms, abstract policy-report boilerplate, or choppy `<20w` mid-paragraph stubs.
   - **Only clean survivors clearing BOTH gates enter `--options`** so Python picks randomly (`SystemRandom`) without ever selecting sloppy prose:
     ```bash
     ./halo append <run_dir> --options '[{"choice":"C0","quote":"..."},{"choice":"C3","quote":"..."}]'
     ```
   - If only 1 clean survivor exists, append that 1 cleanly; if 0 survive, re-roll. **NEVER re-roll chasing "prettier" prose when `>= 1` clean candidate passes!**

---

## Stage 3: Native-English Read-Aloud Audit & Guarded Microfix (Master Agent)

After all sections finish (`./halo status <run_dir>`):
1. **Read the entire draft aloud mentally** against `fact_ledger`, checking:
   - Real-world factual accuracy & semantic completeness.
   - Natural native-English idiom (fix glaring typos, broken grammar, casing/hyphen slips).
   - **First-mention acronym definitions** (define `LNPs`, `VTR`, etc. on their *first* appearance, not 3 paragraphs later).
   - Varied paragraph openings and clean punctuation.
2. **Use microfix SPARINGLY (`<= 1%` of essay words, max 1–3 paragraphs touched!)** — fix ONLY real factual errors, broken grammar, or glaring mechanical typos. (`./halo microfix` scores on the cheap `T4` `ScorerWorker` so it never wakes the `L40S` GPU!) Skip cosmetic polishing on already-clean paragraphs so `post_copy >= 0.89` everywhere!
   ```bash
   ./halo microfix <run_dir> --para p3 --text-file /tmp/edit_p3.txt
   ```
   *Guardrails:* punctuation/caps/word-form tweaks are **free**, max **6 consecutive new content words**, **`<= 8%` edit cap**, must keep **`copy_rate >= 0.85`** and **`Desklib <= 0.25`** (always allowed when `new_desk <= 0.22`; `+0.08` delta check applies only inside `0.22–0.25`).
3. If a whole paragraph feels clunky, off-topic, or below `0.85` copy rate, undo/re-continue only that paragraph via Stage 2 (`./halo undo <run_dir> --para`).

---

## Stage 4: Receipt-Locked Compilation (`./halo build`)

```bash
./halo build <run_dir> --out <final_output.txt>
# Add --with-headings for multi-section reports
```
Verifies SHA-256 receipts, `copy_rate >= 0.85`, `Desklib <= 0.25`, `0` 8-gram leaks (against source, primer, and contexts), and `0` forbidden attributions before writing output.
