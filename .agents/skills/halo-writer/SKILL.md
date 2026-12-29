---
name: halo-writer
description: >-
  Write or rewrite essays, creative pieces, speeches, and multi-section
  2,500-10,000 word reports using Autoregressive Agentic HALO: dynamic
  pre-2023 English-original primary-source style primer discovery,
  Master-Agent macro re-outlining, parallel section subagents curating
  contiguous OLMo-2-32B continuations on Modal vLLM FP8 with inline Desklib
  pre-scoring, native-English Stage-3 microfixing, and receipt-locked compilation.
---

# Agentic HALO Writer (`halo-writer`) — Polished Autoregressive Continuation

Produce high-craft, clean, native-English essays, reports, fiction, or spoken scripts (500 to 10,000+ words) written overwhelmingly from **contiguous, untouched `OLMo-2-32B` continuations** (`copy_rate >= 0.88–0.98`) conditioned on **dynamically discovered, verified pre-2023 English-original primary-source style primers**.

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

Fan out **1 subagent per essay or report section** in parallel (`invoke_subagent`). Each subagent builds its section sequentially using `./halo continue` and `./halo append`:

1. **Generate `K = 5` Continuations With Binary `[PASS]` / `[FAIL:AI-TONE]` Gate:**
   ```bash
   ./halo continue <run_dir> --steer "Sony countered with" --n 5 --temp 1.10 --max-tokens 140
   # Add --new-para when starting a fresh paragraph
   # Reuse one concise paragraph-level --context "Short plain note." across chunks of a paragraph
   # (or omit --context when OLMo already knows the beat) so vLLM KV prefix caching hits!
   ```
   - **Default temperature: `T = 1.10`** (`1.09–1.11` sweet spot: cleaner, more idiomatic FP8 prose than `1.15` while preserving natural token entropy).
   - Escalate to `--temp 1.14` **only** if **0** candidates show `[PASS]`.
   - **Concrete, short steers (`0–2` words preferred!) & fragment-bullet `--context`:** `--steer` is code-capped at `0–4` plain words with zero em-dashes, and **`0–2` word steers (or unsteered `--steer ""` on continuation chunks)** push `copy_rate` to **`0.92–0.96`**! Pass short **phrase/fragment bullets** in `--context` (NOT full polished prose sentences) so OLMo never triggers `8GRAM LEAK` echoes, and anchor `p1` with a clear topic-specific opener to prevent cold-start primer bleed. **NEVER start consecutive paragraphs with the same syntactic template** (e.g., avoid `In 1984,` → `In 1995,` → `In 2000,`).
   - **Breathable pacing:** Target **7 paragraphs (`~95–135` words each)**, crisp sentences (`<= 32w`), zero bloated `170–197w` walls!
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
   - **Longer contiguous chunks (`2–4` chunks/para max, `30–50w` / 2–3 sentences each, `Copy >= 0.90`):** NEVER stitch 5–8 tiny 15w stubs. Keep **hard `0` em-dashes**.

---

## Stage 3: Native-English Read-Aloud Audit & Guarded Microfix (Master Agent)

After all sections finish (`./halo status <run_dir>`):
1. **Read the entire draft aloud mentally** against `fact_ledger`, checking:
   - Real-world factual accuracy & semantic completeness.
   - Natural native-English idiom (fix ESL phrasing, missing verbs, `rent` vs `rents`, `a` vs `the`, redundant connectors like `"on their own and alongside"`).
   - **First-mention acronym definitions** (define `LNPs`, `VTR`, etc. on their *first* appearance, not 3 paragraphs later).
   - Varied paragraph openings and clean punctuation (trim decorative parentheses; fix awkward `;` vs `:` / `,`).
2. **Use microfix SPARINGLY (`<= 1%` of essay words, max 1–3 paragraphs touched!)** — fix ONLY real factual errors, broken grammar, or glaring ESL slips. Skip cosmetic polishing on already-clean paragraphs so `post_copy >= 0.89` everywhere!
   ```bash
   ./halo microfix <run_dir> --para p3 --text-file /tmp/edit_p3.txt
   ```
   *Guardrails:* punctuation/caps/word-form tweaks are **free**, max **6 consecutive new content words**, **`<= 8%` edit cap**, must keep **`copy_rate >= 0.85`** and **`Desklib <= 0.25`** (always allowed when `new_desk <= 0.22`; `+0.08` delta check applies only inside `0.22–0.25`).
3. If a whole paragraph feels clunky or off-topic, undo/re-continue only that paragraph via Stage 2.

---

## Stage 4: Receipt-Locked Compilation (`./halo build`)

```bash
./halo build <run_dir> --out <final_output.txt>
# Add --with-headings for multi-section reports
```
Verifies SHA-256 receipts, `copy_rate >= 0.85`, `Desklib <= 0.25`, `0` 8-gram leaks (against source, primer, and contexts), and `0` forbidden attributions before writing output.
