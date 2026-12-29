#!/usr/bin/env python3
"""Deterministic local CLI for Agentic HALO (Autoregressive Continuation + Legacy Splicing).

Autoregressive Continuation Commands (Primary T5 Workflow):
  halo init <run_dir> --plan <plan.json> [--source <source.txt>] [--style-primer <primer.txt>] [--mode autoregressive]
  halo continue <run_dir> [--steer "In 1984, JVC"] [--new-para] [--n 8] [--temp 1.08] [--max-tokens 130] [--context <str_or_@file>]
  halo append <run_dir> --choice C3 (--quote <str> | --quote-file <path>) [--batch <id>]
  halo undo <run_dir> [--para]
  halo microfix <run_dir> --para <p1> (--text <str> | --text-file <path>)
  halo status <run_dir>
  halo build <run_dir> --out <output.txt>

Utility & Legacy Commands:
  halo health
  halo sample <run_dir> --para <id> --prefixes <p1> [...]
  halo submit <run_dir> --para <id> (--segments <json> | --segments-file <path>)
  halo score --entries <entries.json> --out <scores.json>
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import modal

from halo_engine.modal_server import APP_NAME
from halo_engine.text_ops import (
    DEFAULT_MAX_DESKLIB_MICROFIX,
    DEFAULT_MAX_DESKLIB_MICROFIX_DELTA,
    DEFAULT_MAX_DESKLIB_SUBMIT,
    DEFAULT_MAX_WRAT,
    DEFAULT_MICROFIX_MAX_CONSEC_CONTENT,
    DEFAULT_MICROFIX_MAX_PCT,
    DEFAULT_MIN_COPY_RATE,
    DEFAULT_MIN_ENTITY_RECALL,
    DEFAULT_MIN_SPAN_WORDS,
    DEFAULT_MIN_WRAT,
    _find_verbatim_snap,
    analyze_microfix_diff,
    annotate_sample_warnings,
    calc_lexical_metrics,
    check_ai_8gram_leaks,
    check_bad_attributions,
    check_must_preserve_recall,
    clean_seam_punctuation,
    compute_span_copy_rate,
    extract_entities_and_nums,
    readability_metrics,
    resolve_and_verify_segments,
    restore_canonical_diacritics,
    sha256_text,
    tok_list,
)

AUTO_MAX_STEER_WORDS = 4
AUTO_MIN_COPY_RATE = 0.85


def _get_olmo_server(server: str = "fp8"):
    cls_name = "OLMo32BAWQServer" if server == "awq4" else "OLMo32BServer"
    cls = modal.Cls.from_name(APP_NAME, cls_name)
    return cls()


def _get_scorer_worker():
    cls = modal.Cls.from_name(APP_NAME, "ScorerWorker")
    return cls()


def _load_plan(run_dir: Path) -> dict[str, Any]:
    p = run_dir / "plan.json"
    if not p.exists():
        sys.exit(f"ERROR: {p} not found. Run `halo init` first.")
    return json.loads(p.read_text(encoding="utf-8"))


def _load_source(run_dir: Path) -> str:
    p = run_dir / "source.txt"
    return p.read_text(encoding="utf-8") if p.exists() else ""


def _state_path(run_dir: Path) -> Path:
    return run_dir / "draft_state.json"


def _is_autoregressive(run_dir: Path) -> bool:
    return _state_path(run_dir).exists()


def _load_state(run_dir: Path) -> dict[str, Any]:
    sp = _state_path(run_dir)
    if not sp.exists():
        sys.exit(f"ERROR: {sp} not found. Initialize with `--mode autoregressive`.")
    return json.loads(sp.read_text(encoding="utf-8"))


def _save_state(run_dir: Path, state: dict[str, Any]) -> None:
    _state_path(run_dir).write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")


def _find_para_spec(plan: dict[str, Any], para_id: str) -> dict[str, Any]:
    for p in plan.get("paragraphs", []):
        if str(p["id"]) == str(para_id):
            return p
    sys.exit(f"ERROR: paragraph id '{para_id}' not found in plan.json. Valid: {[p['id'] for p in plan.get('paragraphs', [])]}")


def _pool_path(run_dir: Path, para_id: str) -> Path:
    return run_dir / "pools" / f"{para_id}.json"


def _receipt_path(run_dir: Path, para_id: str) -> Path:
    return run_dir / "receipts" / f"{para_id}.json"


def _load_pool(run_dir: Path, para_id: str) -> dict[str, Any]:
    pp = _pool_path(run_dir, para_id)
    if pp.exists():
        return json.loads(pp.read_text(encoding="utf-8"))
    return {"para_id": para_id, "samples": [], "contexts": [], "calls": 0}


def _save_pool(run_dir: Path, para_id: str, pool: dict[str, Any]) -> None:
    pp = _pool_path(run_dir, para_id)
    pp.parent.mkdir(parents=True, exist_ok=True)
    pp.write_text(json.dumps(pool, indent=2, ensure_ascii=False), encoding="utf-8")


def _allowed_entities_for_plan(plan: dict[str, Any], full_orig: str) -> set[str]:
    blob_parts = [full_orig, plan.get("title", "")]
    for item in plan.get("fact_ledger", []):
        blob_parts.append(str(item))
    for p in plan.get("paragraphs", []):
        blob_parts.extend(str(x) for x in p.get("notes", []))
        blob_parts.extend(str(x) for x in p.get("must_preserve", []))
    return extract_entities_and_nums("\n".join(blob_parts))


def _canonical_terms_for_plan(plan: dict[str, Any]) -> list[str]:
    terms = [str(x) for x in plan.get("fact_ledger", [])]
    for p in plan.get("paragraphs", []):
        terms.extend(str(x) for x in p.get("must_preserve", []))
    return terms


def _reference_texts_for_leak_check(full_orig: str, extras: list[str]) -> list[str]:
    refs = []
    if full_orig.strip():
        refs.append(full_orig)
    for c in extras:
        if c and c.strip():
            refs.append(c)
    return refs


def _join_steer_and_quote(steer: str, quote: str) -> str:
    st_s = steer.strip()
    qt_s = quote.strip()
    if not st_s:
        return qt_s
    if not qt_s:
        return st_s
    if qt_s[0] in ".,;:!?)’'\"":
        return st_s + qt_s
    return st_s + " " + qt_s


def _recompute_auto_para(para: dict[str, Any], canon_terms: list[str]) -> None:
    pieces = []
    olmo_words = 0
    total_words = 0
    for ch in para.get("chunks", []):
        st_s = ch.get("steer", "").strip()
        qt_s = ch.get("quote", "").strip()
        joined = _join_steer_and_quote(st_s, qt_s)
        pieces.append(joined)
        qw = len(tok_list(qt_s))
        sw = len(tok_list(st_s))
        olmo_words += qw
        total_words += qw + sw
    raw_txt = " ".join(pieces)
    txt = restore_canonical_diacritics(clean_seam_punctuation(raw_txt), canon_terms)
    para["text"] = txt
    para["text_sha256"] = sha256_text(txt)
    para["words"] = len(txt.split())
    para["copy_rate"] = round(olmo_words / max(1, total_words), 4)
    para["olmo_words"] = olmo_words
    para["steer_words"] = total_words - olmo_words


# ----------------------------------------------------------------------
# Subcommands
# ----------------------------------------------------------------------
def cmd_health(args: argparse.Namespace) -> None:
    srv = _get_olmo_server(getattr(args, "server", "fp8"))
    info = srv.health.remote()
    print(json.dumps(info, indent=2))


def cmd_init(args: argparse.Namespace) -> None:
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    plan_src = Path(args.plan)
    plan = json.loads(plan_src.read_text(encoding="utf-8"))
    paras = plan.get("paragraphs", [])
    if not paras and not plan.get("fact_ledger"):
        sys.exit("ERROR: plan.json must contain `paragraphs` or `fact_ledger`.")

    seen_ids = set()
    for i, p in enumerate(paras, 1):
        pid = str(p.get("id") or f"p{i}")
        if pid in seen_ids:
            sys.exit(f"ERROR: duplicate paragraph id '{pid}'")
        seen_ids.add(pid)
        p["id"] = pid
        p.setdefault("target_words", 110)
        p.setdefault("notes", [])
        p.setdefault("must_preserve", [])

    (run_dir / "plan.json").write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.source:
        src_txt = Path(args.source).read_text(encoding="utf-8")
        (run_dir / "source.txt").write_text(src_txt, encoding="utf-8")

    primer_txt = ""
    primer_path = ""
    if args.style_primer:
        pp = Path(args.style_primer)
        primer_txt = pp.read_text(encoding="utf-8").strip()
        primer_path = str(pp)
        (run_dir / "style_primer.txt").write_text(primer_txt + "\n", encoding="utf-8")

    if args.mode == "autoregressive":
        state = {
            "mode": "autoregressive",
            "server": getattr(args, "server", "fp8"),
            "title": plan.get("title", ""),
            "style_primer_path": primer_path,
            "style_primer_text": primer_txt,
            "contexts": [],
            "paragraphs": [],
            "batches": [],
        }
        _save_state(run_dir, state)
        print(
            f"INITIALIZED (autoregressive) {run_dir} | title='{plan.get('title', '')}' | "
            f"facts={len(plan.get('fact_ledger', []))} | primer={len(primer_txt.split())}w ({primer_path or 'none'})"
        )
    else:
        (run_dir / "pools").mkdir(exist_ok=True)
        (run_dir / "receipts").mkdir(exist_ok=True)
        print(f"INITIALIZED (splicing) {run_dir} | title='{plan.get('title', '')}' | paragraphs={len(paras)}")
        for p in paras:
            print(f"  - {p['id']:8s} target={p['target_words']:3d}w | must_preserve={len(p['must_preserve'])} | section={p.get('section', '-')}")


def cmd_continue(args: argparse.Namespace) -> None:
    run_dir = Path(args.run_dir)
    plan = _load_plan(run_dir)
    state = _load_state(run_dir)
    full_orig = _load_source(run_dir)

    steer = (args.steer or "").strip()
    if steer:
        sw = len(steer.split())
        if sw > AUTO_MAX_STEER_WORDS:
            sys.exit(
                f"ERROR: --steer has {sw} words (hard cap is <= {AUTO_MAX_STEER_WORDS} words!). "
                "Keep steers to 0-4 plain words like 'In 1984, JVC' so OLMo writes the sentence itself."
            )
        if "—" in steer or "--" in steer:
            sys.exit("ERROR: --steer must not contain em-dashes (prevents GPT-4 style echoing in OLMo).")

    ctx_block = ""
    if args.context:
        if args.context.startswith("@"):
            ctx_block = Path(args.context[1:]).read_text(encoding="utf-8").strip()
        else:
            ctx_block = args.context.strip()
        if "—" in ctx_block:
            ctx_block = ctx_block.replace("—", ", ")
        if ctx_block and ctx_block not in state["contexts"]:
            state["contexts"].append(ctx_block)

    # Assemble rolling tail (~800 words) of pure OLMo draft built so far (true append-only KV cache for p1..p7)
    paras_txt = [p["text"] for p in state["paragraphs"] if p.get("text", "").strip()]
    draft_so_far = "\n\n".join(paras_txt)
    if draft_so_far:
        # Keep rolling last ~800 words while preserving paragraph breaks (stays well under max_model_len=2048)
        words_acc = 0
        kept_paras: list[str] = []
        for pt in reversed(paras_txt):
            wc = len(pt.split())
            if kept_paras and (words_acc + wc) > 800:
                break
            kept_paras.append(pt)
            words_acc += wc
        draft_tail = "\n\n".join(reversed(kept_paras))
    else:
        draft_tail = ""

    # Build clean magazine-anthology prompt:
    # [Pre-2023 Human Style Primer] \n\n --- \n\n [Optional Disposable Notes] \n\n [Title] \n\n [Rolling Draft + Steer]
    sections: list[str] = []
    primer = state.get("style_primer_text", "").strip()
    if primer:
        sections.append(primer)
        sections.append("---")
    if ctx_block:
        sections.append(f"Background notes:\n{ctx_block}\n\n---")

    title = state.get("title") or plan.get("title", "")
    article_head = f"{title}\n\n" if title else ""

    if not draft_tail:
        article_body = steer
    elif args.new_para:
        article_body = f"{draft_tail}\n\n{steer}" if steer else f"{draft_tail}\n\n"
    else:
        article_body = f"{draft_tail} {steer}" if steer else f"{draft_tail} "

    prompt = "\n\n".join(sections) + ("\n\n" if sections else "") + article_head + article_body

    srv = _get_olmo_server(state.get("server", "fp8"))
    cur_para_text = ""
    if not args.new_para and state["paragraphs"]:
        cur_para_text = state["paragraphs"][-1].get("text", "")

    t0 = time.time()
    desk_scores: list[float] = []
    backend = "unknown"
    gpu_sec = 0.0
    try:
        res = srv.sample_and_score.remote(
            prompt,
            cur_para=cur_para_text,
            steer=steer,
            n=args.n,
            max_new_tokens=args.max_tokens,
            temperature=args.temp,
            top_p=args.top_p,
        )
        cands = list(res.get("candidates", []))
        desk_scores = list(res.get("desklib_scores", []))
        gpu_sec = float(res.get("gpu_sec", time.time() - t0))
        backend = str(res.get("backend", "unknown"))
    except Exception:
        raws = srv.sample_batch.remote(
            [prompt],
            n_per_prefix=args.n,
            max_new_tokens=args.max_tokens,
            temperature=args.temp,
            top_p=args.top_p,
        )
        cands = [r.strip() for r in raws if r and len(r.split()) >= 5]
        gpu_sec = round(time.time() - t0, 3)
        backend = "fallback_sample_batch"
    elapsed = time.time() - t0

    batch_id = len(state["batches"]) + 1
    next_para_flag = bool(args.new_para or not state["paragraphs"])
    target_pid = f"p{len(state['paragraphs']) + (1 if next_para_flag else 0)}"

    state["batches"].append(
        {
            "batch_id": batch_id,
            "para_id": target_pid,
            "new_para": next_para_flag,
            "steer": steer,
            "temp": args.temp,
            "gpu_sec": round(gpu_sec, 3),
            "backend": backend,
            "candidates": cands,
            "desklib_scores": desk_scores,
        }
    )
    _save_state(run_dir, state)

    allowed_ents = _allowed_entities_for_plan(plan, full_orig + "\n" + ctx_block)
    refs = _reference_texts_for_leak_check(full_orig, [primer] + state["contexts"])

    print(
        f"=== BATCH #{batch_id} for {target_pid} ({'NEW PARA' if next_para_flag else 'CONT'}) "
        f"| steer={steer!r} | T={args.temp} | {len(cands)} cands in {elapsed:.1f}s (gpu={gpu_sec:.1f}s, {backend}) ===\n"
    )
    for idx, c in enumerate(cands):
        full_preview = _join_steer_and_quote(steer, c)
        warns = annotate_sample_warnings(full_preview, allowed_ents, full_orig, reference_texts=refs)
        dk_tag = (" | PASS" if desk_scores[idx] <= 0.20 else " | FAIL:AI-TONE") if idx < len(desk_scores) else ""
        print(f"[C{idx}{dk_tag}] {c}")
        if warns:
            print(f"  [!] {' | '.join(warns)}")
        print()


def cmd_append(args: argparse.Namespace) -> None:
    run_dir = Path(args.run_dir)
    plan = _load_plan(run_dir)
    state = _load_state(run_dir)
    full_orig = _load_source(run_dir)

    if not state["batches"]:
        sys.exit("ERROR: no batches yet. Call `halo continue` first.")

    if args.batch is not None:
        batch = next((b for b in state["batches"] if b["batch_id"] == args.batch), None)
        if batch is None:
            sys.exit(f"ERROR: batch #{args.batch} not found.")
    else:
        batch = state["batches"][-1]

    if args.options_file:
        raw_opts = json.loads(Path(args.options_file).read_text(encoding="utf-8"))
    elif args.options:
        raw_opts = json.loads(args.options)
    else:
        if not args.choice or (args.quote is None and args.quote_file is None):
            sys.exit("ERROR: provide either --options/--options-file OR --choice with --quote/--quote-file.")
        q_txt = Path(args.quote_file).read_text(encoding="utf-8").strip() if args.quote_file else args.quote.strip()
        raw_opts = [{"choice": args.choice, "quote": q_txt}]

    if not isinstance(raw_opts, list) or not raw_opts:
        sys.exit("ERROR: --options must be a non-empty JSON list of {'choice': 'C#', 'quote': '...'}.")

    steer = batch.get("steer", "").strip()
    primer = state.get("style_primer_text", "")
    refs = _reference_texts_for_leak_check(full_orig, [primer] + state.get("contexts", []))
    allow_emd = bool(getattr(args, "allow_emdash", False))

    valid_opts: list[dict[str, Any]] = []
    reject_reasons: list[str] = []
    for opt in raw_opts:
        raw_cid = str(opt.get("choice", "")).strip().upper().lstrip("C")
        try:
            cid = int(raw_cid)
        except ValueError:
            reject_reasons.append(f"invalid choice {opt.get('choice')!r}")
            continue
        if not (0 <= cid < len(batch["candidates"])):
            reject_reasons.append(f"C{cid} out of bounds (0..{len(batch['candidates'])-1})")
            continue
        cand_src = batch["candidates"][cid]
        quote_in = str(opt.get("quote", "")).strip()
        snapped = _find_verbatim_snap(cand_src, quote_in)
        if snapped is None:
            reject_reasons.append(f"C{cid}: quote not found verbatim")
            continue
        joined_chunk = _join_steer_and_quote(steer, snapped)
        if not allow_emd and ("—" in joined_chunk or re.search(r"\s--\s", joined_chunk)):
            reject_reasons.append(f"C{cid}: forbidden em-dash (pass --allow-emdash to override)")
            continue
        leaks = check_ai_8gram_leaks(joined_chunk, refs)
        if leaks:
            reject_reasons.append(f"C{cid}: 8-gram leak ({leaks[0]})")
            continue
        bad_attrs = check_bad_attributions(joined_chunk, full_orig)
        if bad_attrs:
            reject_reasons.append(f"C{cid}: forbidden attribution ({bad_attrs})")
            continue
        valid_opts.append({"cid": cid, "choice": f"C{cid}", "quote": snapped, "joined_chunk": joined_chunk})

    if not valid_opts:
        sys.exit(f"REJECTED: no valid candidates after hard checks: {'; '.join(reject_reasons)}")

    chosen = random.SystemRandom().choice(valid_opts) if len(valid_opts) >= 2 else valid_opts[0]
    selection_mode = "random" if len(valid_opts) >= 2 else "single_pass"
    cid = chosen["cid"]
    snapped = chosen["quote"]

    # Create or append to current paragraph
    start_new = bool(args.new_para or batch.get("new_para") or not state["paragraphs"])
    prev_para_text = state["paragraphs"][-1].get("text", "") if (not start_new and state["paragraphs"]) else ""
    if start_new:
        pid = f"p{len(state['paragraphs']) + 1}"
        para = {"id": pid, "section": args.section or "", "chunks": [], "text": "", "desklib": 1.0, "microfix_applied": False}
        state["paragraphs"].append(para)
    else:
        para = state["paragraphs"][-1]

    para["chunks"].append(
        {
            "batch_id": batch["batch_id"],
            "choice": chosen["choice"],
            "steer": steer,
            "quote": snapped,
            "olmo_words": len(tok_list(snapped)),
            "steer_words": len(tok_list(steer)),
            "selection_mode": selection_mode,
            "valid_pool_size": len(valid_opts),
            "valid_choices": [o["choice"] for o in valid_opts],
        }
    )
    canon_terms = _canonical_terms_for_plan(plan)
    _recompute_auto_para(para, canon_terms)

    # Check whole-paragraph 8-gram leak across chunk boundary too
    para_leaks = check_ai_8gram_leaks(para["text"], refs)
    if para_leaks:
        para["chunks"].pop()
        if not para["chunks"]:
            state["paragraphs"].pop()
        else:
            _recompute_auto_para(para, canon_terms)
        sys.exit(f"REJECTED: paragraph boundary created 8-gram leak: {para_leaks[:2]}.")

    # Reuse pre-scored inline Desklib score when final paragraph matches full preview; otherwise score live
    cand_raw = batch["candidates"][cid]
    expected_chunk = _join_steer_and_quote(steer, cand_raw)
    expected_preview = (prev_para_text.strip() + " " + expected_chunk).strip() if prev_para_text.strip() else expected_chunk
    batch_scores = batch.get("desklib_scores") or []
    if cid < len(batch_scores) and para["text"] == expected_preview:
        desk_p = float(batch_scores[cid])
    else:
        srv = _get_olmo_server(state.get("server", "fp8"))
        desk_p = float(srv.score_desklib.remote(para["text"]))
    para["desklib"] = desk_p
    _save_state(run_dir, state)

    # Compute live global fact_ledger coverage across whole essay so far
    full_draft = "\n\n".join(p["text"] for p in state["paragraphs"])
    ledger = [str(x) for x in plan.get("fact_ledger", [])]
    cov = check_must_preserve_recall(full_draft, ledger)
    total_w = sum(p["words"] for p in state["paragraphs"])

    out = {
        "status": "APPENDED",
        "picked_choice": chosen["choice"],
        "selected_from_valid": [o["choice"] for o in valid_opts],
        "selection_mode": selection_mode,
        "dropped_invalid": reject_reasons,
        "para_id": para["id"],
        "para_chunks": len(para["chunks"]),
        "para_words": para["words"],
        "para_copy_rate": para["copy_rate"],
        "para_desklib_status": "PASS" if desk_p <= 0.20 else "WARN_HIGH",
        "desklib_warn": desk_p > 0.20,
        "essay_paras": len(state["paragraphs"]),
        "essay_words": total_w,
        "ledger_coverage": f"{cov['matched']}/{cov['total']} ({cov['recall']*100:.1f}%)",
        "remaining_facts": cov["missing"][:10],
        "para_text": para["text"],
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))


def cmd_undo(args: argparse.Namespace) -> None:
    run_dir = Path(args.run_dir)
    plan = _load_plan(run_dir)
    state = _load_state(run_dir)
    if not state["paragraphs"]:
        sys.exit("Nothing to undo (draft is empty).")
    if args.para:
        removed = state["paragraphs"].pop()
        _save_state(run_dir, state)
        print(f"UNDID entire paragraph {removed['id']} ({removed.get('words', 0)}w). Remaining paras: {len(state['paragraphs'])}")
        return
    para = state["paragraphs"][-1]
    if not para.get("chunks"):
        state["paragraphs"].pop()
    else:
        para["chunks"].pop()
        if not para["chunks"]:
            state["paragraphs"].pop()
        else:
            _recompute_auto_para(para, _canonical_terms_for_plan(plan))
            srv = _get_olmo_server(state.get("server", "fp8"))
            para["desklib"] = float(srv.score_desklib.remote(para["text"]))
    _save_state(run_dir, state)
    print(f"UNDID last chunk. Remaining paras: {len(state['paragraphs'])}")


def cmd_sample(args: argparse.Namespace) -> None:
    run_dir = Path(args.run_dir)
    plan = _load_plan(run_dir)
    _find_para_spec(plan, args.para)
    full_orig = _load_source(run_dir)
    pool = _load_pool(run_dir, args.para)

    ctx_block = ""
    if args.context:
        if args.context.startswith("@"):
            ctx_block = Path(args.context[1:]).read_text(encoding="utf-8").strip()
        else:
            ctx_block = args.context.strip()
        if ctx_block and ctx_block not in pool["contexts"]:
            pool["contexts"].append(ctx_block)

    prefixes = [p.strip() for p in args.prefixes if p.strip()]
    if not prefixes:
        sys.exit("ERROR: provide at least 1 non-empty prefix.")

    gpu_prefixes = [f"{ctx_block}\n\n{p}" if ctx_block else p for p in prefixes]
    srv = _get_olmo_server()
    t0 = time.time()
    raws = srv.sample_batch.remote(
        gpu_prefixes,
        n_per_prefix=args.n,
        max_new_tokens=args.max_tokens,
        temperature=args.temp,
        top_p=args.top_p,
    )
    elapsed = time.time() - t0

    allowed_ents = _allowed_entities_for_plan(plan, full_orig + "\n" + ctx_block)
    refs = _reference_texts_for_leak_check(full_orig, pool["contexts"])
    added = []
    for rw in raws:
        c = rw.strip()
        if len(c.split()) >= 6:
            sid = len(pool["samples"])
            pool["samples"].append(c)
            added.append((sid, c))
    pool["calls"] = int(pool.get("calls", 0)) + 1
    _save_pool(run_dir, args.para, pool)

    print(f"=== SAMPLED {len(added)} continuations for {args.para} (T={args.temp}, {elapsed:.1f}s, pool={len(pool['samples'])}) ===\n")
    for sid, txt in added:
        warns = annotate_sample_warnings(txt, allowed_ents, full_orig, reference_texts=refs)
        print(f"[S{sid}] {txt}")
        if warns:
            print(f"  [!] {' | '.join(warns)}")
        print()


def cmd_submit(args: argparse.Namespace) -> None:
    run_dir = Path(args.run_dir)
    plan = _load_plan(run_dir)
    para_spec = _find_para_spec(plan, args.para)
    full_orig = _load_source(run_dir)
    pool = _load_pool(run_dir, args.para)
    if not pool["samples"]:
        sys.exit(f"ERROR: no samples in pool for {args.para}. Call `halo sample` first.")

    if args.segments_file:
        raw_segs = json.loads(Path(args.segments_file).read_text(encoding="utf-8"))
    else:
        raw_segs = json.loads(args.segments)
    if isinstance(raw_segs, dict) and "segments" in raw_segs:
        raw_segs = raw_segs["segments"]
    if not isinstance(raw_segs, list) or not raw_segs:
        sys.exit("ERROR: segments must be a non-empty JSON list.")

    refs = _reference_texts_for_leak_check(full_orig, pool.get("contexts", []))
    canon_terms = _canonical_terms_for_plan(plan)
    res = resolve_and_verify_segments(
        raw_segs,
        pool["samples"],
        refs,
        full_orig=full_orig,
        canonical_terms=canon_terms,
        min_span_words=DEFAULT_MIN_SPAN_WORDS,
    )

    text = res["text"]
    if len(text.split()) < 25:
        print(json.dumps({"status": "REJECTED", "errors": [f"Text too short ({len(text.split())}w)"], "bad_spans": res["bad_spans"]}, indent=2))
        sys.exit(1)

    ent_check = check_must_preserve_recall(text, para_spec.get("must_preserve", []))
    target_w = int(para_spec.get("target_words", 110))
    wr = round(len(text.split()) / max(1, target_w), 3)

    srv = _get_olmo_server()
    desk_p = float(srv.score_desklib.remote(text))

    errors: list[str] = []
    if res["bad_spans"]:
        errors.append(f"Non-verbatim/invalid spans: {res['bad_spans']}")
    if res["copy_rate"] < args.min_copy:
        errors.append(f"copy_rate={res['copy_rate']:.3f} < {args.min_copy:.2f} (uncovered: {res['uncovered_phrases'][:5]})")
    if res["ai_8gram_leaks"] > 0:
        errors.append(f"ai_8gram_leaks={res['ai_8gram_leaks']}: {res['ai_leak_samples'][:2]}")
    if res["bad_attributions"]:
        errors.append(f"Forbidden press/meta attributions: {res['bad_attributions']}")
    if ent_check["recall"] < args.min_ent_recall:
        errors.append(f"entity_recall={ent_check['recall']:.3f} < {args.min_ent_recall:.2f}; missing={ent_check['missing'][:6]}")
    if not (DEFAULT_MIN_WRAT <= wr <= DEFAULT_MAX_WRAT):
        errors.append(f"word_ratio={wr:.2f} ({len(text.split())}w vs target {target_w}w)")
    if desk_p > args.max_desklib:
        errors.append(f"Desklib={desk_p:.3f} > {args.max_desklib:.2f}")

    passed = len(errors) == 0
    receipt = {
        "para_id": args.para,
        "section": para_spec.get("section", ""),
        "passed_all_gates": passed,
        "forced": bool(args.force_best and not passed),
        "text": text,
        "text_sha256": sha256_text(text),
        "pool_size": len(pool["samples"]),
        "pool_sha256": sha256_text(json.dumps(pool["samples"], ensure_ascii=False)),
        "copy_rate": res["copy_rate"],
        "seg_copy_rate": res["seg_copy_rate"],
        "greedy_copy_rate": res["greedy_copy_rate"],
        "desklib": desk_p,
        "entity_recall": ent_check["recall"],
        "missing_facts": ent_check["missing"],
        "words": len(text.split()),
        "target_words": target_w,
        "word_ratio": wr,
        "ai_8gram_leaks": res["ai_8gram_leaks"],
        "bad_attributions": res["bad_attributions"],
        "long_glues": res["long_glues"],
        "microfix_applied": False,
        "segments": raw_segs,
    }
    if passed or args.force_best:
        _receipt_path(run_dir, args.para).write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        json.dumps(
            {
                "status": "PASS" if passed else ("SAVED_FORCED" if args.force_best else "REJECTED"),
                "para_id": args.para,
                "copy_rate": res["copy_rate"],
                "desklib": desk_p,
                "entity_recall": ent_check["recall"],
                "words": len(text.split()),
                "errors": errors,
                "text": text,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    if not passed and not args.force_best:
        sys.exit(2)


def cmd_microfix(args: argparse.Namespace) -> None:
    run_dir = Path(args.run_dir)
    plan = _load_plan(run_dir)
    full_orig = _load_source(run_dir)
    canon_terms = _canonical_terms_for_plan(plan)

    if args.text_file:
        raw_edit = Path(args.text_file).read_text(encoding="utf-8").strip()
    else:
        raw_edit = args.text.strip()
    edited = restore_canonical_diacritics(clean_seam_punctuation(raw_edit), canon_terms)

    if _is_autoregressive(run_dir):
        state = _load_state(run_dir)
        para = next((p for p in state["paragraphs"] if p["id"] == args.para), None)
        if para is None:
            sys.exit(f"ERROR: paragraph '{args.para}' not found in draft_state.json.")
        prev_text = para["text"]
        prev_desk = float(para["desklib"])
        sample_pool = [ch["quote"] for ch in para.get("chunks", []) if ch.get("quote")]
        refs = _reference_texts_for_leak_check(full_orig, [state.get("style_primer_text", "")] + state.get("contexts", []))
        min_copy = args.min_copy if args.min_copy is not None else AUTO_MIN_COPY_RATE
        diff = analyze_microfix_diff(prev_text, edited, max_pct=args.max_pct, max_consec_content=args.max_consec)
        cr_info = compute_span_copy_rate(edited, sample_pool, refs, min_span_words=DEFAULT_MIN_SPAN_WORDS)
        bad_attrs = check_bad_attributions(edited, full_orig)
        sw = _get_scorer_worker()
        new_desk = float(sw.score_desklib.remote(edited))
        desk_delta = round(new_desk - prev_desk, 4)

        errors = list(diff["violations"])
        if cr_info["copy_rate"] < min_copy:
            errors.append(f"Post-microfix copy_rate={cr_info['copy_rate']:.3f} < {min_copy:.2f}")
        if cr_info["ai_8gram_leaks"] > 0:
            errors.append(f"ai_8gram_leaks={cr_info['ai_8gram_leaks']}: {cr_info['ai_leak_samples'][:2]}")
        if bad_attrs:
            errors.append(f"Forbidden attributions: {bad_attrs}")
        if new_desk > args.max_desklib:
            errors.append(f"Post-microfix Desklib={new_desk:.3f} > {args.max_desklib:.2f}")
        elif new_desk > 0.22 and desk_delta > DEFAULT_MAX_DESKLIB_MICROFIX_DELTA:
            errors.append(
                f"Post-microfix Desklib={new_desk:.3f} in caution zone (>0.22) and jumped +{desk_delta:.3f} (> +{DEFAULT_MAX_DESKLIB_MICROFIX_DELTA:.2f})"
            )

        ok = len(errors) == 0
        if ok:
            para["pre_microfix_text"] = prev_text
            para["text"] = edited
            para["text_sha256"] = sha256_text(edited)
            para["copy_rate"] = cr_info["copy_rate"]
            para["desklib"] = new_desk
            para["words"] = len(edited.split())
            para["microfix_applied"] = True
            para["microfix_diff"] = diff
            _save_state(run_dir, state)

        print(
            json.dumps(
                {
                    "status": "MICROFIX_APPLIED" if ok else "MICROFIX_REJECTED",
                    "para_id": args.para,
                    "copy_rate": cr_info["copy_rate"],
                    "desklib_prev": prev_desk,
                    "desklib_new": new_desk,
                    "desklib_delta": desk_delta,
                    "charged_words": diff["charged_words"],
                    "charged_pct": diff["charged_pct"],
                    "morph_free_edits": diff["morph_free_edits"],
                    "max_consec_content": diff["max_consec_content"],
                    "edit_log": diff["edit_log"],
                    "errors": errors,
                    "text": edited,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        if not ok:
            sys.exit(2)
        return

    # Legacy splicing mode microfix
    para_spec = _find_para_spec(plan, args.para)
    pool = _load_pool(run_dir, args.para)
    rp = _receipt_path(run_dir, args.para)
    if not rp.exists():
        sys.exit(f"ERROR: no verified receipt for {args.para}.")
    receipt = json.loads(rp.read_text(encoding="utf-8"))
    prev_text = receipt["text"]
    prev_desk = float(receipt["desklib"])
    min_copy = args.min_copy if args.min_copy is not None else DEFAULT_MIN_COPY_RATE
    diff = analyze_microfix_diff(prev_text, edited, max_pct=args.max_pct, max_consec_content=args.max_consec)
    refs = _reference_texts_for_leak_check(full_orig, pool.get("contexts", []))
    cr_info = compute_span_copy_rate(edited, pool["samples"], refs, min_span_words=DEFAULT_MIN_SPAN_WORDS)
    ent_check = check_must_preserve_recall(edited, para_spec.get("must_preserve", []))
    bad_attrs = check_bad_attributions(edited, full_orig)
    sw = _get_scorer_worker()
    new_desk = float(sw.score_desklib.remote(edited))
    desk_delta = round(new_desk - prev_desk, 4)

    errors = list(diff["violations"])
    if cr_info["copy_rate"] < min_copy:
        errors.append(f"Post-microfix copy_rate={cr_info['copy_rate']:.3f} < {min_copy:.2f}")
    if cr_info["ai_8gram_leaks"] > 0:
        errors.append(f"ai_8gram_leaks={cr_info['ai_8gram_leaks']}")
    if bad_attrs:
        errors.append(f"Forbidden attributions: {bad_attrs}")
    if ent_check["recall"] < args.min_ent_recall:
        errors.append(f"Post-microfix entity_recall={ent_check['recall']:.3f} < {args.min_ent_recall:.2f}")
    if new_desk > args.max_desklib:
        errors.append(f"Post-microfix Desklib={new_desk:.3f} > {args.max_desklib:.2f}")
    elif new_desk > 0.22 and desk_delta > DEFAULT_MAX_DESKLIB_MICROFIX_DELTA:
        errors.append(f"Post-microfix Desklib={new_desk:.3f} (>0.22) jumped +{desk_delta:.3f}")

    ok = len(errors) == 0
    if ok:
        receipt["pre_microfix_text"] = prev_text
        receipt["text"] = edited
        receipt["text_sha256"] = sha256_text(edited)
        receipt["copy_rate"] = cr_info["copy_rate"]
        receipt["desklib"] = new_desk
        receipt["entity_recall"] = ent_check["recall"]
        receipt["words"] = len(edited.split())
        receipt["microfix_applied"] = True
        receipt["microfix_diff"] = diff
        rp.write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        json.dumps(
            {
                "status": "MICROFIX_APPLIED" if ok else "MICROFIX_REJECTED",
                "para_id": args.para,
                "copy_rate": cr_info["copy_rate"],
                "desklib_prev": prev_desk,
                "desklib_new": new_desk,
                "desklib_delta": desk_delta,
                "charged_words": diff["charged_words"],
                "errors": errors,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    if not ok:
        sys.exit(2)


def cmd_status(args: argparse.Namespace) -> None:
    run_dir = Path(args.run_dir)
    plan = _load_plan(run_dir)
    if _is_autoregressive(run_dir):
        state = _load_state(run_dir)
        hdr = f"{'Para':6s} | {'Chunks':6s} | {'Copy':6s} | {'Desk':6s} | {'Words':5s} | {'MaxS':4s} | {'EmD':3s} | {'MF':3s}"
        print(hdr)
        print("-" * len(hdr))
        for p in state["paragraphs"]:
            txt = p["text"]
            sents = [x.strip() for x in re.split(r"(?<=[.!?])\s+", txt) if len(x.split()) >= 2]
            max_s = max((len(x.split()) for x in sents), default=0)
            emd = txt.count("—")
            mf = "yes" if p.get("microfix_applied") else "no"
            print(
                f"{p['id']:6s} | {len(p['chunks']):6d} | {p['copy_rate']:6.3f} | {p['desklib']:6.3f} | "
                f"{p['words']:5d} | {max_s:4d} | {emd:3d} | {mf:3s}"
            )
        full_txt = "\n\n".join(p["text"] for p in state["paragraphs"])
        cov = check_must_preserve_recall(full_txt, [str(x) for x in plan.get("fact_ledger", [])])
        tot_w = sum(p["words"] for p in state["paragraphs"])
        tot_chunks = sum(len(p["chunks"]) for p in state["paragraphs"])
        n_batches = len(state["batches"])
        wasted = max(0, n_batches - tot_chunks)
        waste_pct = (wasted / n_batches * 100.0) if n_batches else 0.0
        tot_gpu_sec = sum(float(b.get("gpu_sec", 0.0)) for b in state["batches"])
        backends = sorted({str(b.get("backend", "unknown")) for b in state["batches"]})
        est_usd = (tot_gpu_sec / 3600.0) * 1.95
        print(
            f"\nTotal: {len(state['paragraphs'])} paras | {tot_w} words | Chunks: {tot_chunks} | "
            f"Batches: {n_batches} (wasted={wasted}, {waste_pct:.1f}%) | Ledger: {cov['matched']}/{cov['total']} ({cov['recall']*100:.1f}%)"
        )
        print(
            f"GPU: {tot_gpu_sec:.1f}s ({tot_gpu_sec/max(1,n_batches):.2f}s/batch) | "
            f"backend={','.join(backends) or '-'} | est_L40S_cost=${est_usd:.4f}"
        )
        if cov["missing"]:
            print("Remaining ledger facts:")
            for m in cov["missing"]:
                print(f"  - {m}")
        return

    hdr = f"{'Para':8s} | {'State':10s} | {'Copy':6s} | {'Desk':6s} | {'EntR':6s} | {'Words':7s} | {'Pool':4s} | {'MF':3s}"
    print(hdr)
    print("-" * len(hdr))
    for p in plan["paragraphs"]:
        pid = p["id"]
        pool = _load_pool(run_dir, pid)
        rp = _receipt_path(run_dir, pid)
        if not rp.exists():
            print(f"{pid:8s} | {'PENDING':10s} | {'-':6s} | {'-':6s} | {'-':6s} | {'0/' + str(p['target_words']):7s} | {len(pool['samples']):4d} | -")
            continue
        r = json.loads(rp.read_text(encoding="utf-8"))
        st_lbl = "PASS" if r.get("passed_all_gates") else "FORCED"
        mf_lbl = "yes" if r.get("microfix_applied") else "no"
        print(
            f"{pid:8s} | {st_lbl:10s} | {r['copy_rate']:6.3f} | {r['desklib']:6.3f} | "
            f"{r['entity_recall']:6.3f} | {str(r['words']) + '/' + str(r['target_words']):7s} | "
            f"{len(pool['samples']):4d} | {mf_lbl:3s}"
        )


def cmd_build(args: argparse.Namespace) -> None:
    run_dir = Path(args.run_dir)
    plan = _load_plan(run_dir)
    full_orig = _load_source(run_dir)
    blocks: list[str] = []
    failures: list[str] = []
    stats = []

    if _is_autoregressive(run_dir):
        state = _load_state(run_dir)
        min_copy = args.min_copy if args.min_copy is not None else AUTO_MIN_COPY_RATE
        refs = _reference_texts_for_leak_check(full_orig, [state.get("style_primer_text", "")] + state.get("contexts", []))
        cur_section = None
        for p in state["paragraphs"]:
            pid = p["id"]
            txt = p["text"]
            if sha256_text(txt) != p.get("text_sha256"):
                failures.append(f"{pid}: SHA-256 mismatch (draft_state tampered!)")
                continue
            quotes = [ch["quote"] for ch in p.get("chunks", []) if ch.get("quote")]
            cr_check = compute_span_copy_rate(txt, quotes, refs, min_span_words=DEFAULT_MIN_SPAN_WORDS)
            eff_copy = max(cr_check["copy_rate"], float(p.get("copy_rate", 0.0))) if not p.get("microfix_applied") else cr_check["copy_rate"]
            if eff_copy < min_copy:
                failures.append(f"{pid}: copy_rate={eff_copy:.3f} < {min_copy:.2f}")
            if cr_check["ai_8gram_leaks"] > 0:
                failures.append(f"{pid}: ai_8gram_leaks={cr_check['ai_8gram_leaks']}")
            if check_bad_attributions(txt, full_orig):
                failures.append(f"{pid}: forbidden attribution")
            if float(p.get("desklib", 1.0)) > args.max_desklib:
                failures.append(f"{pid}: desklib={p['desklib']:.3f} > {args.max_desklib:.2f}")
            sec = p.get("section")
            if args.with_headings and sec and sec != cur_section:
                blocks.append(f"## {sec}")
                cur_section = sec
            blocks.append(txt)
            stats.append({"id": pid, "copy_rate": eff_copy, "desklib": p["desklib"], "words": len(txt.split())})
    else:
        min_copy = args.min_copy if args.min_copy is not None else DEFAULT_MIN_COPY_RATE
        cur_section = None
        for p in plan["paragraphs"]:
            pid = p["id"]
            rp = _receipt_path(run_dir, pid)
            if not rp.exists():
                failures.append(f"{pid}: missing verified receipt")
                continue
            r = json.loads(rp.read_text(encoding="utf-8"))
            txt = r["text"]
            if sha256_text(txt) != r.get("text_sha256"):
                failures.append(f"{pid}: SHA-256 mismatch")
                continue
            pool = _load_pool(run_dir, pid)
            refs = _reference_texts_for_leak_check(full_orig, pool.get("contexts", []))
            cr_check = compute_span_copy_rate(txt, pool["samples"], refs, min_span_words=DEFAULT_MIN_SPAN_WORDS)
            eff_copy = max(cr_check["copy_rate"], float(r.get("seg_copy_rate", 0.0))) if not r.get("microfix_applied") else cr_check["copy_rate"]
            if eff_copy < min_copy:
                failures.append(f"{pid}: copy_rate={eff_copy:.3f} < {min_copy:.2f}")
            if cr_check["ai_8gram_leaks"] > 0:
                failures.append(f"{pid}: ai_8gram_leaks={cr_check['ai_8gram_leaks']}")
            if check_bad_attributions(txt, full_orig):
                failures.append(f"{pid}: forbidden attribution")
            if float(r.get("desklib", 1.0)) > args.max_desklib:
                failures.append(f"{pid}: desklib={r['desklib']:.3f} > {args.max_desklib:.2f}")
            sec = p.get("section")
            if args.with_headings and sec and sec != cur_section:
                blocks.append(f"## {sec}")
                cur_section = sec
            blocks.append(txt)
            stats.append({"id": pid, "copy_rate": eff_copy, "desklib": r["desklib"], "words": len(txt.split())})

    if failures and not args.allow_forced:
        print("BUILD BLOCKED BY RECEIPT LOCK:", file=sys.stderr)
        for f in failures:
            print(f"  - {f}", file=sys.stderr)
        sys.exit(2)

    final_text = "\n\n".join(blocks).strip() + "\n"
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(final_text, encoding="utf-8")

    avg_cr = sum(s["copy_rate"] for s in stats) / max(1, len(stats))
    avg_dk = sum(s["desklib"] for s in stats) / max(1, len(stats))
    tot_w = sum(s["words"] for s in stats)
    print(f"BUILT {out_path} | paras={len(stats)} | words={tot_w} | avg_copy={avg_cr:.3f} | avg_desklib={avg_dk:.3f}")
    if failures:
        print(f"WARNINGS (--allow-forced): {failures}")


def cmd_score(args: argparse.Namespace) -> None:
    spec = json.loads(Path(args.entries).read_text(encoding="utf-8"))
    orig_map: dict[str, str] = spec["orig_map"]
    entries: list[dict[str, Any]] = spec["entries"]

    sw = _get_scorer_worker()
    gs = sw.score_all.remote(orig_map, entries)

    rows = []
    for i, e in enumerate(entries):
        rn, t, txt = e["run_name"], e["topic"], e["text"]
        rd = readability_metrics(txt)
        lm = calc_lexical_metrics(orig_map[t], txt)
        rows.append(
            {
                "run_name": rn,
                "topic": t,
                **rd,
                "word_ratio": lm["word_ratio"],
                "ent_f1": lm["ent_f1"],
                "halluc_nums": lm["halluc_nums"],
                "rougel_f1": lm["rougel_f1"],
                "bigram_div": lm["bigram_div"],
                "burstiness_cv": lm["burst"],
                "bge_sim": gs["bge_sim"][i],
                "nli_entail_mean": gs["nli_entail_mean"][i],
                "nli_contra_mean": gs["nli_contra_mean"][i],
                "nli_contra_max": gs["nli_contra_max"][i],
                "desklib_ai": gs["desklib_ai"][i],
            }
        )

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"rows": rows}, indent=2), encoding="utf-8")

    hdr = f"{'Run':30s} | {'Topic':10s} | {'P':>2s} | {'W':>4s} | {'FKGL':>4s} | {'EF1':>6s} | {'HN':>2s} | {'RL':>5s} | {'BiD':>5s} | {'Bst':>5s} | {'NLIc':>5s} | {'Desk':>6s}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        ts = r["topic"].split("_")[-1][:10]
        print(
            f"{r['run_name']:30s} | {ts:10s} | {r['para_count']:2d} | {r['word_ratio']:4.2f} | {r['fkgl']:4.1f} | "
            f"{r['ent_f1']*100:5.1f}% | {r['halluc_nums']:2d} | {r['rougel_f1']:5.3f} | {r['bigram_div']:5.3f} | "
            f"{r['burstiness_cv']:5.3f} | {r['nli_contra_mean']:5.3f} | {r['desklib_ai']*100:5.1f}%"
        )


def main() -> None:
    ap = argparse.ArgumentParser(prog="halo", description="Agentic HALO CLI (Autoregressive Continuation + Splicing)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_h = sub.add_parser("health", help="Check deployed Modal OLMo server health")
    p_h.add_argument("--server", choices=["fp8", "awq4"], default="fp8")
    p_h.set_defaults(func=cmd_health)

    p_i = sub.add_parser("init", help="Initialize a run directory")
    p_i.add_argument("run_dir")
    p_i.add_argument("--plan", required=True)
    p_i.add_argument("--source", default="")
    p_i.add_argument("--style-primer", default="")
    p_i.add_argument("--mode", choices=["autoregressive", "splicing"], default="autoregressive")
    p_i.add_argument("--server", choices=["fp8", "awq4"], default="fp8")
    p_i.set_defaults(func=cmd_init)

    p_c = sub.add_parser("continue", help="Sample K=5 OLMo-2-32B continuations (binary Desklib gate) from the actual essay so far")
    p_c.add_argument("run_dir")
    p_c.add_argument("--steer", default="", help="Optional 0-4 plain words to steer next beat (NO em-dashes!)")
    p_c.add_argument("--new-para", action="store_true", help="Start a new paragraph")
    p_c.add_argument("--n", type=int, default=5)
    p_c.add_argument("--temp", type=float, default=1.10)
    p_c.add_argument("--top-p", type=float, default=0.95)
    p_c.add_argument("--max-tokens", type=int, default=140)
    p_c.add_argument("--context", default="", help="Optional disposable background note (or @filepath) for specific/private facts")
    p_c.set_defaults(func=cmd_continue)

    p_a = sub.add_parser("append", help="Append 1-3 contiguous verbatim sentences (random pick from --options valid pool)")
    p_a.add_argument("run_dir")
    p_a.add_argument("--choice", default="", help="Single candidate ID fallback, e.g. C3")
    p_a.add_argument("--quote", default=None)
    p_a.add_argument("--quote-file", default=None)
    p_a.add_argument("--options", default=None, help="JSON list of ALL passing candidates [{'choice':'C0','quote':'...'}, ...]")
    p_a.add_argument("--options-file", default=None, help="Path to JSON file with ALL passing candidates")
    p_a.add_argument("--batch", type=int, default=None)
    p_a.add_argument("--new-para", action="store_true")
    p_a.add_argument("--section", default="")
    p_a.add_argument("--allow-emdash", action="store_true", help="Allow em-dashes (disabled by default)")
    p_a.set_defaults(func=cmd_append)

    p_u = sub.add_parser("undo", help="Undo last appended chunk (or --para to undo entire last paragraph)")
    p_u.add_argument("run_dir")
    p_u.add_argument("--para", action="store_true")
    p_u.set_defaults(func=cmd_undo)

    p_s = sub.add_parser("sample", help="[Legacy splicing] Sample OLMo-2-32B continuations for synthetic prefixes")
    p_s.add_argument("run_dir")
    p_s.add_argument("--para", required=True)
    p_s.add_argument("--prefixes", nargs="+", required=True)
    p_s.add_argument("--n", type=int, default=4)
    p_s.add_argument("--temp", type=float, default=1.05)
    p_s.add_argument("--top-p", type=float, default=0.95)
    p_s.add_argument("--max-tokens", type=int, default=160)
    p_s.add_argument("--context", default="")
    p_s.set_defaults(func=cmd_sample)

    p_sub = sub.add_parser("submit", help="[Legacy splicing] Verify & splice JSON segments")
    p_sub.add_argument("run_dir")
    p_sub.add_argument("--para", required=True)
    g_seg = p_sub.add_mutually_exclusive_group(required=True)
    g_seg.add_argument("--segments")
    g_seg.add_argument("--segments-file")
    p_sub.add_argument("--min-copy", type=float, default=DEFAULT_MIN_COPY_RATE)
    p_sub.add_argument("--max-desklib", type=float, default=DEFAULT_MAX_DESKLIB_SUBMIT)
    p_sub.add_argument("--min-ent-recall", type=float, default=DEFAULT_MIN_ENTITY_RECALL)
    p_sub.add_argument("--force-best", action="store_true")
    p_sub.set_defaults(func=cmd_submit)

    p_m = sub.add_parser("microfix", help="Apply Stage-3 guarded grammatical/phrase microfix")
    p_m.add_argument("run_dir")
    p_m.add_argument("--para", required=True)
    g_txt = p_m.add_mutually_exclusive_group(required=True)
    g_txt.add_argument("--text")
    g_txt.add_argument("--text-file")
    p_m.add_argument("--min-copy", type=float, default=None)
    p_m.add_argument("--max-desklib", type=float, default=DEFAULT_MAX_DESKLIB_MICROFIX)
    p_m.add_argument("--min-ent-recall", type=float, default=DEFAULT_MIN_ENTITY_RECALL)
    p_m.add_argument("--max-pct", type=float, default=DEFAULT_MICROFIX_MAX_PCT)
    p_m.add_argument("--max-consec", type=int, default=DEFAULT_MICROFIX_MAX_CONSEC_CONTENT)
    p_m.set_defaults(func=cmd_microfix)

    p_st = sub.add_parser("status", help="Show paragraph stats and fact ledger coverage")
    p_st.add_argument("run_dir")
    p_st.set_defaults(func=cmd_status)

    p_b = sub.add_parser("build", help="Compile final output strictly from verified receipts")
    p_b.add_argument("run_dir")
    p_b.add_argument("--out", required=True)
    p_b.add_argument("--min-copy", type=float, default=None)
    p_b.add_argument("--max-desklib", type=float, default=DEFAULT_MAX_DESKLIB_MICROFIX)
    p_b.add_argument("--with-headings", action="store_true")
    p_b.add_argument("--allow-forced", action="store_true")
    p_b.set_defaults(func=cmd_build)

    p_sc = sub.add_parser("score", help="Score essays on Modal ScorerWorker")
    p_sc.add_argument("--entries", required=True)
    p_sc.add_argument("--out", required=True)
    p_sc.set_defaults(func=cmd_score)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
