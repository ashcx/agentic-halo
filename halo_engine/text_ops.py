"""Pure-Python deterministic text verification, snapping, seam cleaning, and morphological microfix."""
from __future__ import annotations

import difflib
import hashlib
import re
import statistics as st
import unicodedata
from typing import Any

# ----------------------------------------------------------------------
# Constants & Thresholds
# ----------------------------------------------------------------------
DEFAULT_MIN_COPY_RATE = 0.78
DEFAULT_MIN_SPAN_WORDS = 3
DEFAULT_MAX_DESKLIB_SUBMIT = 0.20
DEFAULT_MAX_DESKLIB_MICROFIX = 0.25
DEFAULT_MAX_DESKLIB_MICROFIX_DELTA = 0.08
DEFAULT_MIN_ENTITY_RECALL = 0.85
DEFAULT_MIN_WRAT = 0.78
DEFAULT_MAX_WRAT = 1.30
DEFAULT_MICROFIX_MAX_PCT = 0.08
DEFAULT_MICROFIX_MAX_CONSEC_CONTENT = 6

RE_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
RE_WORD = re.compile(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*")
RE_ALPHA_WORD = re.compile(r"[A-Za-z]+")
RE_NUM = re.compile(r"\b\d{1,3}(?:,\d{3})+(?:\.\d+)?\b|\b\d+(?:\.\d+)?\b")

SKIP_CAPS = {
    "the", "this", "that", "these", "those", "however", "meanwhile", "when",
    "with", "from", "yet", "still", "more", "most", "even", "after", "before",
    "today", "because", "although", "while", "since", "within", "during",
    "instead", "rather", "many", "some", "other", "both", "each", "once",
    "then", "there", "their", "they", "here", "where", "what", "which",
    "also", "just", "only", "about", "into", "over", "under", "between",
    "through", "without", "among", "against", "across", "around", "such",
    "very", "much", "well", "first", "second", "third", "last", "next",
    "early", "late", "later", "earlier", "soon", "now", "already", "often",
    "always", "never", "sometimes", "usually", "almost", "nearly", "roughly",
    "unlike", "like", "despite", "though", "unless", "until", "whether",
    "further", "moreover", "furthermore", "indeed", "finally", "eventually",
    "initially", "originally", "similarly", "conversely", "alternatively",
    "not", "and", "but", "for", "nor", "yet", "are", "was", "were", "has",
    "have", "had", "can", "could", "will", "would", "may", "might", "must",
}

FUNCTION_WORDS = {
    "a", "an", "the", "and", "or", "but", "nor", "so", "yet", "for",
    "in", "on", "at", "to", "of", "by", "from", "with", "as", "into",
    "onto", "upon", "about", "above", "below", "under", "over", "through",
    "between", "among", "around", "near", "off", "out", "up", "down",
    "is", "am", "are", "was", "were", "be", "been", "being",
    "has", "have", "had", "do", "does", "did",
    "will", "would", "shall", "should", "can", "could", "may", "might", "must",
    "it", "its", "this", "that", "these", "those", "they", "them", "their",
    "he", "him", "his", "she", "her", "hers", "we", "us", "our", "you", "your",
    "who", "whom", "whose", "which", "what", "where", "when", "why", "how",
    "there", "here", "then", "than", "if", "while", "though", "although",
    "because", "since", "until", "unless", "whether", "not", "no", "also",
    "too", "very", "just", "only", "still", "even", "more", "most", "much",
    "many", "some", "any", "all", "both", "each", "every", "few", "other",
    "such", "own", "same", "so", "as",
}

# Common irregular verb/noun/article families mapped to canonical base stem
IRREGULAR_FAMILIES = {
    "a": "det_indef", "an": "det_indef", "the": "det_def",
    "is": "be", "am": "be", "are": "be", "was": "be", "were": "be", "be": "be", "been": "be", "being": "be",
    "has": "have", "have": "have", "had": "have", "having": "have",
    "do": "do", "does": "do", "did": "do", "done": "do", "doing": "do",
    "go": "go", "goes": "go", "went": "go", "gone": "go", "going": "go",
    "make": "make", "makes": "make", "made": "make", "making": "make",
    "take": "take", "takes": "take", "took": "take", "taken": "take", "taking": "take",
    "give": "give", "gives": "give", "gave": "give", "given": "give", "giving": "give",
    "come": "come", "comes": "come", "came": "come", "coming": "come",
    "see": "see", "sees": "see", "saw": "see", "seen": "see", "seeing": "see",
    "know": "know", "knows": "know", "knew": "know", "known": "know",
    "grow": "grow", "grows": "grow", "grew": "grow", "grown": "grow", "growing": "grow",
    "build": "build", "builds": "build", "built": "build", "building": "build",
    "bring": "bring", "brings": "bring", "brought": "bring", "bringing": "bring",
    "become": "become", "becomes": "become", "became": "become", "becoming": "become",
    "begin": "begin", "begins": "begin", "began": "begin", "begun": "begin", "beginning": "begin",
    "keep": "keep", "keeps": "keep", "kept": "keep", "keeping": "keep",
    "hold": "hold", "holds": "hold", "held": "hold", "holding": "hold",
    "write": "write", "writes": "write", "wrote": "write", "written": "write", "writing": "write",
    "show": "show", "shows": "show", "showed": "show", "shown": "show", "showing": "show",
    "lead": "lead", "leads": "lead", "led": "lead", "leading": "lead",
    "run": "run", "runs": "run", "ran": "run", "running": "run",
    "shoot": "shoot", "shoots": "shoot", "shot": "shoot", "shooting": "shoot",
    "find": "find", "finds": "find", "found": "find", "finding": "find",
    "say": "say", "says": "say", "said": "say", "saying": "say",
    "get": "get", "gets": "get", "got": "get", "gotten": "get", "getting": "get",
    "can": "can", "could": "can", "will": "will", "would": "will",
    "may": "may", "might": "may", "shall": "shall", "should": "shall",
    "child": "child", "children": "child", "person": "person", "people": "person",
    "mouse": "mouse", "mice": "mouse", "foot": "foot", "feet": "foot",
}

BAD_ATTRIBUTION_PATTERNS = (
    ("washington post", re.compile(r"\bwashington\s+post\b", re.I)),
    ("new york times", re.compile(r"\bnew\s+york\s+times\b|\bnytimes\b", re.I)),
    ("wall street journal", re.compile(r"\bwall\s+street\s+journal\b|\bwsj\b", re.I)),
    ("bbc", re.compile(r"\bbbc\b", re.I)),
    ("guardian", re.compile(r"\bthe\s+guardian\b", re.I)),
    ("reuters", re.compile(r"\breuters\b", re.I)),
    ("associated press", re.compile(r"\bassociated\s+press\b", re.I)),
    ("npr", re.compile(r"\bnpr\b", re.I)),
    ("cnn", re.compile(r"\bcnn\b", re.I)),
    ("forbes", re.compile(r"\bforbes\b", re.I)),
    ("wired", re.compile(r"\bwired\s+(?:magazine|reported|wrote)\b", re.I)),
    ("the atlantic", re.compile(r"\bthe\s+atlantic\b", re.I)),
    ("the economist", re.compile(r"\bthe\s+economist\b", re.I)),
    ("meta_article", re.compile(r"\b(?:said|wrote|notes|noted|stated|reported|claimed|explained)\s+the\s+(?:article|author|essay|piece|text|paper|report)\b", re.I)),
    ("meta_account", re.compile(r"\bwrote\s+in\s+(?:its|his|her|their)\s+(?:account|article|report|piece)\b", re.I)),
    ("meta_says", re.compile(r"\bthe\s+(?:article|author|essay|piece)\s+(?:says|said|states|stated|writes|wrote|claims|argues)\b", re.I)),
    ("according_to_source", re.compile(r"\baccording\s+to\s+the\s+(?:article|essay|author|piece|source\s+text)\b", re.I)),
)

ORPHAN_CONTEXT_PATTERNS = (
    ("museum/collection_ref", re.compile(r"\b(?:in\s+the\s+(?:center|museum|archive|library)['’]s\s+collection|in\s+our\s+collection)\b", re.I)),
    ("covid_era_anchor", re.compile(r"\b(?:move\s+out\s+of\s+the\s+covid\s+era|post-covid\s+era|during\s+lockdown)\b", re.I)),
    ("web_blog_meta", re.compile(r"\b(?:in\s+this\s+(?:blog\s+)?post|click\s+here|as\s+(?:mentioned|noted|shown)\s+(?:above|below)|in\s+part\s+[123]|previous\s+post|next\s+post|subscribe|leave\s+a\s+comment)\b", re.I)),
    ("first_person_blog", re.compile(r"\b(?:i\s+think|i\s+believe|in\s+my\s+opinion|my\s+blog|my\s+friend)\b", re.I)),
    ("polemic_rant", re.compile(r"\b(?:both\s+repulsive\s+and\s+wrong|idiotic|absurd\s+nonsense|stupid\s+myth)\b", re.I)),
)


# ----------------------------------------------------------------------
# Normalization & Tokenization
# ----------------------------------------------------------------------
def strip_diacritics(text: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c)
    )


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def norm_num(s: str) -> str:
    val = s.replace(",", "")
    return val.rstrip("0").rstrip(".") if "." in val else val


def extract_numbers(text: str) -> set[str]:
    return {norm_num(m.group(0)) for m in RE_NUM.finditer(text)}


def tok_list(text: str) -> list[str]:
    return [w.lower() for w in re.findall(r"[A-Za-z0-9]+", strip_diacritics(text))]


def tok_spans(text: str) -> list[tuple[str, int, int]]:
    """Return (ascii_lower_token, start_char, end_char) preserving exact original indices."""
    out: list[tuple[str, int, int]] = []
    # Match Unicode letters/digits so accented words like Karikó stay one token!
    for m in re.finditer(r"[^\W_]+", text, flags=re.UNICODE):
        norm = re.sub(r"[^a-z0-9]+", "", strip_diacritics(m.group(0)).lower())
        if norm:
            out.append((norm, m.start(), m.end()))
    return out


def extract_entities_and_nums(text: str) -> set[str]:
    clean = strip_diacritics(text)
    nums = extract_numbers(clean)
    caps = set()
    for m in re.finditer(
        r"(?<![.!?]\s)(?<![.!?]\n)(?<!^)\b([A-Z][A-Za-z0-9-]{2,})\b",
        clean,
        flags=re.MULTILINE,
    ):
        w = m.group(1).lower().strip("-")
        if w not in SKIP_CAPS:
            caps.add(w)
    for m in re.finditer(r"\b([A-Z]{1,6}-?[A-Z0-9]*\d[A-Za-z0-9-]*)\b", clean):
        caps.add(m.group(1).lower().strip("-"))
    return nums | caps


def restore_canonical_diacritics(text: str, canonical_terms: list[str]) -> str:
    """Deterministically restore accented proper nouns (e.g. Kariko -> Karikó)."""
    out = text
    for term in canonical_terms:
        for tok in re.findall(r"[^\W_]+", term, flags=re.UNICODE):
            plain = strip_diacritics(tok)
            if plain != tok and len(plain) >= 4:
                out = re.sub(rf"\b{re.escape(plain)}\b", tok, out)
    return out


# ----------------------------------------------------------------------
# Stemming & Morphological Equivalence (for Smart Microfix)
# ----------------------------------------------------------------------
def rough_stem(word: str) -> str:
    w = re.sub(r"[^a-z0-9]", "", strip_diacritics(word).lower())
    if not w:
        return ""
    if w in IRREGULAR_FAMILIES:
        return IRREGULAR_FAMILIES[w]
    if len(w) <= 3:
        return w
    # Strip common English inflectional suffixes conservatively
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("ied") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("ing") and len(w) > 5:
        base = w[:-3]
        if len(base) >= 3 and base[-1] == base[-2]:
            base = base[:-1]
        return base
    if w.endswith("ed") and len(w) > 4:
        base = w[:-2]
        if len(base) >= 3 and base[-1] == base[-2]:
            base = base[:-1]
        return base
    if w.endswith("es") and len(w) > 4 and w[-3] in ("s", "x", "z", "h", "o"):
        return w[:-2]
    if w.endswith("s") and not w.endswith("ss") and len(w) > 3:
        return w[:-1]
    if w.endswith("ly") and len(w) > 5:
        return w[:-2]
    return w


def is_morphological_pair(a: str, b: str) -> bool:
    """True if a and b are merely inflections / word-forms of the same word."""
    la = re.sub(r"[^a-z0-9]", "", strip_diacritics(a).lower())
    lb = re.sub(r"[^a-z0-9]", "", strip_diacritics(b).lower())
    if la == lb:
        return True
    sa, sb = rough_stem(la), rough_stem(lb)
    if sa == sb and sa != "":
        return True
    # Handle silent-e drop: continue/continuing, use/using, make/making
    if sa + "e" == sb or sb + "e" == sa:
        return True
    if sa + "e" == lb or sb + "e" == la:
        return True
    return False


def is_auxiliary_morph_span(old_toks: list[str], new_toks: list[str]) -> bool:
    """True for adjacent inflection/tense changes like ['rents', 'is', 'continuing'] <-> ['rent', 'continues']."""
    aux = {"is", "am", "are", "was", "were", "be", "been", "being", "has", "have", "had", "do", "does", "did", "will", "would"}
    old_core = [t for t in old_toks if t not in aux]
    new_core = [t for t in new_toks if t not in aux]
    if len(old_core) >= 1 and len(old_core) == len(new_core) and all(is_morphological_pair(a, b) for a, b in zip(old_core, new_core)):
        return True
    return False


# ----------------------------------------------------------------------
# Lexical / Readability / Leak / Attribution Checks
# ----------------------------------------------------------------------
def rouge_l_f1(ref_txt: str, cand_txt: str) -> float:
    ref, cand = tok_list(ref_txt), tok_list(cand_txt)
    m, n = len(ref), len(cand)
    if m == 0 or n == 0:
        return 0.0
    if n > m:
        ref, cand = cand, ref
        m, n = n, m
    prev = [0] * (n + 1)
    for a in ref:
        curr = [0] * (n + 1)
        for j, b in enumerate(cand, 1):
            curr[j] = prev[j - 1] + 1 if a == b else (prev[j] if prev[j] >= curr[j - 1] else curr[j - 1])
        prev = curr
    lcs = prev[n]
    if lcs == 0:
        return 0.0
    p, r = lcs / len(cand), lcs / len(ref)
    return (2.0 * p * r) / (p + r)


def bigram_divergence(a: str, b: str) -> float:
    def bg(s: str) -> set[tuple[str, str]]:
        ws = tok_list(s)
        return {(ws[i], ws[i + 1]) for i in range(len(ws) - 1)}

    ba, bb = bg(a), bg(b)
    return 0.0 if (not ba and not bb) else 1.0 - (len(ba & bb) / len(ba | bb))


def burstiness_cv(text: str) -> float:
    sents = [x.strip() for x in RE_SENT_SPLIT.split(text.strip()) if len(x.split()) >= 2]
    if len(sents) < 2:
        return 0.0
    lens = [len(x.split()) for x in sents]
    mu = st.mean(lens)
    return (st.pstdev(lens) / mu) if mu > 0 else 0.0


def count_syllables(word: str) -> int:
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 0
    if len(w) <= 3:
        return 1
    if w.endswith(("es", "ed")) and not w.endswith(("ted", "ded", "ses", "zes", "xes", "ches", "shes", "ies", "les")):
        w = w[:-2]
    elif w.endswith("e") and not w.endswith("le"):
        w = w[:-1]
    elif w.endswith("le") and len(w) > 2 and w[-3] in "aeiouy":
        w = w[:-1]
    return max(1, len(re.findall(r"[aeiouy]+", w)))


def readability_metrics(text: str) -> dict[str, Any]:
    s = text.strip()
    paras = [p.strip() for p in re.split(r"\n\s*\n", s) if p.strip()]
    sents = [x.strip() for x in RE_SENT_SPLIT.split(s) if len(x.split()) >= 2]
    words = RE_WORD.findall(s)
    alpha_words = RE_ALPHA_WORD.findall(s)
    nw, ns, npa = len(words), max(1, len(sents)), len(paras)
    if nw == 0:
        return {"words": 0, "sents": 0, "para_count": npa, "fre": 0.0, "fkgl": 0.0}
    syl = sum(count_syllables(w) for w in alpha_words)
    wps = nw / ns
    spw = syl / max(1, len(alpha_words))
    return {
        "words": nw,
        "sents": len(sents),
        "para_count": npa,
        "fre": round(206.835 - 1.015 * wps - 84.6 * spw, 2),
        "fkgl": round(0.39 * wps + 11.8 * spw - 15.59, 2),
    }


def calc_lexical_metrics(orig: str, cand: str) -> dict[str, Any]:
    o_ent = extract_entities_and_nums(orig)
    c_ent = extract_entities_and_nums(cand)
    o_num = extract_numbers(orig)
    c_num = extract_numbers(cand)
    inter = len(o_ent & c_ent)
    ent_rec = inter / len(o_ent) if o_ent else 1.0
    ent_prec = inter / len(c_ent) if c_ent else 0.0
    ent_f1 = (2.0 * ent_rec * ent_prec / (ent_rec + ent_prec)) if (ent_rec + ent_prec) > 0 else 0.0
    ow = max(1, len(orig.split()))
    cw = len(cand.split())
    return {
        "words": cw,
        "word_ratio": round(cw / ow, 4),
        "ent_rec": round(ent_rec, 4),
        "ent_prec": round(ent_prec, 4),
        "ent_f1": round(ent_f1, 4),
        "halluc_nums": len(c_num - o_num),
        "rougel_f1": round(rouge_l_f1(orig, cand), 4),
        "bigram_div": round(bigram_divergence(orig, cand), 4),
        "burst": round(burstiness_cv(cand), 4),
    }


def check_bad_attributions(cand: str, full_orig: str) -> list[str]:
    hits = []
    for label, pat in BAD_ATTRIBUTION_PATTERNS:
        if pat.search(cand) and not pat.search(full_orig):
            hits.append(label)
    return hits


def check_ai_8gram_leaks(cand: str, reference_texts: list[str]) -> list[str]:
    d_toks = tok_list(cand)
    if len(d_toks) < 8:
        return []
    ref_8: set[tuple[str, ...]] = set()
    for ref in reference_texts:
        if not ref:
            continue
        r_toks = tok_list(ref)
        for k in range(max(0, len(r_toks) - 7)):
            ref_8.add(tuple(r_toks[k : k + 8]))
    leaks = []
    for k in range(len(d_toks) - 7):
        ng = tuple(d_toks[k : k + 8])
        if ng in ref_8:
            leaks.append(" ".join(ng))
    return leaks


def annotate_sample_warnings(
    sample: str,
    allowed_entities: set[str],
    full_orig: str = "",
    reference_texts: list[str] | None = None,
) -> list[str]:
    """Flag unverified entities, orphan markers, em-dash overuse, bloated sentences, and 8-gram leaks."""
    warnings: list[str] = []
    s_ents = extract_entities_and_nums(sample)
    novel = sorted(e for e in s_ents if e not in allowed_entities)
    if novel:
        warnings.append(f"NEW ENTITIES/NUMS: {', '.join(novel[:10])}")
    bad_attr = check_bad_attributions(sample, full_orig)
    if bad_attr:
        warnings.append(f"FORBIDDEN ATTRIBUTION: {', '.join(bad_attr)}")
    orphans = [lbl for lbl, pat in ORPHAN_CONTEXT_PATTERNS if pat.search(sample)]
    if orphans:
        warnings.append(f"ORPHAN/META CONTEXT: {', '.join(orphans)}")
    em_cnt = sample.count("—") + len(re.findall(r"\s--\s", sample))
    if em_cnt >= 1:
        warnings.append(f"EM-DASH (x{em_cnt})")
    parens = re.findall(r"\(([^()]+)\)", sample)
    long_parens = [p for p in parens if len(p.split()) > 4]
    if len(parens) >= 2 or long_parens:
        warnings.append(f"PARENS (x{len(parens)}{', long' if long_parens else ''})")
    sents = [x.strip() for x in RE_SENT_SPLIT.split(sample.strip()) if len(x.split()) >= 2]
    max_sw = max((len(x.split()) for x in sents), default=0)
    if max_sw > 32:
        warnings.append(f"LONG SENT ({max_sw}w > 32w)")
    if reference_texts:
        leaks = check_ai_8gram_leaks(sample, reference_texts)
        if leaks:
            warnings.append(f"8GRAM LEAK (x{len(leaks)}): '{leaks[0]}'")
    return warnings


# ----------------------------------------------------------------------
# Per-Paragraph Entity / Must-Preserve Recall Gate (Diacritic-Safe)
# ----------------------------------------------------------------------
def check_must_preserve_recall(
    text: str,
    must_preserve: list[str],
) -> dict[str, Any]:
    """Check what fraction of assigned must_preserve items (key tokens/numbers) appear in text."""
    if not must_preserve:
        return {"recall": 1.0, "matched": 0, "total": 0, "missing": []}

    norm_text = strip_diacritics(text).lower()
    text_toks = set(tok_list(text))
    text_stems = {rough_stem(t) for t in text_toks}
    text_nums = extract_numbers(text)

    matched = 0
    missing: list[str] = []
    for item in must_preserve:
        raw = item.strip()
        if not raw:
            continue
        # Strip negative parenthetical warnings like "(NOT Sony)" or "(NOT 1 kg lighter)"
        clean_item = re.sub(r"\([^)]*\bNOT\b[^)]*\)", "", raw)
        clean_item = re.sub(r",?\s*\bNOT\b.*$", "", clean_item).strip()
        if not clean_item:
            clean_item = raw

        il = strip_diacritics(clean_item).lower()
        # Direct substring hit
        if il in norm_text:
            matched += 1
            continue

        # Check all numbers + distinctive content terms in item
        item_nums = extract_numbers(clean_item)
        item_toks = [
            t for t in tok_list(clean_item)
            if len(t) >= 3 and t not in FUNCTION_WORDS and t not in SKIP_CAPS and not t.isdigit()
        ]
        # Require all distinctive numbers (if <= 3) and >= 55% of key stems
        nums_ok = all(n in text_nums for n in item_nums) if item_nums else True
        if item_toks:
            hit_toks = sum(
                1 for t in item_toks
                if (t in text_toks) or (rough_stem(t) in text_stems) or (t in norm_text)
            )
            tok_ratio = hit_toks / len(item_toks)
            toks_ok = tok_ratio >= 0.55
        else:
            toks_ok = True

        if nums_ok and toks_ok:
            matched += 1
        else:
            missing.append(raw)

    total = matched + len(missing)
    recall = round(matched / max(1, total), 4)
    return {"recall": recall, "matched": matched, "total": total, "missing": missing}


# ----------------------------------------------------------------------
# Fixed Verbatim Snapping & Deterministic Seam Cleaner
# ----------------------------------------------------------------------
def _find_verbatim_snap(source: str, quote: str) -> str | None:
    """Match `quote` inside `source` verbatim or by token sequence, NEVER dropping trailing sentence punctuation."""
    q = quote.strip()
    if not q:
        return None
    # 1. Exact substring match — still include immediately attached sentence-ending punctuation if present!
    idx = source.find(q)
    if idx != -1:
        end_c = idx + len(q)
        if q[-1] not in ".!?;:," and end_c < len(source) and source[end_c] in ".!?":
            # Only grab terminal punctuation when followed by whitespace, quote, or end of string (not decimals like 1.5)
            nxt = source[end_c + 1] if (end_c + 1) < len(source) else ""
            if nxt in ("", " ", "\n", '"', "”", "’", ")"):
                end_c += 1
        return source[idx:end_c]
    # 2. Normalized token-sequence match
    q_toks = tok_list(q)
    if not q_toks:
        return None
    s_spans = tok_spans(source)
    s_toks = [t for t, _, _ in s_spans]
    qn = len(q_toks)
    for i in range(len(s_toks) - qn + 1):
        if s_toks[i : i + qn] == q_toks:
            start_c = s_spans[i][1]
            end_c = s_spans[i + qn - 1][2]
            # Include opening quote/paren if quote started with one
            if start_c > 0 and source[start_c - 1] in '(["“‘' and q[0] in '(["“‘':
                start_c -= 1
            # ALWAYS preserve immediately attached punctuation from source if present
            # (fixes T3v2 bug where fallback snapping silently dropped sentence-ending periods!)
            while end_c < len(source) and source[end_c] in ".,;:!?)”’\"":
                # Keep closing punctuation if either quote ended with punctuation OR it's a closing quote/paren
                # or terminal sentence punctuation (., !, ?)
                ch = source[end_c]
                if ch in ".!?" or (q[-1] in ".,;:!?)”’\""):
                    end_c += 1
                else:
                    break
            return source[start_c:end_c]
    return None


def clean_seam_punctuation(text: str) -> str:
    """Deterministic mechanical seam cleaner (0% AI token contamination)."""
    s = re.sub(r"\s+", " ", text).strip()
    if not s:
        return s

    # 1. Fix punctuation collisions from splice boundaries: ".;" -> ";", ",." -> ".", ".." -> "."
    s = re.sub(r"\.\s*;", ";", s)
    s = re.sub(r",\s*\.", ".", s)
    s = re.sub(r";\s*\.", ".", s)
    s = re.sub(r":\s*\.", ".", s)
    s = re.sub(r"\.{2,}", ".", s)
    s = re.sub(r",\s*,", ",", s)

    # 2. Fix spacing before punctuation: "word ." -> "word."
    s = re.sub(r"\s+([.,;:!?])", r"\1", s)

    # 3. Fix em-dash spacing consistency: "1983 —the" -> "1983—the" or "1983 — the"
    s = re.sub(r"\s+—(?=\S)", "—", s)
    s = re.sub(r"(?<=\S)—\s+", "—", s)

    # 4. Fix comma-splice before capitalized non-proper starter? Leave commas alone unless obvious ". lowercase"
    # Fix lowercase letter immediately after sentence-ending punctuation (". and shoot" -> ". And shoot")
    def _cap_after_sent(m: re.Match[str]) -> str:
        return m.group(1) + m.group(2).upper()

    s = re.sub(r"([.!?]\s+(?:[\"“‘(])?)([a-z])", _cap_after_sent, s)

    # 5. Capitalize very first alphabetic character of paragraph
    m0 = re.match(r'^([\"“‘(]*)([a-z])', s)
    if m0:
        s = m0.group(1) + m0.group(2).upper() + s[m0.end():]

    # 6. Ensure paragraph ends with terminal punctuation
    if s and s[-1] not in '.!?"”’':
        s += "."
    elif s and s[-1] in '"”’' and len(s) >= 2 and s[-2] not in ".!?":
        s = s[:-1] + "." + s[-1]

    return re.sub(r"\s+", " ", s).strip()


def _smart_join(pieces: list[str]) -> str:
    out = ""
    for p in pieces:
        s = p.strip()
        if not s:
            continue
        if not out:
            out = s
        elif s[0] in ".,;:!?)":
            # Avoid colliding with existing trailing punctuation on `out`
            if out[-1] in ".,;:!?" and s[0] in ".,;:!?":
                out = out[:-1] + s
            else:
                out += s
        elif out.endswith(("(", "“", '"')):
            out += s
        else:
            out += " " + s
    return clean_seam_punctuation(out)


def compute_span_copy_rate(
    draft_text: str,
    sample_pool: list[str],
    reference_texts: list[str],
    min_span_words: int = DEFAULT_MIN_SPAN_WORDS,
) -> dict[str, Any]:
    """Greedy contiguous word-span matcher against base-LM sample pool (diacritic-safe)."""
    d_toks = tok_list(draft_text)
    total = len(d_toks)
    if total == 0:
        return {
            "copy_rate": 0.0,
            "covered_words": 0,
            "total_words": 0,
            "uncovered_phrases": [],
            "ai_8gram_leaks": 0,
            "ai_leak_samples": [],
        }
    pool_tok_lists = [tok_list(s) for s in sample_pool if s and s.strip()]
    index: dict[tuple[str, ...], list[tuple[int, int]]] = {}
    for pid, ptoks in enumerate(pool_tok_lists):
        if len(ptoks) < min_span_words:
            continue
        for pos in range(len(ptoks) - min_span_words + 1):
            index.setdefault(tuple(ptoks[pos : pos + min_span_words]), []).append((pid, pos))
    covered = [False] * total
    i = 0
    while i <= total - min_span_words:
        hits = index.get(tuple(d_toks[i : i + min_span_words]))
        if not hits:
            i += 1
            continue
        best_len = min_span_words
        for pid, pos in hits:
            ptoks = pool_tok_lists[pid]
            ext = min_span_words
            while (i + ext < total) and (pos + ext < len(ptoks)) and (d_toks[i + ext] == ptoks[pos + ext]):
                ext += 1
            if ext > best_len:
                best_len = ext
        for j in range(i, i + best_len):
            covered[j] = True
        i += best_len

    covered_words = sum(covered)
    uncov = []
    cur: list[str] = []
    for t, ok in zip(d_toks, covered):
        if not ok:
            cur.append(t)
        elif cur:
            uncov.append(" ".join(cur))
            cur = []
    if cur:
        uncov.append(" ".join(cur))
    leaks = check_ai_8gram_leaks(draft_text, reference_texts)
    return {
        "copy_rate": round(covered_words / total, 4),
        "covered_words": covered_words,
        "total_words": total,
        "uncovered_phrases": uncov[:8],
        "ai_8gram_leaks": len(leaks),
        "ai_leak_samples": leaks[:5],
    }


def resolve_and_verify_segments(
    segments: list[dict[str, Any]],
    sample_pool: list[str],
    reference_texts: list[str],
    full_orig: str = "",
    canonical_terms: list[str] | None = None,
    min_span_words: int = DEFAULT_MIN_SPAN_WORDS,
) -> dict[str, Any]:
    """Deterministically splice verified verbatim base-LM spans + short glue + clean seams."""
    pieces: list[str] = []
    verified_words = 0
    total_words = 0
    bad_spans: list[str] = []
    long_glues: list[str] = []

    for seg in segments:
        if not isinstance(seg, dict):
            continue
        if "from" in seg and "quote" in seg:
            raw_id = str(seg["from"]).strip().upper().lstrip("S")
            quote = str(seg["quote"]).strip()
            try:
                sid = int(raw_id)
            except ValueError:
                bad_spans.append(f"invalid_id:{seg['from']}")
                continue
            if not (0 <= sid < len(sample_pool)):
                bad_spans.append(f"oob_id:S{sid}")
                continue
            snapped = _find_verbatim_snap(sample_pool[sid], quote)
            if snapped is None:
                bad_spans.append(f"non_verbatim@S{sid}:{quote[:50]}")
                continue
            wc = len(tok_list(snapped))
            pieces.append(snapped)
            total_words += wc
            if wc >= min_span_words:
                verified_words += wc
        elif "glue" in seg:
            g = str(seg["glue"]).strip()
            if g:
                gwc = len(tok_list(g))
                if gwc > 6:
                    long_glues.append(f"({gwc}w): {g[:40]}")
                pieces.append(g)
                total_words += gwc

    text = _smart_join(pieces)
    if canonical_terms:
        text = restore_canonical_diacritics(text, canonical_terms)

    seg_copy_rate = round(verified_words / max(1, total_words), 4)
    greedy = compute_span_copy_rate(text, sample_pool, reference_texts, min_span_words=min_span_words)
    copy_rate = max(seg_copy_rate, greedy["copy_rate"]) if not bad_spans else greedy["copy_rate"]
    bad_attrs = check_bad_attributions(text, full_orig)
    return {
        "text": text,
        "copy_rate": round(copy_rate, 4),
        "seg_copy_rate": seg_copy_rate,
        "greedy_copy_rate": greedy["copy_rate"],
        "total_words": len(text.split()),
        "bad_spans": bad_spans[:6],
        "long_glues": long_glues[:4],
        "bad_attributions": bad_attrs,
        "ai_8gram_leaks": greedy["ai_8gram_leaks"],
        "ai_leak_samples": greedy["ai_leak_samples"],
        "uncovered_phrases": greedy["uncovered_phrases"],
    }


# ----------------------------------------------------------------------
# Linguistically Smart Microfix Analyzer
# ----------------------------------------------------------------------
def analyze_microfix_diff(
    orig_para: str,
    edited_para: str,
    *,
    max_pct: float = DEFAULT_MICROFIX_MAX_PCT,
    max_consec_content: int = DEFAULT_MICROFIX_MAX_CONSEC_CONTENT,
) -> dict[str, Any]:
    """Audit a microfix edit: punctuation/caps & morphological tweaks are FREE; enforce <=8% & <=6 consec content words."""
    o_toks = tok_list(orig_para)
    e_toks = tok_list(edited_para)
    total_base = max(1, len(o_toks))

    sm = difflib.SequenceMatcher(None, o_toks, e_toks, autojunk=False)
    charged_words = 0
    morph_free_edits = 0
    max_span_content_words = 0
    violations: list[str] = []
    edit_log: list[str] = []

    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        old_seg = o_toks[i1:i2]
        new_seg = e_toks[j1:j2]

        # Check pure morphological / inflectional equivalence (FREE!)
        if tag == "replace":
            if len(old_seg) == len(new_seg) and all(is_morphological_pair(a, b) for a, b in zip(old_seg, new_seg)):
                morph_free_edits += len(old_seg)
                edit_log.append(f"FREE(morph): '{' '.join(old_seg)}' -> '{' '.join(new_seg)}'")
                continue
            if is_auxiliary_morph_span(old_seg, new_seg):
                morph_free_edits += max(len(old_seg), len(new_seg))
                edit_log.append(f"FREE(tense): '{' '.join(old_seg)}' -> '{' '.join(new_seg)}'")
                continue

        # Count charged words (deletions + insertions/replacements)
        span_charged = max(len(old_seg), len(new_seg))
        # Count consecutive NEW content words introduced in new_seg
        cur_consec = 0
        span_max_consec = 0
        for w in new_seg:
            if w not in FUNCTION_WORDS:
                cur_consec += 1
                span_max_consec = max(span_max_consec, cur_consec)
            else:
                cur_consec = 0

        # For single-word function-word insertion/deletion (e.g. adding "the"), charge 1 word (0 content words)
        charged_words += span_charged
        max_span_content_words = max(max_span_content_words, span_max_consec)
        edit_log.append(f"CHARGED({span_charged}w, consec_content={span_max_consec}): '{' '.join(old_seg)}' -> '{' '.join(new_seg)}'")

        if span_max_consec > max_consec_content:
            violations.append(
                f"Clause rewrite ({span_max_consec} consecutive new content words > {max_consec_content}): '{' '.join(new_seg[:10])}'"
            )

    charged_pct = round(charged_words / total_base, 4)
    if charged_pct > max_pct:
        violations.append(
            f"Edit budget exceeded: {charged_words}/{total_base} words ({charged_pct*100:.1f}% > {max_pct*100:.1f}% cap)"
        )

    return {
        "ok": len(violations) == 0,
        "charged_words": charged_words,
        "total_words": total_base,
        "charged_pct": charged_pct,
        "morph_free_edits": morph_free_edits,
        "max_consec_content": max_span_content_words,
        "violations": violations,
        "edit_log": edit_log[:12],
    }
