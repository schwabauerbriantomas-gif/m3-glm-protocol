"""Recall methodology — reference implementation of the retrieval half.

This is the memory-SELECTION side that feeds the M3 protocol: a single gate
over the UNION of semantic + lexical hits, a windowed injection, and a
two-phase ladder that escalates only on total miss.

Measured decisions encoded here (see docs/RECALL.md):
- window 3->5 sessions: +9.9 pts recall@contexto (GT-validated)
- medium band 0.55-0.62: ELIMINATED (4% usage vs 19% in the strong band)
- recency-weighting: DISCARDED (63.1 vs 62.8 — no effect)
- ladder trigger = inject-zero only: regression-impossible by construction
"""
from __future__ import annotations

import re

STRONG_SESS = 0.55   # best hit <= this -> inject up to SESS_SLOTS sessions
STRONG_CODE = 0.70   # best code hit <= this -> inject 1
SESS_SLOTS = 5       # window 5 (GT-validated: 53.2 -> 63.1% recall@contexto)
CODE_SLOTS = 1
MAX_CHARS = 2400     # injection budget (~600 tokens); window without budget is a no-op
JSON_PREFIXES = ("{", "[", '"')


def _norm(h):
    """A hit is a (dist, meta, text) tuple; a dict with dist|distance / meta /
    text keys is accepted too and normalized, so every function below sees one
    shape (the gate used to sort dicts by `h[0]` and crash)."""
    if isinstance(h, dict):
        return (h.get("dist", h.get("distance", 0.0)), h.get("meta", ""),
                h.get("text", ""))
    return h


def anti_json(hits):
    """Tool-call JSON of the corpus must never be injected (it can be a large
    share of a code corpus; the filter runs PRE-gate so a JSON top-hit cannot
    consume a scarce slot)."""
    hits = [_norm(h) for h in hits]
    return [h for h in hits if str(h[-1]).lstrip()[:1] not in JSON_PREFIXES]


def bucket_best_gate(sess_hits, code_hits):
    """One gate decision over the union, bucket-best semantics: the threshold
    applies to the BEST hit of each bucket; ranks 2..n ride along ungated
    (they were gated implicitly by ranking under the best)."""
    sess_hits = sorted(anti_json(sess_hits), key=lambda h: h[0])
    code_hits = sorted(anti_json(code_hits), key=lambda h: h[0])
    injected = []
    if sess_hits and sess_hits[0][0] <= STRONG_SESS:
        injected.extend(sess_hits[:SESS_SLOTS])
    if code_hits and code_hits[0][0] <= STRONG_CODE:
        injected.append(code_hits[0])
    return injected


def expand_query(msg: str) -> str | None:
    """Deterministic keyword expansion for the ladder's phase 2: salient
    terms (4+ chars), longest first, alphabetical tiebreak (stable against
    PYTHONHASHSEED — an unstable ORDER here produced 2 context variants for
    the same message)."""
    words = re.findall(r"[a-z0-9_]{4,}", msg.lower())
    if len(words) < 2:
        return None
    return " ".join(sorted(set(words), key=lambda w: (-len(w), w))[:5])


def recall(msg: str, search_fn, sid: str | None = None,
           budget: int = MAX_CHARS) -> dict:
    """Two-phase recall.

    search_fn(text) -> {"sess": [(dist, meta, text)...], "code": [...]}.

    Phase 1: search + gate -> inject. If NOTHING survived the gate, phase 2
    re-queries with the expanded keywords and re-gates. Escalating only on
    total miss makes regressions structurally impossible: phase 2 can only
    fill a zero, never displace a working injection.
    """
    r1 = search_fn(msg)
    injected = bucket_best_gate(r1["sess"], r1["code"])
    arm = 0 if injected else -1
    esc = None
    if not injected:
        esc = expand_query(msg)
        if esc:
            r2 = search_fn(esc)
            injected = bucket_best_gate(r2["sess"], r2["code"])
            arm = 2 if injected else -1
    lines, total = [], 0
    for h in injected[:]:
        text = h[-1] if isinstance(h, tuple) else h.get("text", "")
        line = str(text).replace("\n", " ")[:200]
        if total + len(line) > budget:
            break
        lines.append(line)
        total += len(line)
    return {"context": lines, "arm": arm, "n": len(lines), "esc_query": esc,
            "session_id": (sid or "")[:40]}
