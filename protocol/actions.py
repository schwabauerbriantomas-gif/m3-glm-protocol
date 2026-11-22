"""Action parser — last action marker wins (tolerates reasoning before it)."""
from __future__ import annotations

MARKS = ["[ANSWER]", "[SEARCH]", "[LEX]", "[FULL]"]
ACT = {"[ANSWER]": "answer", "[SEARCH]": "search", "[LEX]": "lex", "[FULL]": "full"}


def parse_action(text: str | None) -> tuple[str | None, str]:
    """Returns (action, content). action is one of answer/search/lex/full,
    or None if no marker was found (caller decides the fallback)."""
    t = text or ""
    up = t.upper()
    pos = [(up.find(m), m) for m in MARKS if up.find(m) >= 0]
    if not pos:
        return None, ""
    p, m = max(pos)
    rest = t[p + len(m):].strip()
    if rest.lower().startswith("content:"):
        rest = rest[len("content:"):].strip()
    return ACT[m], rest


def clean_answer(final: str) -> str:
    """Strip residual [ANSWER]/Content: prefixes from a final answer."""
    up = (final or "").upper()
    if "[ANSWER]" in up:
        final = final[up.index("[ANSWER]") + len("[ANSWER]"):].strip()
    if final.lower().startswith("content:"):
        final = final[len("content:"):].strip()
    return final
