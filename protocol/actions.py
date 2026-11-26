"""Action parser — the LAST action marker wins (tolerates reasoning before it)."""
from __future__ import annotations

import re

MARKS = ["[ANSWER]", "[SEARCH]", "[LEX]", "[FULL]"]
ACT = {"[ANSWER]": "answer", "[SEARCH]": "search", "[LEX]": "lex", "[FULL]": "full"}
_MARKER = re.compile(r"\[(ANSWER|SEARCH|LEX|FULL)\]", re.IGNORECASE)
_PREFIXES = ("content:", "answer:")


def _strip_prefix(s: str) -> str:
    s = s.strip()
    while True:
        low = s.lower()
        hit = next((p for p in _PREFIXES if low.startswith(p)), None)
        if not hit:
            return s
        s = s[len(hit):].strip()


def parse_action(text: str | None) -> tuple[str | None, str]:
    """Returns (action, content). action is one of answer/search/lex/full,
    or None if no marker was found (the caller decides the fallback)."""
    t = text or ""
    last = None
    for m in _MARKER.finditer(t):
        last = m
    if last is None:
        return None, ""
    return ACT["[" + last.group(1).upper() + "]"], _strip_prefix(t[last.end():])


def clean_answer(final: str | None) -> str:
    """Strip a residual [ANSWER] / Content: / Answer: prefix from a final answer."""
    final = final or ""
    last = None
    for m in _MARKER.finditer(final):
        if m.group(1).upper() == "ANSWER":
            last = m
    if last is not None:
        final = final[last.end():]
    return _strip_prefix(final)
