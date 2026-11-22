"""MemoryStore — sqlite haystack + semantic search + lexical FTS5 + full session.

Schema expected (see bench/build_haystack.py):
  turns(session_id TEXT, date TEXT, role TEXT, content TEXT)
  turns_vec(id INTEGER PRIMARY KEY, session_id TEXT, embedding BLOB)  -- optional
FTS5 table messages_fts(content) with rowid == turns.rowid is optional but the
[Lex] tool needs it.
"""
from __future__ import annotations

import json
import sqlite3

from . import llm


class MemoryStore:
    def __init__(self, db_path: str, embed: bool = True):
        self.db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        self.embed = embed
        self._has_vec = self.db.execute(
            "SELECT count(*) FROM sqlite_master WHERE name='turns_vec'").fetchone()[0] > 0
        self._has_fts = self.db.execute(
            "SELECT count(*) FROM sqlite_master WHERE name='messages_fts'").fetchone()[0] > 0

    # ── session rendering ────────────────────────────────────────────────
    def session_block(self, session_id: str, max_turns: int = 14,
                      max_chars: int = 400) -> str:
        rows = self.db.execute(
            "SELECT date, role, content FROM turns WHERE session_id=? "
            "ORDER BY rowid LIMIT ?", (session_id, max_turns)).fetchall()
        if not rows:
            return f"SESSION {session_id}: (not found)"
        lines = [f"- {r[1]}: {str(r[2])[:max_chars]}" for r in rows]
        date = rows[0][0]
        return f"SESSION {session_id} ({date}):\n" + "\n".join(lines)

    def full_block(self, session_id: str, max_chars: int = 8000) -> str:
        """[Full] tool: the COMPLETE session — no per-turn truncation."""
        rows = self.db.execute(
            "SELECT date, role, content FROM turns WHERE session_id=? "
            "ORDER BY rowid", (session_id,)).fetchall()
        if not rows:
            return f"SESSION {session_id}: (id not found)"
        body = "\n".join(f"- {r[1]}: {r[2]}" for r in rows)
        if len(body) > max_chars:
            body = body[:max_chars] + "\n...[truncated]"
        return f"SESSION {session_id} ({rows[0][0]}) [FULL]:\n{body}"

    # ── tools ────────────────────────────────────────────────────────────
    def semantic_search(self, query: str, allowed: set[str],
                        have: set[str], k: int = 3) -> list[str]:
        """[Search]: embed the query, rank sessions by min turn distance."""
        if not (self.embed and self._has_vec):
            return []
        qv = llm.embed(query)
        hits: dict[str, float] = {}
        for sid, blob in self.db.execute(
                "SELECT session_id, embedding FROM turns_vec"):
            if sid not in allowed or sid in have:
                continue
            import array
            v = array.array("f")
            v.frombytes(blob)
            d = sum((a - b) ** 2 for a, b in zip(qv, v))  # squared L2
            if sid not in hits or d < hits[sid]:
                hits[sid] = d
        ranked = sorted(hits.items(), key=lambda x: x[1])
        return [s for s, _ in ranked[:k]]

    def lexical_search(self, query: str, allowed: set[str],
                       have: set[str], k: int = 3) -> list[str]:
        """[Lex]: FTS5 — phrase AND first, OR fallback with >=2 term matches."""
        if not self._has_fts:
            return []
        safe = (query or "").replace('"', " ").replace("*", " ").strip()
        toks = [t for t in safe.split() if len(t) > 2][:6]
        if not toks:
            return []
        for q in (" ".join(f'"{t}"' for t in toks),
                  " OR ".join(f'"{t}"' for t in toks)):
            try:
                rows = self.db.execute(
                    "SELECT rowid FROM messages_fts WHERE messages_fts MATCH ? "
                    "LIMIT 300", (q,)).fetchall()
            except sqlite3.OperationalError:
                continue
            found: list[str] = []
            for (rid,) in rows:
                t = self.db.execute(
                    "SELECT session_id FROM turns WHERE rowid=?", (rid,)).fetchone()
                if t and t[0] in allowed and t[0] not in have and t[0] not in found:
                    found.append(t[0])
                    if len(found) >= k:
                        return found
            if found:
                return found
        return []

    def initial_context(self, question: str, allowed: set[str],
                        k: int = 5) -> list[str]:
        """Phase-1 retrieval: top-k sessions for the question (semantic if
        available, else lexical, else the haystack head)."""
        if self.embed and self._has_vec:
            sids = self.semantic_search(question, allowed, set(), k=k)
            if sids:
                return sids
        if self._has_fts:
            sids = self.lexical_search(question, allowed, set(), k=k)
            if sids:
                return sids
        rows = self.db.execute(
            "SELECT DISTINCT session_id FROM turns LIMIT ?", (k,)).fetchall()
        return [r[0] for r in rows if r[0] in allowed]

    def close(self):
        self.db.close()


def render_knowledge(blocks: list[tuple[str, list[str]]]) -> str:
    """blocks = [(query_label, [session_blocks])] — the paper's knowledge view."""
    out = []
    for label, blocks_ in blocks:
        out.append(f"[{label}]")
        out.extend(blocks_)
    return "\n\n".join(out)
