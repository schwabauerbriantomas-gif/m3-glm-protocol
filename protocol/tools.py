"""MemoryStore — sqlite haystack + semantic search + lexical FTS5 + full session.

Schema (built by bench/build_haystack.py):
  turns(id INTEGER PRIMARY KEY, session_id TEXT, date TEXT, role TEXT, content TEXT)
  turns_vec(session_id TEXT PRIMARY KEY, embedding BLOB)  -- optional, one per session
  messages_fts(content)                                   -- optional, rowid == turns.id
The [Search] tool needs turns_vec and the [Lex] tool needs messages_fts; with
neither, phase 1 falls back to the most recent allowed sessions.
"""
from __future__ import annotations

import array
import math
import re
import sqlite3

from . import llm
from .config import cfg

STOPWORDS = frozenset(
    ["the", "and", "for", "are", "but", "not", "you", "your", "with", "that", "this", "have", "has", "had", "was", "were", "will", "would", "from", "they", "them", "their", "there", "here", "what", "when", "where", "which", "who", "whom", "why", "how", "does", "did", "about", "into", "over", "under", "then", "than", "also", "just", "only", "some", "any", "each", "other", "more", "most", "can", "could", "should", "shall", "may", "might", "must", "been", "being", "myself", "yourself", "himself", "herself", "itself", "ourselves", "themselves"])
_TOKEN = re.compile(r"[A-Za-z0-9_']+")
_SQL_CHUNK = 500  # host parameters per statement, kept well under SQLite's limit


def _chunks(seq, n: int = _SQL_CHUNK):
    seq = list(seq)
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


def _tokens(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text or "")
            if len(t) > 2 and t.lower() not in STOPWORDS]


class MemoryStore:
    def __init__(self, db_path: str, embed: bool = True):
        self.db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        self.embed = embed
        self._has_vec = self._has_rows("turns_vec")
        self._has_fts = self._has_rows("messages_fts")

    def _has_table(self, name: str) -> bool:
        return bool(self.db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
            (name,)).fetchone())

    def _has_rows(self, name: str) -> bool:
        return self._has_table(name) and self.db.execute(
            f"SELECT 1 FROM {name} LIMIT 1").fetchone() is not None

    # ── session rendering ────────────────────────────────────────────────
    def session_block(self, session_id: str, max_turns: int = 14,
                      max_chars: int = 400, date: str | None = None) -> str:
        """A session as the protocol sees it: its FIRST max_turns turns, each
        cut at max_chars (the cut is marked with …). Longer sessions say so
        and point at the [Full] tool. A per-question `date` overrides the
        session's own (LongMemEval dates a session per question)."""
        rows = self.db.execute(
            "SELECT date, role, content FROM turns WHERE session_id=? "
            "ORDER BY id LIMIT ?", (session_id, max_turns)).fetchall()
        if not rows:
            return f"SESSION {session_id}: (not found)"
        lines = []
        for _, role, content in rows:
            text = str(content)
            if len(text) > max_chars:
                text = text[:max(max_chars - 1, 1)] + "…"
            lines.append(f"- {role}: {text}")
        total = self.db.execute("SELECT count(*) FROM turns WHERE session_id=?",
                                (session_id,)).fetchone()[0]
        tail = ""
        if total > len(rows):
            tail = (f"\n... ({total - len(rows)} more turns not shown — "
                    "use [Full] for the complete session)")
        return (f"SESSION {session_id} ({date or rows[0][0]}):\n"
                + "\n".join(lines) + tail)

    def full_block(self, session_id: str, max_chars: int | None = None,
                   date: str | None = None) -> str:
        """[Full] tool: the COMPLETE session — every turn, no per-turn cut —
        hard-capped at M3_FULL_MAX_CHARS to protect the context budget."""
        cap = cfg()["full_max_chars"] if max_chars is None else max_chars
        rows = self.db.execute(
            "SELECT date, role, content FROM turns WHERE session_id=? "
            "ORDER BY id", (session_id,)).fetchall()
        if not rows:
            return f"SESSION {session_id}: (id not found)"
        body = "\n".join(f"- {r[1]}: {r[2]}" for r in rows)
        if len(body) > cap:
            body = body[:cap] + f"\n...[truncated: {len(body) - cap} chars not shown]"
        return f"SESSION {session_id} ({date or rows[0][0]}) [FULL]:\n{body}"

    # ── tools ────────────────────────────────────────────────────────────
    def semantic_search(self, query: str, allowed, have, k: int = 3) -> list[str]:
        """[Search]: embed the query, rank the candidate sessions by squared
        L2 distance. Only sessions in `allowed`, never those in `have`."""
        cands = [s for s in dict.fromkeys(allowed) if s not in have]
        if not cands or not (self.embed and self._has_vec):
            return []
        qv = llm.embed([query])[0]
        best: dict[str, float] = {}
        for chunk in _chunks(cands):
            marks = ",".join("?" * len(chunk))
            for sid, blob in self.db.execute(
                    f"SELECT session_id, embedding FROM turns_vec "
                    f"WHERE session_id IN ({marks})", chunk):
                d = math.dist(qv, array.array("f", blob)) ** 2
                if sid not in best or d < best[sid]:
                    best[sid] = d
        return [s for s, _ in sorted(best.items(), key=lambda kv: kv[1])[:k]]

    def lexical_search(self, query: str, allowed, have, k: int = 3) -> list[str]:
        """[Lex]: FTS5 over the turn text — sessions holding ALL the words first,
        then sessions holding ANY of them, bm25-ranked. Only sessions in
        `allowed`."""
        if not self._has_fts:
            return []
        toks = _tokens(query)[:8]
        cands = [s for s in dict.fromkeys(allowed) if s not in have]
        if not toks or not cands:
            return []
        found: list[str] = []
        for expr in (" ".join(f'"{t}"' for t in toks),
                     " OR ".join(f'"{t}"' for t in toks)):
            hits: list[tuple[float, str]] = []
            for chunk in _chunks(cands):
                marks = ",".join("?" * len(chunk))
                try:
                    rows = self.db.execute(
                        "SELECT t.session_id, messages_fts.rank FROM messages_fts "
                        "JOIN turns t ON t.id = messages_fts.rowid "
                        f"WHERE messages_fts MATCH ? AND t.session_id IN ({marks}) "
                        "ORDER BY messages_fts.rank LIMIT 200",
                        (expr, *chunk)).fetchall()
                except sqlite3.OperationalError:
                    continue
                hits.extend((rank, sid) for sid, rank in rows)
            for _, sid in sorted(hits):
                if sid not in found:
                    found.append(sid)
                    if len(found) >= k:
                        return found
            if found:
                return found
        return found

    def initial_context(self, question: str, allowed, k: int = 5) -> list[str]:
        """Phase-1 retrieval: up to k sessions for the question — semantic if
        the haystack has vectors, else lexical, else the most recent of the
        allowed sessions. Every id returned is in `allowed`."""
        allowed = list(dict.fromkeys(allowed))
        if self.embed and self._has_vec:
            sids = self.semantic_search(question, allowed, set(), k=k)
            if sids:
                return sids
        if self._has_fts:
            sids = self.lexical_search(question, allowed, set(), k=k)
            if sids:
                return sids
        out: list[str] = []
        for chunk in _chunks(allowed):
            marks = ",".join("?" * len(chunk))
            out.extend(r[0] for r in self.db.execute(
                "SELECT session_id FROM turns WHERE session_id IN "
                f"({marks}) GROUP BY session_id ORDER BY max(date) DESC LIMIT ?",
                (*chunk, k)))
        return out[:k]

    def all_sessions(self) -> set[str]:
        return {r[0] for r in self.db.execute("SELECT DISTINCT session_id FROM turns")}

    def close(self) -> None:
        self.db.close()


def render_knowledge(blocks: list[tuple[str, list[str]]]) -> str:
    """blocks = [(label, [session_blocks])] — what the model sees as Knowledge."""
    out: list[str] = []
    for label, session_blocks in blocks:
        out.append(f"[{label}]")
        out.extend(session_blocks)
    return "\n\n".join(out)
