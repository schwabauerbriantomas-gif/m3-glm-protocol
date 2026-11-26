"""Build the haystack sqlite from a sessions file.

Accepted inputs (each record is inspected, so a file can even mix them):
  * the derived schema, one JSON object per line — what
    bench/prepare_longmemeval.py writes:
        {"hay_id": "...", "date": "...",
         "turns": [{"role": "user", "content": "..."}, ...]}
  * a JSON list in the legacy layout:
        [{"session_id": "...", "hay": [{"role": ..., "content": ..., "date": ...}]}]

Output:
  turns(id INTEGER PRIMARY KEY, session_id, date, role, content)
  messages_fts(content)             rowid == turns.id  — powers the [Lex] tool
  turns_vec(session_id, embedding)  one float32 blob per session — powers the
                                    [Search] tool; skipped with --no-embed

A session is embedded as ONE document: its turns joined by newlines, first
8000 chars, with no query prompt (EmbeddingGemma is used asymmetrically — the
Retrieval-query prompt belongs on the question side only).

Embed batch: 8. A text is up to ~2,000 tokens (EmbeddingGemma's window), so
the eager path of a local server costs roughly 0.45 GB of GPU memory per text.
Measured on a 24 GB RTX 3090, 2026-11-26: 8 texts/batch = 47 ms per text at
4.7 GB and 16 = 45 ms at 7.1 GB — but over thousands of differently shaped
batches the allocator's fragmentation grew past 18 GB and the server hit an
OOM at 16; 64 exhausted the card at once.

Usage:
  python -m bench.build_haystack sessions.jsonl haystack.db [--no-embed]
                                               [--embed-batch N]
Exit codes: 0 ok, 2 input that produced no turn / embeddings asked but not
configured.
"""
from __future__ import annotations

import argparse
import array
import json
import os
import sqlite3
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from protocol import llm

SESSION_TEXT_CHARS = 8000


class InputError(Exception):
    """The input did not look like sessions at all."""


def _records(path: str):
    """Yield dicts from a JSONL file or a JSON list."""
    with open(path, encoding="utf-8") as f:
        head = f.read(1)
        f.seek(0)
        if head == "[":
            yield from json.load(f)
            return
        for line in f:
            if line.strip():
                yield json.loads(line)


def parse_session(rec: dict) -> tuple[str, list[tuple[str, str, str]]] | None:
    """Normalize one record to (session_id, [(date, role, content)]) or None
    when it matches neither schema."""
    if not isinstance(rec, dict):
        return None
    if "turns" in rec and rec.get("hay_id"):
        date = str(rec.get("date") or "")
        turns = [(date, str(t.get("role") or ""), str(t.get("content") or ""))
                 for t in rec["turns"] if isinstance(t, dict)]
        return str(rec["hay_id"]), turns
    if "hay" in rec and rec.get("session_id"):
        turns = [(str(t.get("date") or ""), str(t.get("role") or ""),
                  str(t.get("content") or ""))
                 for t in rec["hay"] if isinstance(t, dict)]
        return str(rec["session_id"]), turns
    return None


def _embed_into(db: sqlite3.Connection, texts: list[tuple[str, str]],
                batch: int) -> int:
    db.execute("CREATE TABLE turns_vec (session_id TEXT PRIMARY KEY, "
               "embedding BLOB)")
    dims, t0 = 0, time.monotonic()
    for i in range(0, len(texts), batch):
        chunk = texts[i:i + batch]
        vecs = llm.embed([t for _, t in chunk], prompt_name=None)
        dims = len(vecs[0])
        db.executemany(
            "INSERT OR REPLACE INTO turns_vec VALUES (?,?)",
            [(sid, array.array("f", v).tobytes())
             for (sid, _), v in zip(chunk, vecs)])
        done = min(i + batch, len(texts))
        if (i // batch) % 20 == 0 or done == len(texts):
            db.commit()
            print(f"[haystack] embedded {done}/{len(texts)} sessions "
                  f"({time.monotonic() - t0:.0f}s)", flush=True)
    db.commit()
    return dims


def build(src: str, out_db: str, embed: bool = True, batch: int = 8) -> dict:
    if embed and not llm.cfg()["embed_url"]:
        raise InputError(
            "EMBED_URL is not set. Point it at an OpenAI-compatible embeddings "
            "endpoint (the protocol's main tool is semantic search) or pass "
            "--no-embed for a lexical-only haystack.")
    summary = {"sessions": 0, "turns": 0, "duplicates": 0, "unparsed": 0,
               "vectors": 0, "dims": 0, "seconds": 0.0}
    bad_keys: list[str] = []
    t0 = time.monotonic()
    if os.path.exists(out_db):
        os.remove(out_db)
    db = sqlite3.connect(out_db)
    db.execute("PRAGMA journal_mode = OFF")
    db.execute("PRAGMA synchronous = OFF")
    db.execute("CREATE TABLE turns (id INTEGER PRIMARY KEY, session_id TEXT, "
               "date TEXT, role TEXT, content TEXT)")
    db.execute("CREATE VIRTUAL TABLE messages_fts USING fts5(content)")
    seen: set[str] = set()
    texts: list[tuple[str, str]] = []
    n = 0
    for rec in _records(src):
        parsed = parse_session(rec)
        if parsed is None:
            summary["unparsed"] += 1
            if isinstance(rec, dict) and len(bad_keys) < 3:
                bad_keys.append(",".join(sorted(rec)[:8]))
            continue
        sid, turns = parsed
        if sid in seen:
            summary["duplicates"] += 1
            continue
        seen.add(sid)
        if not turns:
            continue
        first = db.execute("SELECT COALESCE(max(id), 0) + 1 FROM turns").fetchone()[0]
        db.executemany(
            "INSERT INTO turns (session_id, date, role, content) VALUES (?,?,?,?)",
            [(sid, d, role, content) for d, role, content in turns])
        # the FTS rowid mirrors turns.id, so a match maps back to its session
        db.execute("INSERT INTO messages_fts (rowid, content) "
                   "SELECT id, content FROM turns WHERE id >= ?", (first,))
        n += len(turns)
        summary["sessions"] += 1
        if embed:
            texts.append((sid, "\n".join(t[2] for t in turns)[:SESSION_TEXT_CHARS]))
        if summary["sessions"] % 1000 == 0:
            db.commit()
            print(f"[haystack] {summary['sessions']} sessions / {n} turns",
                  flush=True)
    db.commit()
    summary["turns"] = n
    if n == 0:
        db.close()
        os.remove(out_db)
        derived = '{"hay_id", "date", "turns"}'
        legacy = '[{"session_id", "hay"}]'
        raise InputError(
            f"{src} yielded no turn. Accepted records: {derived} as JSONL (the "
            f"output of bench/prepare_longmemeval.py) or a JSON list of {legacy}. "
            + (f"Keys of the first unrecognized records: {bad_keys}."
               if bad_keys else "The file is empty."))
    db.execute("CREATE INDEX turns_session ON turns(session_id)")
    db.commit()
    if embed:
        summary["dims"] = _embed_into(db, texts, batch)
        summary["vectors"] = len(texts)
    summary["seconds"] = round(time.monotonic() - t0, 1)
    db.close()
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Build the haystack sqlite from a sessions file.")
    ap.add_argument("sessions",
                    help="sessions .jsonl (derived schema) or .json (legacy list)")
    ap.add_argument("out_db", help="output sqlite path (overwritten)")
    ap.add_argument("--no-embed", action="store_true",
                    help="skip the vector index: lexical-only haystack")
    ap.add_argument("--embed-batch", type=int, default=8,
                    help="texts per embeddings request (default 8; ~0.45 GB "
                         "of GPU memory each on the server)")
    args = ap.parse_args(argv)
    try:
        s = build(args.sessions, args.out_db, embed=not args.no_embed,
                  batch=max(1, args.embed_batch))
    except InputError as e:
        print(f"[haystack] INPUT ERROR: {e}", file=sys.stderr)
        return 2
    vec = (f", {s['vectors']} vectors ({s['dims']}d)" if s["vectors"]
           else ", no vector index")
    print(f"[haystack] {s['sessions']} sessions, {s['turns']} turns{vec} -> "
          f"{args.out_db} ({os.path.getsize(args.out_db) / 1e6:.0f} MB, "
          f"{s['seconds']} s)")
    for key in ("duplicates", "unparsed"):
        if s[key]:
            print(f"[haystack] note: {s[key]} {key} records skipped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
