"""Build a haystack sqlite from a LongMemEval-style session JSON.

Input: list of sessions [{"session_id": ..., "hay": [...] } ] where each hay
turn has {role, content} and an optional date; or the raw LongMemEval-S
`session взаимодейств` dumps — see README for the exact preprocessing.

Output: haystack.db with turns(session_id, date, role, content) + FTS5 +
optional turns_vec (embeddings, if EMBED_URL is set).
"""
from __future__ import annotations

import array
import json
import sqlite3
import sys

from protocol import llm


def build(src_json: str, out_db: str, embed: bool = True):
    with open(src_json) as f:
        sessions = json.load(f)
    db = sqlite3.connect(out_db)
    db.execute("CREATE TABLE turns (session_id TEXT, date TEXT, role TEXT, "
               "content TEXT)")
    db.execute("CREATE TABLE turns_vec (session_id TEXT PRIMARY KEY, "
               "embedding BLOB)")
    db.execute("CREATE VIRTUAL TABLE messages_fts USING fts5(content)")
    n = 0
    for s in sessions:
        sid = s.get("session_id") or s.get("sess_id") or ""
        for t in s.get("hay", []):
            db.execute("INSERT INTO turns VALUES (?,?,?,?)",
                       (sid, t.get("date", ""), t.get("role", ""),
                        t.get("content", "")))
            db.execute("INSERT INTO messages_fts (content) VALUES (?)",
                       (t.get("content", ""),))
            n += 1
    db.commit()
    if embed:
        sids = [r[0] for r in db.execute("SELECT DISTINCT session_id FROM turns")]
        for i, sid in enumerate(sids):
            text = "\n".join(
                r[0] for r in db.execute(
                    "SELECT content FROM turns WHERE session_id=? ORDER BY rowid",
                    (sid,)))
            v = array.array("f", llm.embed(text[:8000]))
            db.execute("INSERT OR REPLACE INTO turns_vec VALUES (?,?)",
                       (sid, v.tobytes()))
            if (i + 1) % 50 == 0:
                db.commit()
                print(f"[haystack] embedded {i+1}/{len(sids)} sessions")
    db.commit()
    db.close()
    print(f"[haystack] {n} turns -> {out_db}")


if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2],
          embed="--no-embed" not in sys.argv)
