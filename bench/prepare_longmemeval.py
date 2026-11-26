"""Convert the official LongMemEval file into the two files the bench reads.

Input: the official release (xiaowu0162/LongMemEval on Hugging Face, e.g.
longmemeval_s) — a JSON list where every question carries its own haystack:
  question_id, question_type, question, answer, question_date,
  haystack_session_ids[], haystack_dates[], haystack_sessions[][],
  answer_session_ids[]

Output (in out_dir):
  sessions.jsonl   one {"hay_id", "date", "turns": [{"role", "content"}]} per
                   DISTINCT session id. Sessions are shared across questions,
                   so `date` is the one of its first occurrence.
  questions.jsonl  one {"qid", "qtype", "question", "answer", "qdate",
                       "hay_ids", "hay_dates", "ans_ids"} per question.
                   hay_dates is aligned with hay_ids: LongMemEval dates a
                   session PER QUESTION (4,299 session ids carry more than one
                   date across the 500 questions of LongMemEval-S), so the flat
                   date in sessions.jsonl is only a default.

What the official file contains and this converter does with it
(measured on longmemeval_s, 2026-11-26):
  * 1,230 empty sessions (no turn at all — padding)    -> dropped
  * 732 session ids whose text repeats another id's    -> kept, counted as
    duplicates (they are separate sessions in the official haystack)
  * the turns of one id never differ between questions  -> a flat session
    file loses nothing in content
  * every turn also carries a `has_answer` label (which turn holds the
    answer) -> dropped, so that ground truth can never reach a prompt

Question ids ending in `_abs` are LongMemEval's unanswerable ones; the judge
scores them with the official abstention template.

Usage:
  python -m bench.prepare_longmemeval longmemeval_s.json out_dir/
Exit codes: 0 ok, 2 input that is not the official layout.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

Q_KEYS = ("question_id", "question_type", "question", "answer", "question_date",
          "haystack_session_ids", "haystack_dates", "haystack_sessions")


class InputError(Exception):
    """The input is not the official LongMemEval layout."""


def _has_text(turns) -> bool:
    return any(str(t.get("content", "")).strip() for t in turns)


def convert(official: list[dict], out_dir: str) -> dict:
    """Flatten the official file into sessions.jsonl + questions.jsonl."""
    if not isinstance(official, list) or not official or not isinstance(official[0], dict):
        raise InputError("expected a JSON list of question objects (the official "
                         "LongMemEval release, e.g. longmemeval_s)")
    os.makedirs(out_dir, exist_ok=True)
    seen: dict[str, int] = {}
    first_of_content: dict[str, str] = {}
    n_turns = n_empty = n_dupes = 0
    s_path = os.path.join(out_dir, "sessions.jsonl")
    q_path = os.path.join(out_dir, "questions.jsonl")
    with open(s_path, "w", encoding="utf-8") as fs, \
            open(q_path, "w", encoding="utf-8") as fq:
        for i, q in enumerate(official):
            missing = [k for k in Q_KEYS if k not in q]
            if missing:
                raise InputError(f"question #{i}: missing {missing}. Expected the "
                                 "official LongMemEval layout.")
            sids, dates, sess = (q["haystack_session_ids"], q["haystack_dates"],
                                 q["haystack_sessions"])
            if not len(sids) == len(dates) == len(sess):
                raise InputError(
                    f"question {q['question_id']}: haystack_session_ids, "
                    f"haystack_dates and haystack_sessions differ in length "
                    f"({len(sids)}, {len(dates)}, {len(sess)})")
            keep_ids: list[str] = []
            keep_dates: list[str] = []
            for sid, date, turns in zip(sids, dates, sess):
                if not _has_text(turns):
                    n_empty += 1
                    continue
                keep_ids.append(sid)
                keep_dates.append(date)
                if sid in seen:
                    seen[sid] += 1
                    continue
                seen[sid] = 1
                clean = [{"role": t.get("role", ""), "content": t.get("content", "")}
                         for t in turns]
                digest = hashlib.sha1(json.dumps(
                    clean, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
                if digest in first_of_content:
                    n_dupes += 1
                else:
                    first_of_content[digest] = sid
                fs.write(json.dumps({"hay_id": sid, "date": date, "turns": clean},
                                    ensure_ascii=False) + "\n")
                n_turns += len(clean)
            fq.write(json.dumps(
                {"qid": q["question_id"], "qtype": q["question_type"],
                 "question": q["question"], "answer": q["answer"],
                 "qdate": q["question_date"], "hay_ids": keep_ids,
                 "hay_dates": keep_dates,
                 "ans_ids": q.get("answer_session_ids") or []},
                ensure_ascii=False) + "\n")
    dropped = [sid for q in official for sid in (q.get("answer_session_ids") or [])
               if sid not in seen]
    return {"questions": len(official), "sessions": len(seen), "turns": n_turns,
            "shared": sum(c - 1 for c in seen.values()),
            "duplicates": n_dupes, "empty": n_empty,
            "answer_ids_dropped": len(dropped),
            "unanswerable": sum("_abs" in str(q["question_id"]) for q in official)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Convert the official LongMemEval file into sessions.jsonl "
                    "and questions.jsonl.")
    ap.add_argument("official", help="official release, e.g. longmemeval_s.json")
    ap.add_argument("out_dir", help="output directory (created if missing)")
    args = ap.parse_args(argv)
    try:
        with open(args.official, encoding="utf-8") as f:
            official = json.load(f)
        s = convert(official, args.out_dir)
    except InputError as e:
        print(f"[prepare] INPUT ERROR: {e}", file=sys.stderr)
        return 2
    except (OSError, ValueError) as e:
        print(f"[prepare] INPUT ERROR: {args.official}: {e}", file=sys.stderr)
        return 2
    print(f"[prepare] {s['questions']} questions ({s['unanswerable']} unanswerable) | "
          f"{s['sessions']} sessions ({s['shared']} shared occurrences, "
          f"{s['duplicates']} duplicates of another id's turns, {s['empty']} empty "
          f"dropped) | {s['turns']} turns | answer ids dropped: "
          f"{s['answer_ids_dropped']} -> {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
