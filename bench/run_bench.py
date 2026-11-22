"""Run the protocol over a question set.

Questions JSONL: {"qid", "question", "qdate", "answer", "qtype",
                  "hay_ids": [session_id...]}   (the question's haystack)
Results JSONL: one row per question with the phase, rounds, queries, answer.
"""
from __future__ import annotations

import json
import sys
import time

sys.path.insert(0, ".")
from protocol import agent, judge, tools


def main(haystack_db: str, questions_jsonl: str, out_jsonl: str,
         judge_enabled: bool = True):
    store = tools.MemoryStore(haystack_db)
    with open(questions_jsonl) as f:
        qs = [json.loads(l) for l in f if l.strip()]
    done = set()
    try:
        with open(out_jsonl) as f:
            done = {json.loads(l)["qid"] for l in f if l.strip()}
    except FileNotFoundError:
        pass
    correct = total = 0
    t0 = time.time()
    with open(out_jsonl, "a") as out:
        for i, q in enumerate(qs):
            if q["qid"] in done:
                continue
            try:
                r = agent.answer(store, q, allowed=set(q.get("hay_ids") or []),
                                 ladder=True)
                ok = judge.judge(q, r["answer"]) if judge_enabled else None
                correct += int(bool(ok))
                total += int(ok is not None)
                row = {"qid": q["qid"], **{k: r[k] for k in
                                           ("answer", "phase", "rounds", "queries")},
                       "correct": ok}
            except Exception as e:  # noqa: BLE001 — per-question guard: one bad prompt never kills the run
                print(f"[bench] {q['qid']}: ERROR {type(e).__name__}: {str(e)[:160]}",
                      flush=True)
                row = {"qid": q["qid"], "answer": "", "phase": 0, "rounds": 0,
                       "queries": [], "correct": False,
                       "error": f"{type(e).__name__}: {str(e)[:200]}"}
            out.write(json.dumps(row) + "\n")
            out.flush()
            if (i + 1) % 10 == 0:
                el = time.time() - t0
                print(f"[bench] {i+1}/{len(qs)} | correct {correct}/{total} | "
                      f"{el:.0f}s ({el/(i+1):.1f}s/q)", flush=True)
    if total:
        print(f"[bench] FINAL: {correct}/{total} = {correct/total*100:.1f}%")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3],
         judge_enabled="--no-judge" not in sys.argv)
