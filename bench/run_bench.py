"""Run the protocol over a question set and score it.

Questions JSONL — one object per line (what bench/prepare_longmemeval.py writes):
  {"qid": ..., "question": ..., "qdate": ..., "answer": ..., "qtype": ...,
   "hay_ids": [session ids the question may use],
   "hay_dates": [date of each of those sessions, aligned with hay_ids — optional],
   "ans_ids": [answer sessions]}

Results JSONL — one row per question: the dict returned by protocol.agent.answer
plus the verdict (`correct`) and the cost (tokens, calls, latency). A question
that failed carries an `error` field instead and is retried on the next run.

Usage:
  python -m bench.run_bench haystack.db questions.jsonl results.jsonl \
      [--tools ladder|always|off] [--judge official|generic|none] [--workers N] \
      [--limit N --seed S] [--summary summary.json] [--per-question rows.csv]

Rules the first published version broke silently:
  * a question that errored is retried, reported in the FINAL line, and never
    counted as judged;
  * the FINAL line separates judged, correct and errors, and adds an
    intention-to-treat figure over every question;
  * the exit code is 1 while any question is still in error, 2 on bad input;
  * resuming a results file written under a different configuration is refused.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from protocol import agent, judge, llm, tools

REQUIRED = ("qid", "question")
HINT = ('expected one JSON object per line with "qid" and "question" (plus '
        '"qdate", "answer", "qtype", "hay_ids") — the output of '
        "python -m bench.prepare_longmemeval; the official LongMemEval file "
        "is not accepted as is")
CSV_FIELDS = ["qid", "qtype", "phase", "rounds", "escalated", "new_sessions",
              "correct", "phase1_correct", "prompt_tokens", "completion_tokens",
              "calls", "latency_s"]


class BenchError(Exception):
    """Bad input: the run cannot start."""


def _pct(num: int, den: int) -> float | None:
    return round(100.0 * num / den, 1) if den else None


def _p90(xs: list) -> float | None:
    if not xs:
        return None
    return sorted(xs)[min(len(xs) - 1, round(0.9 * (len(xs) - 1)))]


def load_questions(path: str) -> list[dict]:
    qs = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                q = json.loads(line)
                missing = [k for k in REQUIRED if k not in q]
            except ValueError as e:
                raise BenchError(f"{path}:{i}: not JSON ({e})") from e
            if not isinstance(q, dict) or missing:
                extra = ""
                if isinstance(q, dict) and "question_id" in q and "haystack_sessions" in q:
                    extra = (" — this looks like the official LongMemEval file; "
                             "run python -m bench.prepare_longmemeval on it first")
                raise BenchError(f"{path}:{i}: missing {missing}. {HINT}{extra}")
            qs.append(q)
    if not qs:
        raise BenchError(f"{path}: no question found")
    return qs


def code_hash() -> str:
    """Short digest of the protocol + bench sources: a results file is only
    resumable with the very code that produced it, and every summary records
    which code that was."""
    h = hashlib.sha256()
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for sub in ("protocol", "bench"):
        d = os.path.join(root, sub)
        for name in sorted(os.listdir(d)):
            if name.endswith(".py"):
                h.update(name.encode())
                with open(os.path.join(d, name), "rb") as f:
                    h.update(f.read())
    return h.hexdigest()[:12]


def fingerprint(args) -> dict:
    """Everything that changes the answer or the verdict."""
    c = llm.cfg()
    return {"model": c["model"], "thinking": c["thinking"],
            "temperature": c["temperature"], "tools": args.tools,
            "judge": args.judge, "judge_model": c["judge_model"] or c["model"],
            "max_rounds": c["max_rounds"], "initial_k": c["initial_k"],
            "block": [c["block_max_turns"], c["block_max_chars"]],
            "max_prompt_chars": c["max_prompt_chars"],
            "ladder_policy": c["ladder_policy"],
            "embed_model": c["embed_model"], "code": code_hash()}


def _dedupe(rows: list[dict]) -> list[dict]:
    out: dict = {}
    for r in rows:
        out[r.get("qid")] = r
    return list(out.values())


def load_state(out_path: str, fp: dict) -> list[dict]:
    """Rows of a previous run that can be reused: same configuration, no error."""
    meta_path = out_path + ".meta.json"
    rows: list[dict] = []
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as f:
            rows = [json.loads(ln) for ln in f if ln.strip()]
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            old = json.load(f).get("fingerprint") or {}
        diffs = [k for k in fp if old.get(k) != fp[k]]
        if diffs:
            raise BenchError(
                f"{out_path} was produced under a different configuration "
                f"({', '.join(diffs)}) — use another output file")
    kept = [r for r in _dedupe(rows) if "error" not in r]
    with open(out_path + ".tmp", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in kept)
    os.replace(out_path + ".tmp", out_path)
    return kept


def _task(store_path: str, q: dict, args) -> dict:
    base = {"qid": q["qid"], "qtype": q.get("qtype", "")}
    t0 = time.monotonic()
    store = None
    try:
        store = tools.MemoryStore(store_path)
        llm.reset_usage()
        r = agent.answer(store, q, allowed=set(q.get("hay_ids") or []),
                         ladder=args.tools != "off",
                         force_tools=args.tools == "always",
                         dates=dict(zip(q.get("hay_ids") or [],
                                        q.get("hay_dates") or [])) or None)
    except Exception as e:  # noqa: BLE001 — one bad question never kills the run
        if store is not None:
            store.close()
        return {**base, "error": f"{type(e).__name__}: {str(e)[:240]}"}
    row = {**base, **r}
    if args.judge != "none":
        try:
            row["correct"] = judge.judge(q, r["answer"], style=args.judge)
            if r.get("escalated") and "phase1_answer" in r:
                row["phase1_correct"] = judge.judge(
                    q, r["phase1_answer"], style=args.judge)
        except Exception as e:  # noqa: BLE001 — the answer stays in the row
            row["error"] = f"{type(e).__name__}: {str(e)[:240]}"
    row.update(llm.take_usage())
    store.close()
    row["latency_s"] = round(time.monotonic() - t0, 2)
    return row


def summarize(judged: list[dict], errors: list[dict], qs: list[dict],
              args) -> dict:
    by_qid = {q["qid"]: q for q in qs}
    by_type: dict[str, list[int]] = {}
    for r in judged:
        acc = by_type.setdefault(r.get("qtype") or "?", [0, 0])
        acc[1] += 1
        acc[0] += int(bool(r.get("correct")))
    esc = [r for r in judged if r.get("escalated")]
    with_p1 = [r for r in esc if r.get("phase1_correct") is not None]
    rescues = sum(1 for r in with_p1 if r["correct"] and not r["phase1_correct"])
    regressions = sum(1 for r in with_p1
                      if not r["correct"] and r["phase1_correct"])
    phase1_correct = sum(1 for r in judged
                         if not r.get("escalated") and r.get("correct"))
    phase1_n = sum(1 for r in judged if not r.get("escalated"))
    p1_c = sum(1 for r in with_p1 if r["phase1_correct"])
    recall_hit = recall_n = 0
    for r in judged:
        ans = set(by_qid.get(r["qid"], {}).get("ans_ids") or [])
        if ans:
            recall_n += 1
            recall_hit += bool(ans & set(r.get("retrieved") or []))
    pt = [r["prompt_tokens"] for r in judged if "prompt_tokens" in r]
    ct = [r["completion_tokens"] for r in judged if "completion_tokens" in r]
    calls = [r["calls"] for r in judged if "calls" in r]
    lat = [r["latency_s"] for r in judged if "latency_s" in r]
    rounds = [r["rounds"] for r in esc]
    scored = args.judge != "none"
    n_correct = sum(1 for r in judged if r.get("correct")) if scored else None
    # what M3_LADDER_POLICY=keep-refusal would score on this same run: where
    # phase 2 neither found a new session nor got a model answer, the final
    # text was a forced guess and the phase-1 answer was already judged — swap
    # the two verdicts instead of running everything again
    swap = [r for r in with_p1 if r.get("refusal") and not r.get("model_answered")
            and r.get("new_sessions") == 0]
    swap_delta = (sum(int(bool(r["phase1_correct"])) - int(bool(r["correct"]))
                      for r in swap) if scored else 0)
    keep_refusal_accuracy = (None if n_correct is None
                             else _pct(n_correct + swap_delta, len(judged)))
    return {
        "config": fingerprint(args),
        "questions": len(judged) + len(errors),
        "judged": len(judged),
        "errors": len(errors),
        "error_ids": [r["qid"] for r in errors],
        "correct": n_correct,
        "accuracy": _pct(n_correct, len(judged)) if scored else None,
        "accuracy_itt": _pct(n_correct, len(judged) + len(errors)) if scored else None,
        "keep_refusal": {
            "questions": len(swap), "delta": swap_delta,
            "accuracy": keep_refusal_accuracy},
        "by_qtype": {t: {"correct": v[0], "n": v[1], "accuracy": _pct(v[0], v[1])}
                     for t, v in sorted(by_type.items())},
        "phase2": {"n": len(esc), "rescues": rescues, "regressions": regressions,
                   "phase1_judged": len(with_p1),
                   "rounds_median": statistics.median(rounds) if rounds else None},
        "phase1_only": {"correct": phase1_correct + p1_c, "n": phase1_n + len(with_p1)},
        "recall_at_k": {"hit": recall_hit, "n": recall_n, "rate": _pct(recall_hit, recall_n)},
        "cost": {"prompt_tokens_median": statistics.median(pt) if pt else None,
                 "prompt_tokens_p90": _p90(pt),
                 "prompt_tokens_mean": round(sum(pt) / len(pt)) if pt else None,
                 "completion_tokens_median": statistics.median(ct) if ct else None,
                 "calls_median": statistics.median(calls) if calls else None,
                 "latency_s_median": statistics.median(lat) if lat else None},
    }


def print_report(s: dict) -> None:
    line = (f"[bench] FINAL: {s['questions']} questions | judged {s['judged']} | "
            f"errors {s['errors']}")
    if s["accuracy"] is not None:
        line += (f" | correct {s['correct']}/{s['judged']} = {s['accuracy']}% | "
                 f"ITT {s['accuracy_itt']}%")
    print(line)
    for t, v in s["by_qtype"].items():
        print(f"[bench]   {t}: {v['correct']}/{v['n']} ({v['accuracy']}%)")
    p2 = s["phase2"]
    print(f"[bench] phase 2 ran on {p2['n']} questions -> rescues {p2['rescues']}, "
          f"regressions {p2['regressions']} (phase-1 answer judged on "
          f"{p2['phase1_judged']})")
    p1 = s["phase1_only"]
    if p1["n"]:
        print(f"[bench] phase 1 alone would score {p1['correct']}/{p1['n']} = "
              f"{_pct(p1['correct'], p1['n'])}%")
    kr = s["keep_refusal"]
    if kr["questions"]:
        print(f"[bench] keep-refusal policy on this run: {kr['questions']} questions "
              f"would return the phase-1 answer instead -> accuracy {kr['accuracy']}% "
              f"(delta {kr['delta']:+d})")
    rec = s["recall_at_k"]
    if rec["n"]:
        print(f"[bench] recall@5 (an answer session is in the initial retrieval): "
              f"{rec['hit']}/{rec['n']} = {rec['rate']}%")
    c = s["cost"]
    print(f"[bench] cost per question: prompt tokens median {c['prompt_tokens_median']}, "
          f"p90 {c['prompt_tokens_p90']} | calls median {c['calls_median']} | "
          f"latency median {c['latency_s_median']} s")
    for qid in s["error_ids"]:
        print(f"[bench] still in error: {qid}")


def write_csv(path: str, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _parse(argv) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run the protocol over a question set.")
    ap.add_argument("haystack")
    ap.add_argument("questions")
    ap.add_argument("out")
    ap.add_argument("--tools", choices=("ladder", "always", "off"), default="ladder",
                    help="ladder: phase 2 only on a refusal; always: phase 2 on "
                         "every question; off: phase 1 only")
    ap.add_argument("--judge", choices=("official", "generic", "none"),
                    default="official")
    ap.add_argument("--no-judge", action="store_true", help="alias of --judge none")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None,
                    help="run a random sample of this size (with --seed)")
    ap.add_argument("--seed", type=int, default=20261122)
    ap.add_argument("--summary", default=None, help="write the summary JSON here")
    ap.add_argument("--per-question", dest="per_question", default=None,
                    help="write one CSV row per question here")
    args = ap.parse_args(argv)
    if args.no_judge:
        args.judge = "none"
    args.workers = max(1, args.workers)
    return args


def main(argv: list[str] | None = None) -> int:
    args = _parse(argv)
    try:
        if not os.path.exists(args.haystack):
            raise BenchError(f"haystack not found: {args.haystack}")
        qs = load_questions(args.questions)
        fp = fingerprint(args)
        kept = load_state(args.out, fp)
    except (BenchError, OSError, ValueError) as e:
        print(f"[bench] INPUT ERROR: {e}", file=sys.stderr)
        return 2
    done = {r["qid"] for r in kept}
    todo = [q for q in qs if q["qid"] not in done]
    if args.limit is not None and todo:
        todo = random.Random(args.seed).sample(todo, min(args.limit, len(todo)))
    with open(args.out + ".meta.json", "w", encoding="utf-8") as f:
        json.dump({"fingerprint": fp, "haystack": args.haystack,
                   "questions": args.questions,
                   "started": time.strftime("%Y-%m-%dT%H:%M:%S")}, f, indent=1)
    print(f"[bench] model {fp['model']} | thinking {'on' if fp['thinking'] else 'off'} | "
          f"temperature {fp['temperature']} | tools {args.tools} | judge "
          f"{args.judge} ({fp['judge_model']}) | workers {args.workers}")
    print(f"[bench] {len(qs)} questions | {len(kept)} already done | {len(todo)} to run",
          flush=True)
    results = list(kept)
    errors: list[dict] = []
    t0 = time.monotonic()
    with open(args.out, "a", encoding="utf-8") as out, \
            ThreadPoolExecutor(max_workers=args.workers) as ex:
        def emit(row: dict) -> None:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()

        for i, row in enumerate(
                ex.map(lambda q: _task(args.haystack, q, args), todo), 1):
            if "error" in row:
                errors.append(row)
                print(f"[bench] {row['qid']}: ERROR {row['error']}", flush=True)
            else:
                results.append(row)
                emit(row)
            if i % 10 == 0 or i == len(todo):
                new = results[len(kept):]
                el = time.monotonic() - t0
                corr = sum(1 for r in new if r.get("correct"))
                print(f"[bench] {i}/{len(todo)} | correct {corr}/{len(new)} | "
                      f"errors {len(errors)} | {el:.0f}s ({el / i:.1f}s/q)",
                      flush=True)
        for row in list(errors):  # one sequential retry, mostly transient API failures
            time.sleep(5)
            q = next(x for x in qs if x["qid"] == row["qid"])
            retry = _task(args.haystack, q, args)
            if "error" in retry:
                retry["error"] = row["error"] + " | retry: " + retry["error"]
                errors[errors.index(row)] = retry
            else:
                errors.remove(row)
                results.append(retry)
            emit(retry)
    s = summarize(results, errors, qs, args)
    print_report(s)
    if args.summary:
        with open(args.summary, "w", encoding="utf-8") as f:
            json.dump(s, f, indent=1)
        print(f"[bench] summary -> {args.summary}")
    if args.per_question:
        write_csv(args.per_question, results)
        print(f"[bench] per-question rows -> {args.per_question}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
