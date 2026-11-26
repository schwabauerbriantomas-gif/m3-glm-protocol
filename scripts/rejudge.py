"""Re-judge a run's saved answers with another model. The agent is not re-run.

Usage:
  python scripts/rejudge.py RUN_DIR/results.jsonl data/questions.jsonl \
      --judge-model glm-5.3-flash [--workers 4]

Why: in a two-model benchmark the judge is usually one of the two models, and a
judge can favour its own answers. A second judge bounds that. Both judges use
the official LongMemEval templates (protocol/judge.py) at temperature 0.

The output is one JSON line per question next to the input — rejudged.<arm>.jsonl
when the input is rows.<arm>.jsonl, otherwise rejudged.jsonl — with the original
verdict kept as `correct_primary` and the judge recorded as `rejudge_model`.
The command resumes from that file: relaunching only does what is missing.

A judge failure on one question costs that question only; it is retried once, in
sequence, at the end. After five failures in a row the run stops — that is the
provider's rate limit (HTTP 429) — and the same command finishes it later.

Needs GLM_BASE_URL and GLM_API_KEY in the environment (protocol/config.py).
Exit codes: 0 every question re-judged, 1 some are still missing.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from stats import cohen_kappa

STREAK_STOP = 5


def load_rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def output_path(rows_path: Path) -> Path:
    """rejudged.<arm>.jsonl for rows.<arm>.jsonl; rejudged.jsonl for anything else."""
    name = rows_path.name
    if name.startswith("rows.") and name.endswith(".jsonl"):
        return rows_path.with_name("rejudged." + name[len("rows."):])
    return rows_path.with_name("rejudged.jsonl")


def agreement(primary: list[bool], other: list[bool]) -> dict:
    """Counts and chance-corrected agreement between two verdict lists."""
    both = sum(1 for x, y in zip(primary, other) if x and y)
    only_p = sum(1 for x, y in zip(primary, other) if x and not y)
    only_o = sum(1 for x, y in zip(primary, other) if y and not x)
    return {"n": len(primary), "primary": sum(primary), "other": sum(other),
            "both_yes": both, "only_primary": only_p, "only_other": only_o,
            "both_no": len(primary) - both - only_p - only_o,
            "agreement": 100 * (len(primary) - only_p - only_o) / len(primary),
            "kappa": cohen_kappa(primary, other)}


def rejudge(rows_path: Path, questions_path: Path, judge_model: str, workers: int = 4,
            judge_fn=None, retry_wait: float = 3.0) -> tuple[Path, int]:
    """Re-judge every judged row. Returns (output file, questions still missing).

    judge_fn(question, answer) -> bool defaults to protocol.judge.judge, which
    reads JUDGE_MODEL from the environment on every call.
    """
    if judge_fn is None:
        os.environ["JUDGE_MODEL"] = judge_model
        from protocol import judge as judge_module
        judge_fn = judge_module.judge
    questions = {q["qid"]: q for q in load_rows(questions_path)}
    rows = [r for r in load_rows(rows_path) if "error" not in r and "answer" in r]
    missing_qids = [r["qid"] for r in rows if r["qid"] not in questions]
    if missing_qids:
        raise SystemExit(f"{len(missing_qids)} questions of the run are not in "
                         f"{questions_path} (first: {missing_qids[0]})")
    out_path = output_path(rows_path)
    done = {r["qid"]: r for r in load_rows(out_path)} if out_path.exists() else {}

    lock = threading.Lock()
    state = {"fail": 0, "streak": 0, "stopped": False}

    def one(row: dict) -> None:
        if state["stopped"]:
            return
        new = dict(row)
        new["correct_primary"] = row["correct"]
        new["rejudge_model"] = judge_model
        try:
            question = questions[row["qid"]]
            new["correct"] = bool(judge_fn(question, row["answer"]))
            if row.get("escalated") and row.get("phase1_answer") is not None:
                new["phase1_correct_primary"] = row.get("phase1_correct")
                new["phase1_correct"] = bool(judge_fn(question, row["phase1_answer"]))
        except Exception as e:  # noqa: BLE001 — one question must not cost the run
            with lock:
                state["fail"] += 1
                state["streak"] += 1
                if state["streak"] >= STREAK_STOP:
                    state["stopped"] = True
            print(f"  {row['qid']}: judge failed ({type(e).__name__}: {str(e)[:100]})",
                  file=sys.stderr)
            return
        with lock:
            state["streak"] = 0
            # One open per line: a crash or a kill costs nothing that was done.
            with open(out_path, "a", encoding="utf-8") as out:
                out.write(json.dumps(new, ensure_ascii=False) + "\n")
            done[row["qid"]] = new

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        list(pool.map(one, [r for r in rows if r["qid"] not in done]))
    for row in [r for r in rows if r["qid"] not in done]:  # one sequential retry
        time.sleep(retry_wait)
        one(row)

    final = [done[r["qid"]] for r in rows if r["qid"] in done]
    missing = len(rows) - len(final)
    if final:
        a = agreement([bool(r["correct_primary"]) for r in final],
                      [bool(r["correct"]) for r in final])
        print(f"[rejudge] {out_path.name}: {len(final)} re-judged with {judge_model}, "
              f"{missing} missing, {state['fail']} failed calls")
        print(f"[rejudge] original judge {a['primary']}/{a['n']} | {judge_model} "
              f"{a['other']}/{a['n']} | agreement {a['agreement']:.1f}% | kappa "
              f"{a['kappa']:.4f} | both yes {a['both_yes']} | only original "
              f"{a['only_primary']} | only {judge_model} {a['only_other']} | "
              f"both no {a['both_no']}")
    return out_path, missing


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rows", type=Path,
                    help="the runner's results.jsonl or a published rows.<arm>.jsonl")
    ap.add_argument("questions", type=Path,
                    help="questions.jsonl from bench/prepare_longmemeval.py")
    ap.add_argument("--judge-model", required=True)
    ap.add_argument("--workers", type=int, default=4,
                    help="four is the measured ceiling for one client (rate limit)")
    args = ap.parse_args(argv)
    _, missing = rejudge(args.rows, args.questions, args.judge_model, args.workers)
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
