"""Copy one finished run into results/<date>/, after checking that it may be published.

Usage:
  python scripts/publish_run.py RUN_DIR --arm NAME --dest results/2026-11-26 [--rejudge]

RUN_DIR is the runner's output directory: summary.json, per_question.csv,
results.jsonl and, after scripts/rejudge.py, rejudged.jsonl.

Nothing is copied unless every check passes:
  * summary.config.code equals the digest of protocol/ + bench/ in this checkout.
    A run produced by other code is not this repository's result.
  * zero error rows, and the three files agree on the questions and the verdicts.
  * no credential-looking string in any file that would be copied. A hit is a
    reason to stop and look, not a proof: the scan only reports its position.
  * nothing is published twice under one arm name: a file already there is
    left alone unless --overwrite says otherwise.

Copies: summary.json -> summary.<arm>.json, per_question.csv -> per_question.<arm>.csv,
results.jsonl -> rows.<arm>.jsonl, and with --rejudge rejudged.jsonl ->
rejudged.<arm>.jsonl (its `correct_primary` must match the original verdicts).
Exit codes: 0 published, 2 refused, reasons on stderr.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import sys
from collections.abc import Iterable
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

ARM_NAME = re.compile(r"[a-z0-9_]+")
CREDENTIAL = re.compile(
    r"(sk-[A-Za-z0-9]{16,}|Bearer\s+[A-Za-z0-9._-]{16,}|"
    r"(api[_-]?key|secret|password|token)\s*[=:]\s*[\"']?[A-Za-z0-9._-]{12,})",
    re.IGNORECASE)


def load_rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def verdicts(rows: Iterable[dict]) -> dict[str, bool]:
    return {r["qid"]: bool(r["correct"]) for r in rows}


def problems(run_dir: Path, want_code: str) -> list[str]:
    """Every reason why the run must not be published; empty when it may be."""
    bad = []
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    got = summary.get("config", {}).get("code")
    if got != want_code:
        bad.append(f"code digest {got!r} is not this checkout's {want_code!r}")
    rows = load_rows(run_dir / "results.jsonl")
    failed = [r for r in rows if "error" in r]
    if failed or summary.get("errors"):
        bad.append(f"error rows: {len(failed)} in results.jsonl, "
                   f"summary.json says {summary.get('errors')}")
    kept = verdicts(r for r in rows if "error" not in r)
    with open(run_dir / "per_question.csv", encoding="utf-8", newline="") as f:
        in_csv = {r["qid"]: r["correct"] == "True" for r in csv.DictReader(f)}
    if in_csv != kept:
        bad.append("per_question.csv and results.jsonl disagree on questions or verdicts")
    if summary.get("judged") != len(kept) or summary.get("correct") != sum(kept.values()):
        bad.append("summary.json counts do not match results.jsonl")
    rejudged = run_dir / "rejudged.jsonl"
    if rejudged.exists():
        again = {r["qid"]: r for r in load_rows(rejudged)}
        if {q: r.get("correct_primary") for q, r in again.items()} != kept:
            bad.append("rejudged.jsonl does not carry the original verdicts of every question")
    return bad


def credential_hits(texts: dict[str, str]) -> list[str]:
    """`file:offset` for every credential-looking string, empty when none."""
    return [f"{name}:{hit.start()}" for name, text in texts.items()
            if (hit := CREDENTIAL.search(text))]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--arm", required=True, help="name the files are published under")
    ap.add_argument("--dest", type=Path, required=True, help="e.g. results/2026-11-26")
    ap.add_argument("--rejudge", action="store_true",
                    help="also publish rejudged.jsonl as rejudged.<arm>.jsonl")
    ap.add_argument("--overwrite", action="store_true",
                    help="replace files already published under this arm name")
    args = ap.parse_args(argv)
    if not ARM_NAME.fullmatch(args.arm):
        ap.error("--arm: lowercase letters, digits and underscores only")

    from bench.run_bench import code_hash

    files = [("summary.json", f"summary.{args.arm}.json"),
             ("per_question.csv", f"per_question.{args.arm}.csv"),
             ("results.jsonl", f"rows.{args.arm}.jsonl")]
    if args.rejudge:
        files.append(("rejudged.jsonl", f"rejudged.{args.arm}.jsonl"))
    bad, texts = [], {}
    for src, _ in files:
        try:
            texts[src] = (args.run_dir / src).read_text(encoding="utf-8")
        except OSError as e:
            bad.append(f"cannot read {src}: {e}")
    if not bad:
        bad += problems(args.run_dir, code_hash())
    bad += credential_hits(texts)
    if not bad:
        there = [dst for _, dst in files if (args.dest / dst).exists()]
        if there and not args.overwrite:
            bad.append("already published under this arm name, "
                       f"--overwrite to replace: {', '.join(there)}")
    if bad:
        print("NOT PUBLISHED:", *("  " + b for b in bad), sep="\n", file=sys.stderr)
        return 2
    args.dest.mkdir(parents=True, exist_ok=True)
    for src, dst in files:
        shutil.copyfile(args.run_dir / src, args.dest / dst)
        print(args.dest / dst)
    return 0


if __name__ == "__main__":
    sys.exit(main())
