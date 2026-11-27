#!/usr/bin/env python3
"""Split the benchmark into an evolve set and a held-out set.

Uniform random split without stratification, as in arXiv:2611.18856 §4.1; the
seed is part of the artifact so the same split serves every later run. Only
evolve-set feedback may reach the proposer, the selector or SIM; the held-out
set is scored once, at the end.

  python -m sim.split_questions data/questions.jsonl --seed 20261127 \
      --out sim/splits/split_v1.json
"""
import argparse
import hashlib
import json
import random
from pathlib import Path


def load_rows(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def composition(rows: list[dict], qids: set[str]) -> dict:
    chosen = [q for q in rows if q["qid"] in qids]
    by_type: dict[str, int] = {}
    for q in chosen:
        by_type[q["qtype"]] = by_type.get(q["qtype"], 0) + 1
    return {"n": len(chosen),
            "abs": sum("_abs" in q["qid"] for q in chosen),
            "by_qtype": dict(sorted(by_type.items()))}


def make_split(rows: list[dict], seed: int) -> dict:
    qids = sorted(q["qid"] for q in rows)
    evolve = set(random.Random(seed).sample(qids, len(qids) // 2))
    heldout = set(qids) - evolve
    return {"evolve": sorted(evolve), "heldout": sorted(heldout)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("questions")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    raw = Path(args.questions).read_bytes()
    rows = load_rows(args.questions)
    split = make_split(rows, args.seed)
    if set(split["evolve"]) & set(split["heldout"]):
        raise SystemExit("evolve and held-out overlap")
    out = {"version": 1,
           "seed": args.seed,
           "questions_sha256": hashlib.sha256(raw).hexdigest(),
           "n": len(rows),
           "evolve": split["evolve"],
           "heldout": split["heldout"],
           "composition": {name: composition(rows, set(split[name]))
                           for name in ("evolve", "heldout")}}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    for name in ("evolve", "heldout"):
        c = out["composition"][name]
        print(f"{name:8} n={c['n']} abs={c['abs']} by_qtype={c['by_qtype']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
