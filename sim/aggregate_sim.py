#!/usr/bin/env python3
"""Aggregate root-cause labels into a SIM seed and test its premise.

SIM (arXiv:2611.18856) pays off only if the harness problems behind the
failures are few and recur — across rounds, across policy models, and from the
evolve set to the held-out set. This script measures exactly that on the
labels, and writes the memory the optimizer may read: entries keyed by root
cause, with evolve-set evidence only. Held-out labels are used for the
validation section of the report and never enter the seed.

  python -m sim.aggregate_sim --split sim/splits/split_v1.json \\
      --labels out/labels.flash_ladder.jsonl out/labels.g54_ladder.jsonl ... \\
      --run results/2026-11-26 --seed-out sim/seed/sim_seed_v1.json \\
      --report-out sim/seed/REPORT_SIM_SEED.md
"""
import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

from sim import taxonomy

N_QUESTIONS = 500  # scale for "points": one failed question = 0.2 points


def load_labels(paths: list[str]) -> tuple[list[dict], int]:
    errors = 0
    latest: dict[tuple[str, str], dict] = {}
    for path in paths:
        with open(path, encoding="utf-8") as f:
            text = f.read()
        try:  # one JSON object {"rows": [...]} ...
            records = json.loads(text)["rows"]
        except (ValueError, KeyError, TypeError):  # ... or one object per line
            records = [json.loads(line) for line in text.splitlines() if line.strip()]
        for r in records:
            if "error" in r:
                errors += 1
                continue
            latest[(r["arm"], r["qid"])] = r
    return list(latest.values()), errors


def cause(r: dict) -> str:
    return r["label"]["cause"]


def kappa(a: list[str], b: list[str]) -> float:
    n = len(a)
    if not n:
        return float("nan")
    agree = sum(x == y for x, y in zip(a, b, strict=True)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return float("nan") if expected == 1 else (agree - expected) / (1 - expected)


def spearman(x: list[float], y: list[float]) -> float:
    def ranks(v: list[float]) -> list[float]:
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2
            i = j + 1
        return r
    rx, ry = ranks(x), ranks(y)
    mx, my = statistics.fmean(rx), statistics.fmean(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
    vx = sum((a - mx) ** 2 for a in rx) ** 0.5
    vy = sum((b - my) ** 2 for b in ry) ** 0.5
    return float("nan") if vx == 0 or vy == 0 else cov / (vx * vy)


def dist(rows: list[dict]) -> Counter:
    return Counter(cause(r) for r in rows)


def pct(n: int, d: int) -> str:
    return f"{100 * n / d:.1f}" if d else "-"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split", required=True)
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--run", required=True, help="results/<date> (for the digest)")
    ap.add_argument("--seed-out", required=True)
    ap.add_argument("--report-out", required=True)
    args = ap.parse_args()

    split = json.loads(Path(args.split).read_text(encoding="utf-8"))
    evolve = set(split["evolve"])
    rows, n_errors = load_labels(args.labels)
    arms = sorted({r["arm"] for r in rows})
    by_arm = {a: [r for r in rows if r["arm"] == a] for a in arms}
    digests = sorted({json.loads(Path(f"{args.run}/summary.{a}.json").read_text())["config"]["code"]
                      for a in arms} if Path(f"{args.run}/summary.{arms[0]}.json").exists() else [])
    o = [f"# SIM seed — root causes of the published run ({Path(args.run).name})", ""]
    o += [("Produced by `python -m sim.aggregate_sim` from the committed labels; no number "
          "here is typed by hand. Scale: one failed question = 0.2 points of the 500."), ""]

    # ── 1. labeler agreement ─────────────────────────────────────────────
    twice = [r for r in rows if "label2" in r]
    o += ["## 1. Labeler agreement with itself (15 % labelled twice, glm-5.4)", ""]
    if twice:
        a = [cause(r) for r in twice]
        b = [r["label2"]["cause"] for r in twice]
        agree = sum(x == y for x, y in zip(a, b, strict=True))
        eq_a = [r["label"]["answer_equivalent"] for r in twice]
        eq_b = [r["label2"]["answer_equivalent"] for r in twice]
        o += [(f"- cause: {agree}/{len(twice)} identical = {pct(agree, len(twice))} %, "
              f"Cohen's kappa {kappa(a, b):.2f}"),
              f"- answer_equivalent: {sum(x == y for x, y in zip(eq_a, eq_b, strict=True))}/{len(twice)} identical", ""]
    else:
        o += ["- no double-labelled packets", ""]

    # ── 2. cause distribution per arm and split ──────────────────────────
    o += ["## 2. Where the failures sit", "",
          "| Arm | Split | Errors | " + " | ".join(taxonomy.CODES) + " |",
          "|---|---|---|" + "---|" * len(taxonomy.CODES)]
    for arm in arms:
        for name, sel in (("evolve", lambda r: r["qid"] in evolve),
                          ("heldout", lambda r: r["qid"] not in evolve),
                          ("all", lambda r: True)):
            rs = [r for r in by_arm[arm] if sel(r)]
            d = dist(rs)
            o.append(f"| {arm} | {name} | {len(rs)} | "
                     + " | ".join(str(d.get(c, 0)) for c in taxonomy.CODES) + " |")
    o.append("")

    # ── 3. concentration ─────────────────────────────────────────────────
    o += ["## 3. Concentration (are the causes few?)", "",
          "| Arm | Errors | Top-1 cause | Share | Top-3 share | Causes for >= 80 % |",
          "|---|---|---|---|---|---|"]
    for arm in arms:
        d = dist(by_arm[arm])
        n = sum(d.values())
        top = d.most_common()
        cum, k = 0, 0
        for _, c in top:
            cum += c
            k += 1
            if cum >= 0.8 * n:
                break
        o.append(f"| {arm} | {n} | {top[0][0]} ({top[0][1]}) | {pct(top[0][1], n)} % | "
                 f"{pct(sum(c for _, c in top[:3]), n)} % | {k} |")
    o.append("")

    # ── 4. recurrence across arms ────────────────────────────────────────
    o += ["## 4. Recurrence across arms (models and tool modes)", "",
          "| Cause | " + " | ".join(arms) + " |", "|---|" + "---|" * len(arms)]
    for c in taxonomy.CODES:
        o.append(f"| {c} | " + " | ".join(str(dist(by_arm[a]).get(c, 0)) for a in arms) + " |")
    rhos = []
    for i, a in enumerate(arms):
        for b in arms[i + 1:]:
            va = [dist(by_arm[a]).get(c, 0) for c in taxonomy.CODES]
            vb = [dist(by_arm[b]).get(c, 0) for c in taxonomy.CODES]
            rhos.append(spearman([float(x) for x in va], [float(x) for x in vb]))
    # per-question: same question wrong in several arms — same cause?
    per_q: dict[str, list[str]] = {}
    for r in rows:
        per_q.setdefault(r["qid"], []).append(cause(r))
    multi = [v for v in per_q.values() if len(v) >= 2]
    consist = [Counter(v).most_common(1)[0][1] / len(v) for v in multi]
    harness_only = {c: sum(dist(by_arm[a]).get(c, 0) for a in arms)
                    for c in taxonomy.HARNESS_CAUSES}
    recurrent = [c for c, n in harness_only.items() if all(dist(by_arm[a]).get(c, 0) >= 3 for a in arms)]
    o += ["",
          f"- Spearman rank correlation between arms over the 9 causes: median "
          f"{statistics.median(rhos):.2f} (min {min(rhos):.2f}, max {max(rhos):.2f})" if rhos else "- one arm",
          (f"- Questions wrong in >= 2 arms: {len(multi)}; share of them whose most frequent cause "
          f"covers all their labels: {pct(sum(x == 1 for x in consist), len(consist))} % "
          f"(mean coverage {statistics.fmean(consist) if consist else float('nan'):.2f})"),
          f"- Harness causes present in every arm (>= 3 errors each): {', '.join(recurrent) or 'none'}", ""]

    # ── 5. evolve -> held-out ────────────────────────────────────────────
    o += ["## 5. Does the evolve set predict the held-out set?", "",
          "| Arm | Held-out errors | Covered by a cause with >= 3 evolve errors | Uncovered (new cause) |",
          "|---|---|---|---|"]
    pooled_evo, pooled_held, covered = Counter(), Counter(), 0
    for arm in arms:
        de, dh = dist([r for r in by_arm[arm] if r["qid"] in evolve]), \
            dist([r for r in by_arm[arm] if r["qid"] not in evolve])
        pooled_evo += de
        held_rows = [r for r in by_arm[arm] if r["qid"] not in evolve]
        pooled_held += dh
        cov = sum(1 for r in held_rows if de.get(cause(r), 0) >= 3)
        covered += cov
        o.append(f"| {arm} | {len(held_rows)} | {cov} ({pct(cov, len(held_rows))} %) | {len(held_rows) - cov} |")
    rho_eh = spearman([float(pooled_evo.get(c, 0)) for c in taxonomy.CODES],
                      [float(pooled_held.get(c, 0)) for c in taxonomy.CODES])
    n_held = sum(pooled_held.values())
    o += ["", (f"- Pooled over arms: {covered}/{n_held} held-out errors = {pct(covered, n_held)} % carry a cause "
          f"that already has >= 3 evolve errors; Spearman evolve vs held-out over the 9 causes: {rho_eh:.2f}"), ""]

    # ── 6. headroom on held-out ──────────────────────────────────────────
    o += ["## 6. Headroom on the held-out set (harness causes only, points on the 500 scale)", "",
          "| Cause | " + " | ".join(arms) + " |", "|---|" + "---|" * len(arms)]
    for c in taxonomy.HARNESS_CAUSES:
        cells = []
        for a in arms:
            n = dist([r for r in by_arm[a] if r["qid"] not in evolve]).get(c, 0)
            cells.append(f"{n} (+{n / 5:.1f})")
        o.append(f"| {c} | " + " | ".join(cells) + " |")
    o.append("")

    # ── 7. SIM seed: evolve-set evidence only ────────────────────────────
    entries = []
    for c in taxonomy.CODES:
        ev = {a: sorted(r["qid"] for r in by_arm[a] if r["qid"] in evolve and cause(r) == c) for a in arms}
        if not any(ev.values()):
            continue
        gains = [r["label"]["expected_gain"] for r in rows if cause(r) == c and r["label"]["expected_gain"] is not None]
        edits = Counter(r["label"]["proposed_edit"]["surface"] for r in rows if cause(r) == c)
        title, definition, surface = taxonomy.CAUSES[c]
        entries.append({
            "root_cause": c, "title": title, "definition": definition, "surface": surface,
            "evidence_evolve": {a: {"n": len(v), "qids": v} for a, v in ev.items() if v},
            "observed_outcome": {a: f"{len(v)} failed of {sum(1 for r in by_arm[a] if r['qid'] in evolve)} "
                                    f"evolve errors ({pct(len(v), 250)} % of the 250)"
                                  for a, v in ev.items() if v},
            "labeler_prior": {"median_expected_gain_of_500": statistics.median(gains) if gains else None,
                              "n_labels": len(gains),
                              "proposed_surfaces": edits.most_common(3)},
            "provenance": {"benchmark": "LongMemEval-S", "run": Path(args.run).name,
                           "policy_arms": [a for a, v in ev.items() if v],
                           "code_digests": digests, "harness": "seed (no edits yet)"},
            "attempts": [],
        })
    seed = {"version": 1, "reference": "arXiv:2611.18856", "split": Path(args.split).name,
            "split_sha_note": "evidence is evolve-set only; held-out labels never enter the seed",
            "labeler": "glm-5.4, one call per packet, closed taxonomy (sim/taxonomy.py)",
            "entries": entries}
    Path(args.seed_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.seed_out).write_text(json.dumps(seed, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    o += ["## 7. The seed", "",
          (f"`{Path(args.seed_out).name}`: {len(entries)} entries keyed by root cause, evolve-set evidence only "
          f"({sum(v['n'] for e in entries for v in e['evidence_evolve'].values())} question-arm labels), "
          f"`attempts` empty — the first optimizer round fills them. {n_errors} labeler errors were dropped; "
          f"{len(rows)} labels kept over {len(arms)} arms."), ""]
    Path(args.report_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report_out).write_text("\n".join(o), encoding="utf-8")
    print("\n".join(o))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
