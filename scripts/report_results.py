"""Rebuild the result tables of results/RESULTS.md from the published artifacts.

Usage:
  python scripts/report_results.py results/2026-11-26 [--questions data/questions.jsonl]

Reads every rows.<arm>.jsonl next to its summary.<arm>.json and, when present,
rejudged.<arm>.jsonl, and prints Markdown:
  1. one line per arm: accuracy, interval, phase 2, cost;
  2. the paired comparisons that differ in one thing only — same tools and
     another model, or same model and other tools;
  3. one detail line per arm, and the phase-1 noise floor;
  4. the cross-judge table, and the same pairs under the second judge.

Nothing is typed by hand: the tables of section 1 in results/RESULTS.md are
this output. --questions adds the one figure the rows cannot carry, whether an
answer session was in the first retrieval (it needs ans_ids from the dataset,
which the protocol never sees).
"""
from __future__ import annotations

import argparse
import collections
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from stats import cohen_kappa, mcnemar_exact, paired_difference, wilson

TOOLS_ORDER = {"off": 0, "ladder": 1, "always": 2}
AT_CAP_SLACK = 100  # a prompt this close to the cap counts as "at the cap"
UNANSWERABLE_SUFFIX = "_abs"


def load_rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def signed(x: float) -> str:
    return f"{x:+.1f}".replace("-", "\u2212")


def percent(k: int, n: int) -> str:
    """One decimal, dropped when it is zero: 78.4%, 100%."""
    if not n:
        return "n/a"
    s = f"{100 * k / n:.1f}"
    return s.removesuffix(".0") + "%"


def number(x: float) -> str:
    """Integers grouped by thousands; one decimal only when it carries information."""
    return f"{x:,.0f}" if x == int(x) else f"{x:,.1f}"


class Arm:
    """One published arm: its rows, its summary, and its re-judged rows if any."""

    def __init__(self, name: str, directory: Path):
        self.name = name
        self.rows = load_rows(directory / f"rows.{name}.jsonl")
        self.summary = json.loads(
            (directory / f"summary.{name}.json").read_text(encoding="utf-8"))
        cfg = self.summary.get("config", {})
        self.model = str(cfg.get("model", "?"))
        self.tools = str(cfg.get("tools", "?"))
        self.code = cfg.get("code")
        self.judge_model = str(cfg.get("judge_model") or self.model)
        self.label = f"{self.model}, {self.tools}"
        re_path = directory / f"rejudged.{name}.jsonl"
        self.rejudged = {r["qid"]: r for r in load_rows(re_path)} if re_path.exists() else {}

    @property
    def sort_key(self) -> tuple:
        return (TOOLS_ORDER.get(self.tools, 9), self.model, self.tools)

    def verdicts(self) -> dict[str, bool]:
        return {r["qid"]: bool(r["correct"]) for r in self.rows}

    def phase1_verdicts(self) -> dict[str, bool]:
        """Every question by its phase-1 verdict (the answer itself when it did not escalate)."""
        return {r["qid"]: bool(r["phase1_correct"]) if r.get("escalated") else bool(r["correct"])
                for r in self.rows}


def stats(arm: Arm, questions: dict | None) -> dict:
    rows = arm.rows
    n = len(rows)
    correct = sum(1 for r in rows if r.get("correct"))
    lo, hi = wilson(correct, n)
    escalated = [r for r in rows if r.get("escalated")]
    judged_p1 = [r for r in escalated if r.get("phase1_correct") is not None]
    rescues = sum(1 for r in judged_p1 if r["correct"] and not r["phase1_correct"])
    regressions = sum(1 for r in judged_p1 if not r["correct"] and r["phase1_correct"])
    wrong = [r for r in rows if not r.get("correct") and not r["qid"].endswith(UNANSWERABLE_SUFFIX)]
    abs_rows = [r for r in rows if r["qid"].endswith(UNANSWERABLE_SUFFIX)]

    def col(key: str) -> list:
        return [r[key] for r in rows if r.get(key) is not None]

    cap = int(arm.summary.get("config", {}).get("max_prompt_chars", 24000))
    in_context = None
    if questions:
        in_context = sum(1 for r in wrong if r["qid"] in questions and
                         set(r.get("retrieved") or []).intersection(
                             questions[r["qid"]]["ans_ids"]))
    recall = arm.summary.get("recall_at_k", {})
    return {
        "n": n, "errors": arm.summary.get("errors", 0), "correct": correct,
        "acc": 100 * correct / n, "lo": lo, "hi": hi,
        "escalated": len(escalated), "escalated_pct": 100 * len(escalated) / n,
        "rescues": rescues, "regressions": regressions, "p1_judged": len(judged_p1),
        "rule_wrong": sum(1 for r in judged_p1 if not r["phase1_correct"]),
        "p1_only": correct - rescues + regressions,
        "abs_correct": sum(1 for r in abs_rows if r.get("correct")), "abs_n": len(abs_rows),
        "wrong_answerable": len(wrong), "in_context": in_context,
        "loop_answered": sum(1 for r in escalated if r.get("model_answered")),
        "rounds_median": statistics.median([r["rounds"] for r in escalated]) if escalated else 0,
        "tool_calls": dict(sorted(collections.Counter(
            str(t[0]) for r in escalated for t in (r.get("queries") or []) if t).items(),
            key=lambda kv: (-kv[1], kv[0]))),
        "at_cap": sum(1 for r in rows if (r.get("prompt_chars") or 0) >= cap - AT_CAP_SLACK),
        "prompt_median": statistics.median(col("prompt_tokens")),
        "prompt_mean": statistics.mean(col("prompt_tokens")),
        "prompt_total": sum(col("prompt_tokens")),
        "completion_median": statistics.median(col("completion_tokens")),
        "calls_mean": statistics.mean(col("calls")),
        "latency_median": statistics.median(col("latency_s")),
        "recall_hit": recall.get("hit", 0), "recall_n": recall.get("n", 0),
        "keep_refusal": arm.summary.get("keep_refusal", {}).get("questions"),
    }


def arm_table(arms: list[Arm], questions: dict | None) -> list[str]:
    out = [(
        "| Arm | Judged | Errors | Accuracy | Wilson 95% | Phase 2 ran on | "
        "Rescues / regressions | Phase 1 alone | Prompt tokens / q (median, mean) |"),
        "|---|---|---|---|---|---|---|---|---|"]
    for arm, s in zip(arms, [stats(a, questions) for a in arms]):
        out.append(
            f"| {arm.label} | {s['n']} | {s['errors']} | {s['correct']} = {s['acc']:.1f}% | "
            f"{s['lo']:.1f}\u2013{s['hi']:.1f} | {s['escalated']} ({percent(s['escalated'], s['n'])}) | "
            f"{s['rescues']} / {s['regressions']} | {s['p1_only']} = "
            f"{percent(s['p1_only'], s['n'])} | {number(s['prompt_median'])}, "
            f"{s['prompt_mean']:,.0f} |")
    return out


def pairs(arms: list[Arm]) -> list[tuple[Arm, Arm, str]]:
    """(A, B, kind) for every pair that differs in one thing only.

    kind is "tools" (same tools, another model) or "model" (same model, other
    tools). A is the alphabetically first model, or the smaller tools setting.
    """
    out = []
    for attribute, kind in (("tools", "tools"), ("model", "model")):
        groups = collections.defaultdict(list)
        for arm in arms:
            groups[getattr(arm, attribute)].append(arm)
        for name in sorted(groups, key=lambda g: (TOOLS_ORDER.get(g, 9), g)):
            members = sorted(groups[name], key=lambda a: a.sort_key)
            out += [(a, b, kind) for i, a in enumerate(members) for b in members[i + 1:]]
    return out


def pair_label(a: Arm, b: Arm, kind: str) -> str:
    if kind == "tools":
        return f"{a.tools}: {a.model} (A) vs {b.model} (B)"
    return f"{a.model}: {a.tools} (A) vs {b.tools} (B)"


PAIRED_HEAD = ["| Pair | Correct | Only A / only B | Difference (B \u2212 A) | 95% CI | p |",
               "|---|---|---|---|---|---|"]


def paired_table(arms: list[Arm], verdict_of) -> list[str]:
    out = list(PAIRED_HEAD)
    for a, b, kind in pairs(arms):
        va, vb = verdict_of(a), verdict_of(b)
        common = sorted(set(va).intersection(vb))
        if not common:  # e.g. only one of the two arms was re-judged
            continue
        x, y = [va[q] for q in common], [vb[q] for q in common]
        n01, n10, p = mcnemar_exact(x, y)
        diff, lo, hi = paired_difference(x, y)
        out.append(f"| {pair_label(a, b, kind)} | {sum(x)} / {sum(y)} | {n01} / {n10} | "
                   f"{signed(diff)} pp | {signed(lo)} to {signed(hi)} | {p:.3f} |")
    return out


def detail_lines(arms: list[Arm], questions: dict | None) -> list[str]:
    out = []
    for arm in arms:
        s = stats(arm, questions)
        wrong_n = s["n"] - s["correct"]
        if s["escalated"] == s["n"]:
            precision = "n/a (every question escalated: the signature is not a trigger here)"
        elif s["p1_judged"]:
            precision = (f"{s['rule_wrong']}/{s['p1_judged']} = "
                         f"{percent(s['rule_wrong'], s['p1_judged'])}")
        else:
            precision = "n/a (never fired)"
        in_context = str(s["in_context"]) if s["in_context"] is not None else "n/a (needs --questions)"
        out.append(
            f"- **{arm.label}**: unanswerable `{UNANSWERABLE_SUFFIX}` {s['abs_correct']}/{s['abs_n']}; "
            f"wrong answerable {s['wrong_answerable']}, answer session in the top-5 for {in_context}; "
            f"refusal-signature precision {precision}, against a base rate of {wrong_n}/{s['n']} = "
            f"{percent(wrong_n, s['n'])}; answered inside the loop {s['loop_answered']}/{s['escalated']}; "
            f"rounds median {number(s['rounds_median'])}; tool calls {s['tool_calls']}; prompts at the cap "
            f"{s['at_cap']}; completion tokens median {s['completion_median']:.0f}; calls mean "
            f"{s['calls_mean']:.2f}; latency median {s['latency_median']:.1f} s; prompt tokens over the "
            f"run {s['prompt_total']:,}; recall@5 {s['recall_hit']}/{s['recall_n']}; keep-refusal changes "
            f"{s['keep_refusal']} answers; phase-1 errors {s['n'] - s['p1_only']}; code {arm.code}")
    # Phase 1 is the same procedure in the ladder and in the always arm of one model:
    # their disagreement is the run-to-run noise floor.
    for a, b, kind in pairs(arms):
        if kind != "model":
            continue
        pa, pb = a.phase1_verdicts(), b.phase1_verdicts()
        common = sorted(set(pa).intersection(pb))
        flipped = sum(1 for q in common if pa[q] != pb[q])
        out.append(f"- Phase 1 alone, `{a.tools}` ({sum(pa[q] for q in common)}) vs `{b.tools}` "
                   f"({sum(pb[q] for q in common)}) for {a.model}: {flipped} of {len(common)} verdicts "
                   f"flipped between two runs of the same procedure")
    return out


def cross_judge(arms: list[Arm]) -> list[str]:
    have = [a for a in arms if a.rejudged]
    if not have:
        return []

    def names(values) -> str:
        return "/".join(sorted(values))

    rejudges = names({str(r.get("rejudge_model", "?")) for a in have for r in a.rejudged.values()})
    primaries = names({a.judge_model for a in have})
    out = [(
        f"| Arm | Judge {primaries} | Judge {rejudges} | Agreement | Cohen's kappa | "
        f"Both yes / only {primaries} / only {rejudges} / both no |"),
        "|---|---|---|---|---|---|"]
    for a in have:
        final = [a.rejudged[q] for q in a.verdicts() if q in a.rejudged]
        x = [bool(r["correct_primary"]) for r in final]
        y = [bool(r["correct"]) for r in final]
        both = sum(1 for p, q in zip(x, y) if p and q)
        only_p = sum(1 for p, q in zip(x, y) if p and not q)
        only_r = sum(1 for p, q in zip(x, y) if q and not p)
        out.append(f"| {a.label} | {sum(x)} = {percent(sum(x), len(x))} | {sum(y)} = "
                   f"{percent(sum(y), len(y))} | {percent(len(x) - only_p - only_r, len(x))} | "
                   f"{cohen_kappa(x, y):.3f} | {both} / {only_p} / {only_r} / "
                   f"{len(x) - both - only_p - only_r} |")
    return out


def report(directory: Path, questions: dict | None) -> str:
    arms = sorted((Arm(p.name[len("rows."):-len(".jsonl")], directory)
                   for p in directory.glob("rows.*.jsonl")), key=lambda a: a.sort_key)
    if not arms:
        raise SystemExit(f"no rows.<arm>.jsonl in {directory}")
    codes = sorted({a.code for a in arms})
    if len(codes) != 1:
        raise SystemExit(f"the arms were produced by different code digests: {codes}")
    parts = ["| TABLE |", *arm_table(arms, questions), "",
             "| PAIRED |", *paired_table(arms, Arm.verdicts), "",
             "| DETAIL |", *detail_lines(arms, questions)]
    cross = cross_judge(arms)
    if cross:
        parts += ["", "| CROSS-JUDGE |", *cross, "",
                  "| PAIRED under the second judge |",
                  *paired_table(arms, lambda a: {q: bool(r["correct"]) for q, r in a.rejudged.items()})]
    return "\n".join(parts)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("directory", type=Path, help="e.g. results/2026-11-26")
    ap.add_argument("--questions", type=Path, default=None,
                    help="questions.jsonl from bench/prepare_longmemeval.py")
    args = ap.parse_args(argv)
    questions = None
    if args.questions:
        questions = {q["qid"]: q for q in load_rows(args.questions)}
    print(report(args.directory, questions))
    return 0


if __name__ == "__main__":
    sys.exit(main())
