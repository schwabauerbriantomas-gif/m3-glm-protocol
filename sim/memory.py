"""Self-Improvement Memory: the store the proposer and the selector read.

Faithful to §3.2 of arXiv:2611.18856 — an entry per root cause; every
selected attempt keeps its modification, rationale, predicted and observed
outcomes and provenance, *including when it regressed*. Entries with the same
root-cause text are merged without dropping histories. The proposer and the
selector receive the complete record (no retrieval, no truncation); the
transfer conditions decide how much of it they see.
"""
from __future__ import annotations

import json
from pathlib import Path

CONDITIONS = ("none", "problems", "full")


def load(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(sim: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(sim, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def find(sim: dict, root_cause: str) -> dict | None:
    for entry in sim["entries"]:
        if entry["root_cause"] == root_cause:
            return entry
    return None


def upsert(sim: dict, root_cause: str, title: str = "", definition: str = "",
           surface: str = "") -> dict:
    """Return the entry for this root cause, creating it when it is new."""
    entry = find(sim, root_cause)
    if entry is None:
        entry = {"root_cause": root_cause, "title": title or root_cause,
                 "definition": definition, "surface": surface,
                 "evidence_evolve": {}, "provenance": {"origin": "optimizer"}, "attempts": []}
        sim["entries"].append(entry)
    return entry


def record(sim: dict, root_cause: str, attempt: dict, **new_entry) -> dict:
    """Append one attempt to the entry named by `root_cause` (merged by text).

    attempt = {"modification": str, "rationale": str, "predicted": {...},
               "observed": {...}, "provenance": {benchmark, policy, round, code}}
    """
    entry = upsert(sim, root_cause, **new_entry)
    entry["attempts"].append(attempt)
    return entry


def render(sim: dict, condition: str) -> str:
    """The memory as the optimizer reads it. `none` is the harness-transfer
    condition (no memory), `problems` keeps root causes only, `full` is the
    complete record."""
    if condition not in CONDITIONS:
        raise ValueError(f"condition must be one of {CONDITIONS}")
    if condition == "none":
        return ""
    out = []
    for entry in sim["entries"]:
        evidence = ", ".join(f"{arm}: {v['n']}" for arm, v in entry.get("evidence_evolve", {}).items())
        out.append(f"## {entry['root_cause']} — {entry.get('title', '')}\n"
                   f"Definition: {entry.get('definition', '')}\n"
                   f"Editable surface: {entry.get('surface', '')}\n"
                   f"Failed evolve questions by arm: {evidence or 'n/a'}")
        if condition == "full":
            prior = entry.get("labeler_prior") or {}
            if prior.get("median_expected_gain_of_500") is not None:
                out.append(f"Labeler prior: median expected gain "
                           f"{prior['median_expected_gain_of_500']} of 500 questions.")
            for i, a in enumerate(entry.get("attempts", []), 1):
                p = a.get("provenance", {})
                out.append(f"- attempt {i} [{p.get('policy', '?')} / {p.get('benchmark', '?')} / "
                           f"round {p.get('round', '?')} / code {p.get('code', '?')}]\n"
                           f"  modification: {a.get('modification', '')}\n"
                           f"  rationale: {a.get('rationale', '')}\n"
                           f"  predicted: {json.dumps(a.get('predicted', {}), ensure_ascii=False)}\n"
                           f"  observed: {json.dumps(a.get('observed', {}), ensure_ascii=False)}")
    return "\n\n".join(out)
