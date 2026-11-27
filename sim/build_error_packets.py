#!/usr/bin/env python3
"""Build one diagnostic packet per failed question, from a published run.

Nothing here calls a model. Every flag is computed from the run's own rows
(what the harness retrieved) and from the benchmark's own files (which
sessions hold the answer, what they say). The flags reproduce the harness's
view of a session — its first ``block_max_turns`` turns, each cut at
``block_max_chars`` — so "the model never saw the answer" and "the model saw
it and answered something else" are separated by arithmetic, not by opinion.

  python -m sim.build_error_packets --questions data/questions.jsonl \\
      --sessions data/sessions.jsonl --split sim/splits/split_v1.json \\
      --arm flash_ladder --rows results/2026-11-26/rows.flash_ladder.jsonl \\
      --per-question results/2026-11-26/per_question.flash_ladder.csv \\
      --out /tmp/packets.flash_ladder.jsonl
"""
import argparse
import csv
import json
import re
from pathlib import Path

from protocol import config as pconfig

_STOP = frozenset({
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "at", "for", "with",
    "by", "from", "is", "are", "was", "were", "be", "been", "it", "its", "this",
    "that", "my", "i",
})
_WORD = re.compile(r"[a-z0-9]+")


def content_words(text: str) -> list[str]:
    """Lower-cased words that carry meaning: >= 3 letters, or any number."""
    return [w for w in _WORD.findall(text.lower())
            if (len(w) >= 3 and w not in _STOP) or w.isdigit()]


def gt_in(text: str, gt: str, words: list[str]) -> bool:
    """True when every content word of the reference answer occurs in `text`
    (whole word). A reference without content words is matched as a whole."""
    low = text.lower()
    if not words:
        return gt.strip().lower() in low
    return all(re.search(rf"\b{re.escape(w)}\b", low) for w in words)


def turn_parts(turn) -> tuple[str, str]:
    if isinstance(turn, dict):
        return str(turn.get("role", "")), str(turn.get("content", ""))
    role, content = turn[0], turn[1]
    return str(role), str(content)


def render_block(turns: list, max_turns: int, max_chars: int) -> str:
    """The protocol's session_block, without the database."""
    lines = []
    for turn in turns[:max_turns]:
        role, text = turn_parts(turn)
        if len(text) > max_chars:
            text = text[:max(max_chars - 1, 1)] + "…"
        lines.append(f"- {role}: {text}")
    return "\n".join(lines)


def load_rows(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def as_bool(value) -> bool | None:
    if value is None or value == "":
        return None
    return str(value).strip().lower() in ("1", "true", "yes")


def session_view(turns: list, gt: str, words: list[str], max_turns: int,
                 max_chars: int) -> dict:
    """Where in a session the reference answer lives, relative to the cut."""
    full = "\n".join(turn_parts(t)[1] for t in turns)
    in_full = gt_in(full, gt, words)
    index = None
    if in_full:
        for i, turn in enumerate(turns):
            if gt_in(turn_parts(turn)[1], gt, words):
                index = i
                break
    return {"in_full": in_full, "turn_index": index,
            "in_block": gt_in(render_block(turns, max_turns, max_chars), gt, words),
            "n_turns": len(turns)}


def build_packets(questions: dict[str, dict], sessions: dict[str, list], split: dict,
                  arm: str, rows: list[dict], per_q: dict[str, dict]) -> list[dict]:
    max_turns, max_chars = pconfig.cfg()["block_max_turns"], pconfig.cfg()["block_max_chars"]
    evolve = set(split["evolve"])
    packets = []
    for row in rows:
        if row.get("correct") or row.get("error"):
            continue
        q = questions[row["qid"]]
        gt, words = str(q["answer"]), content_words(str(q["answer"]))
        retrieved = [str(s) for s in row.get("retrieved") or []]
        ans_ids = [str(s) for s in q.get("ans_ids") or []]
        views = {s: session_view(sessions[s], gt, words, max_turns, max_chars)
                 for s in ans_ids if s in sessions}
        in_context = [s for s in ans_ids if s in retrieved]
        # An answer id that is not a session of the haystack (the _abs
        # questions carry a placeholder) counts as "not found", never as seen.
        known = [s for s in in_context if s in views]
        packet = {
            "arm": arm, "qid": row["qid"],
            "split": "evolve" if row["qid"] in evolve else "heldout",
            "qtype": row.get("qtype", q.get("qtype", "")),
            "is_abs": "_abs" in row["qid"],
            "question": q["question"], "qdate": q.get("qdate", ""), "gt": gt,
            "model_answer": str(row.get("answer", ""))[:700],
            "phase1_answer": next((str(row[k])[:700] for k in row
                                   if "phase1" in k and "answer" in k), ""),
            "phase": row.get("phase"), "escalated": bool(row.get("escalated")),
            "rounds": row.get("rounds", 0),
            "queries": [str(x)[:200] for x in (row.get("queries") or [])[:6]],
            "retrieved": retrieved, "ans_ids": ans_ids,
            "correct_phase1": per_q.get(row["qid"], {}).get("phase1_correct"),
            "flags": {
                "recall": bool(in_context),
                "gt_in_block": any(views[s]["in_block"] for s in known),
                "gt_in_full": any(v["in_full"] for v in views.values()),
                "gt_turn_index": min((v["turn_index"] for v in views.values()
                                      if v["turn_index"] is not None), default=None),
                "block_max_turns": max_turns, "block_max_chars": max_chars,
            },
            "evidence": [],
        }
        packet["flags"]["derived"] = not packet["flags"]["gt_in_full"]
        for s in known[:2]:
            v = views[s]
            lo = max(0, (v["turn_index"] or 0) - 1)
            packet["evidence"].append({
                "session_id": s, "statement_in_context": v["in_block"],
                "turn_index": v["turn_index"], "n_turns": v["n_turns"],
                "turns": [[r, c[:400]] for r, c in
                          (turn_parts(t) for t in sessions[s][lo:lo + 3])]})
        if packet["is_abs"]:
            packet["flags"]["recall"] = False
            packet["flags"]["gt_in_block"] = False
            packet["flags"]["gt_in_full"] = False
            packet["flags"]["derived"] = False
        packets.append(packet)
    return packets


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for name in ("questions", "sessions", "split", "arm", "rows", "per-question", "out"):
        ap.add_argument(f"--{name}", required=True)
    args = ap.parse_args()

    questions = {q["qid"]: q for q in load_rows(args.questions)}
    split = json.loads(Path(args.split).read_text(encoding="utf-8"))
    rows = load_rows(args.rows)
    with open(args.per_question, encoding="utf-8", newline="") as f:
        per_q = {r["qid"]: {**r, "phase1_correct": as_bool(r.get("phase1_correct"))}
                 for r in csv.DictReader(f)}

    wrong = [r for r in rows if not r.get("correct") and not r.get("error")]
    wanted = {str(s) for r in wrong for s in
              list(r.get("retrieved") or []) + list(questions[r["qid"]].get("ans_ids") or [])}
    sessions: dict[str, list] = {}
    with open(args.sessions, encoding="utf-8") as f:
        for line in f:
            if '"hay_id"' not in line:
                continue
            rec = json.loads(line)
            if rec["hay_id"] in wanted:
                sessions[rec["hay_id"]] = rec["turns"]

    packets = build_packets(questions, sessions, split, args.arm, rows, per_q)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(p, ensure_ascii=False) + "\n" for p in packets)
    flags = [p["flags"] for p in packets]
    print(f"{args.arm}: {len(packets)} failed questions "
          f"({sum(p['split'] == 'evolve' for p in packets)} evolve), "
          f"sessions loaded {len(sessions)}/{len(wanted)}")
    print(f"  recall={sum(x['recall'] for x in flags)} "
          f"gt_in_block={sum(x['gt_in_block'] for x in flags)} "
          f"gt_in_full={sum(x['gt_in_full'] for x in flags)} "
          f"derived={sum(x['derived'] for x in flags)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
