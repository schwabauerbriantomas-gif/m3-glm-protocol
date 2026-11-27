#!/usr/bin/env python3
"""Label every failed question with one root cause of the taxonomy.

One chat call per packet, through the harness's own transport
(``protocol.llm.chat``: same retries, same 429 handling, same usage
accounting as the benchmark). The labeler does not answer the question; it
reads the objective flags, the reference, the model's answer and the turn
that holds the answer, and names the mechanism that let the question fail.

Resumable: a packet already in ``--out`` is not sent again. A deterministic
15 % of the packets is labelled twice so the aggregator can report the
labeler's agreement with itself.

  python -m sim.label_errors packets.flash_ladder.jsonl \\
      --out labels.flash_ladder.jsonl --model glm-5.4 --workers 4
"""
import argparse
import hashlib
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from protocol import llm
from sim import taxonomy

DOUBLE = 15  # percent of packets labelled twice


def _hash_pct(arm: str, qid: str) -> int:
    digest = hashlib.sha256(f"{arm}:{qid}".encode()).hexdigest()
    return int(digest[:12], 16) % 100


def prompt_for(packet: dict) -> str:
    case = {k: packet[k] for k in (
        "qtype", "is_abs", "question", "qdate", "gt", "model_answer",
        "phase1_answer", "escalated", "rounds", "queries", "flags", "evidence")}
    return (
        "You diagnose failures of an LLM memory-retrieval harness on LongMemEval.\n"
        "You do NOT answer the question. You classify why the harness failed.\n\n"
        "Rules:\n"
        "- cause must be one of the codes of the taxonomy.\n"
        "- answer_equivalent is true when the model's FINAL answer is correct or\n"
        "  semantically equivalent to the reference: wording, format or extra\n"
        "  detail do not matter; a missing item of a multi-item reference does.\n"
        "- Respect the objective flags. recall=false: the session holding the\n"
        "  answer was never retrieved. gt_in_block=true: the answer statement was\n"
        "  literally inside the text shown to the model. gt_in_full=true with\n"
        "  gt_in_block=false: the statement exists in the session but was cut out\n"
        "  of the window the harness showed (first turns, per-turn character cut).\n"
        "  derived=true: the reference is not stated verbatim in the answer\n"
        "  session, so it has to be computed, aggregated or paraphrased.\n"
        "- is_abs=true: the reference says the memory does not contain the answer.\n"
        "- Pick the ONE mechanism that, if fixed, would most likely have made this\n"
        "  question correct. When two apply, pick the earlier one in the pipeline.\n"
        "- proposed_edit is the smallest harness change (prompt text, retrieval\n"
        "  parameter, context formatting, escalation rule) you expect to fix this\n"
        "  cause in general. expected_gain is how many of the 500 questions of the\n"
        "  benchmark you expect that edit to fix in total (integer, 0-100).\n\n"
        f"Taxonomy:\n{taxonomy.render_taxonomy()}\n\n"
        f"Case:\n{json.dumps(case, ensure_ascii=False)}\n\n"
        "Reply with ONE JSON object only, no prose:\n"
        '{"cause": "<code>", "answer_equivalent": false, "derived_answer": false, '
        '"rationale": "<= 40 words", '
        '"proposed_edit": {"surface": "<surface>", "summary": "<= 40 words"}, '
        '"expected_gain": <int>}')


def parse_label(text: str) -> dict:
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError(f"no JSON object in reply: {text[:120]!r}")
    label = json.loads(text[start:end + 1])
    if label.get("cause") not in taxonomy.CODES:
        label["invalid_cause"] = label.get("cause")
        label["cause"] = "OTHER"
    edit = label.get("proposed_edit") or {}
    gain = label.get("expected_gain")
    label["proposed_edit"] = {"surface": str(edit.get("surface", ""))[:120],
                              "summary": str(edit.get("summary", ""))[:400]}
    label["expected_gain"] = gain if isinstance(gain, int) and 0 <= gain <= 100 else None
    label["rationale"] = str(label.get("rationale", ""))[:600]
    label["answer_equivalent"] = bool(label.get("answer_equivalent"))
    label["derived_answer"] = bool(label.get("derived_answer"))
    return label


def label_one(packet: dict, model: str, twice: bool) -> dict:
    prompt = prompt_for(packet)
    out = {"arm": packet["arm"], "qid": packet["qid"], "split": packet["split"],
           "qtype": packet["qtype"], "is_abs": packet["is_abs"],
           "flags": packet["flags"], "twice": twice}
    try:
        out["label"] = parse_label(llm.chat(prompt, max_tokens=600, temperature=0.0,
                                            thinking=False, model=model))
        if twice:
            out["label2"] = parse_label(llm.chat(prompt, max_tokens=600, temperature=0.0,
                                                 thinking=False, model=model))
    except (llm.LLMError, ValueError) as e:  # one bad packet never stops the run
        out["error"] = f"{type(e).__name__}: {e}"[:300]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("packets")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="glm-5.4")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None,
                    help="label only the first N packets (smoke test)")
    args = ap.parse_args()

    with open(args.packets, encoding="utf-8") as f:
        packets = [json.loads(line) for line in f if line.strip()]
    if args.limit:
        packets = packets[:args.limit]
    done: set[tuple[str, str]] = set()
    out_path = Path(args.out)
    if out_path.exists():
        with open(out_path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    if "error" not in r:
                        done.add((r["arm"], r["qid"]))
    todo = [p for p in packets if (p["arm"], p["qid"]) not in done]
    print(f"{len(packets)} packets, {len(done)} already labelled, {len(todo)} to go", flush=True)

    lock = threading.Lock()
    llm.reset_usage()
    errors = 0
    with open(out_path, "a", encoding="utf-8") as out, \
            ThreadPoolExecutor(max_workers=args.workers) as pool:
        def run(packet: dict) -> dict:
            return label_one(packet, args.model, _hash_pct(packet["arm"], packet["qid"]) < DOUBLE)
        for i, labelled in enumerate(pool.map(run, todo), 1):
            with lock:
                errors += "error" in labelled
                out.write(json.dumps(labelled, ensure_ascii=False) + "\n")
                out.flush()
            if i % 25 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} errors={errors} usage={llm.take_usage()}", flush=True)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
