"""Harness RSI with SIM: proposer → screen → evaluate → select → record.

Equation 1 of arXiv:2611.18856 with the memory of Equation 3. At round t the
evaluator runs the current harness H_t on the EVOLVE set; the proposer (an
LLM reading the harness code, the failed questions, the run history and —
per transfer condition — SIM) writes k candidate edits; the selector screens
them before execution and chooses among the evaluated ones. Only evolve-set
feedback reaches any of them; the held-out set is never touched here.

A candidate is accepted only when the paired evidence on the evolve set is
not explainable by noise (exact McNemar on the discordant questions, one
sided). Otherwise H_t+1 = H_t. The selected candidate — and nothing else —
is recorded in SIM with its predicted and its measured outcome.

  python -m sim.optimize --run-dir runs/sim_pilot --condition full \\
      --seed sim/seed/sim_seed_v1.json --split sim/splits/split_v1.json \\
      --questions data/questions.jsonl --haystack haystack.db \\
      --rounds 1 --k 2 --limit-evolve 60
"""
import argparse
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from protocol import config, llm
from scripts import stats
from sim import build_error_packets as bep
from sim import memory
from sim.jsonreply import first_json

ROOT = Path(__file__).resolve().parent.parent
HARNESS_FILES = ("protocol/config.py", "protocol/prompts.py", "protocol/actions.py",
                 "protocol/agent.py", "protocol/tools.py")
KNOBS = ("M3_THINKING", "M3_TEMPERATURE", "M3_MAX_ROUNDS", "M3_MAX_PROMPT_CHARS",
         "M3_BLOCK_MAX_TURNS", "M3_BLOCK_MAX_CHARS", "M3_FULL_MAX_CHARS", "M3_INITIAL_K",
         "M3_COMMIT_MAX_TOKENS", "M3_LOOP_MAX_TOKENS", "M3_LADDER_POLICY")
PACKETS_PER_ROUND = 40
CANDIDATE_JSON = (
    '{"candidates": [{"id": 1, "root_cause": "<taxonomy code or NEW: <text>", '
    '"cites_sim_entry": "<root cause of a SIM entry, or null>", "rationale": "<= 60 words", '
    '"predicted": {"fixes_questions": <int>, "risk": "<= 25 words"}, '
    '"env": {"M3_BLOCK_MAX_CHARS": "800"}, '
    '"patches": [{"file": "protocol/prompts.py", "content": "<complete new file>"}], '
    '"benchmark_specific": false}]}')


# ── harness state ────────────────────────────────────────────────────────

def snapshot(src: Path, dst: Path) -> None:
    """Copy the executable harness (protocol/ bench/ recall/) into a run directory."""
    for name in ("protocol", "bench", "recall"):
        if (src / name).exists():
            shutil.copytree(src / name, dst / name, ignore=shutil.ignore_patterns("__pycache__"),
                            dirs_exist_ok=True)


def apply_candidate(base: Path, cand: dict, workdir: Path) -> tuple[bool, str]:
    """Materialise a candidate: harness copy + env + patches. (ok, reason)."""
    shutil.rmtree(workdir, ignore_errors=True)
    snapshot(base, workdir)
    for patch in cand.get("patches") or []:
        target = patch.get("file", "")
        if not target.startswith("protocol/") or not target.endswith(".py"):
            return False, f"patch outside protocol/: {target!r}"
        if "content" in patch:  # complete replacement of the file
            content = str(patch["content"])
            dest = workdir / target
            if not dest.exists():
                return False, f"{target} does not exist in the harness"
            if content == dest.read_text(encoding="utf-8"):
                return False, f"{target}: content identical to the current file"
            dest.write_text(content, encoding="utf-8")
            continue
        diff = patch.get("diff", "")
        if not diff.strip():
            return False, f"empty diff for {target}"
        proc = subprocess.run(["git", "apply", "-"],
                              input=diff, text=True, capture_output=True, cwd=workdir, check=False)
        if proc.returncode:
            return False, f"git apply failed on {target}: {proc.stderr.strip()[:200]}"
    compile_run = subprocess.run([sys.executable, "-m", "compileall", "-q", str(workdir / "protocol")],
                                 capture_output=True, text=True, check=False)
    if compile_run.returncode:
        return False, f"does not compile: {compile_run.stderr.strip()[:200]}"
    env = {k: str(v) for k, v in (cand.get("env") or {}).items()}
    for k in env:
        if k not in KNOBS:
            return False, f"unknown knob {k}"
    return True, ""


def run_bench(workdir: Path, haystack: str, questions: Path, out: Path, env_over: dict,
              tools: str, workers: int, policy_model: str, judge_model: str) -> dict:
    """Run bench.run_bench inside `workdir`; return its summary.json."""
    out.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, **env_over, "GLM_MODEL": policy_model, "JUDGE_MODEL": judge_model}
    cmd = [sys.executable, "-m", "bench.run_bench", haystack, str(questions), str(out / "results.jsonl"),
           "--tools", tools, "--judge", "official", "--workers", str(workers),
           "--summary", str(out / "summary.json"), "--per-question", str(out / "per_question.csv")]
    with open(out / "bench.log", "w", encoding="utf-8") as log:
        proc = subprocess.run(cmd, cwd=workdir, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
    summary_path = out / "summary.json"
    if not summary_path.exists():
        raise RuntimeError(f"bench produced no summary (exit {proc.returncode}); see {out / 'bench.log'}")
    return json.loads(summary_path.read_text(encoding="utf-8"))


def verdicts(rows_path: Path) -> dict[str, bool]:
    """qid -> correct, for the questions the run answered. Rows in error are
    dropped, not counted as wrong: a candidate must not 'gain' a question the
    baseline failed to run."""
    with open(rows_path, encoding="utf-8") as f:
        return {r["qid"]: bool(r.get("correct")) for r in map(json.loads, f)
                if "qid" in r and not r.get("error")}


# ── feedback and prompts ─────────────────────────────────────────────────

def feedback_packets(rows_path: Path, questions: dict[str, dict], sessions_path: Path,
                     split: dict, arm: str, max_n: int, seed: int) -> list[dict]:
    """Compact diagnostic packets for the failed evolve questions of a run."""
    with open(rows_path, encoding="utf-8") as f:
        rows = [r for r in map(json.loads, f) if not r.get("correct") and not r.get("error")]
    wanted = {str(s) for r in rows for s in
              list(r.get("retrieved") or []) + list(questions[r["qid"]].get("ans_ids") or [])}
    sessions: dict[str, list] = {}
    with open(sessions_path, encoding="utf-8") as f:
        for line in f:
            if '"hay_id": "' not in line:
                continue
            rec = json.loads(line)
            if rec["hay_id"] in wanted:
                sessions[rec["hay_id"]] = rec["turns"]
    packets = bep.build_packets(questions, sessions, split, arm, rows, {})
    packets = random.Random(seed).sample(packets, min(max_n, len(packets)))
    compact = []
    for p in sorted(packets, key=lambda p: p["qid"]):
        flags = {k: p["flags"][k] for k in ("recall", "gt_in_block", "gt_in_full", "derived",
                                            "gt_turn_index")}
        compact.append({"qid": p["qid"], "qtype": p["qtype"], "is_abs": p["is_abs"],
                        "question": p["question"][:240], "gt": p["gt"][:120],
                        "model_answer": p["model_answer"][:240],
                        "escalated": p["escalated"], "flags": flags})
    return compact


def objective_counts(rows_path: Path) -> dict[str, int]:
    with open(rows_path, encoding="utf-8") as f:
        rows = [r for r in map(json.loads, f) if not r.get("correct") and not r.get("error")]
    return {"failed": len(rows), "escalated": sum(1 for r in rows if r.get("escalated")),
            "phase1_right_final_wrong": sum(1 for r in rows if r.get("phase1_correct") is True)}


def harness_text(harness_dir: Path) -> str:
    return "\n\n".join(f"### {name}\n```python\n{(harness_dir / name).read_text(encoding='utf-8')}\n```"
                       for name in HARNESS_FILES)


def proposer_prompt(harness_dir: Path, sim_text: str, history: list[dict], counts: dict,
                    packets: list[dict], k: int, cfg: dict) -> str:
    knobs = ", ".join(f"{n}={cfg[n]}" for n in
                      ("thinking", "temperature", "max_rounds", "max_prompt_chars", "block_max_turns",
                       "block_max_chars", "full_max_chars", "initial_k", "commit_max_tokens",
                       "loop_max_tokens", "ladder_policy"))
    sim_block = sim_text or "(no memory available in this condition)"
    hist = json.dumps(history[-30:], ensure_ascii=False) if history else "[]"
    return (
        "You are the proposer of a harness optimizer (arXiv:2611.18856). A frozen policy "
        "model answers LongMemEval questions inside the harness below; the harness decides "
        "the context, the tools and the execution flow. You edit the HARNESS, never the model.\n\n"
        "Harness code (protocol/):\n"
        f"{harness_text(harness_dir)}\n\n"
        f"Current knob values: {knobs}. Knobs are environment variables (protocol/config.py).\n\n"
        "Self-Improvement Memory (root causes and, when present, earlier attempts with their "
        "predicted and OBSERVED outcomes — an attempt that regressed is recorded as such):\n"
        f"{sim_block}\n\n"
        "Run history so far (accepted and rejected candidates with their evolve scores):\n"
        f"{hist}\n\n"
        f"This round's feedback on the evolve set: {json.dumps(counts)}. Failed questions "
        "(objective flags computed from the run: recall = answer session retrieved; "
        "gt_in_block = answer statement was inside the shown text; gt_in_full without "
        "gt_in_block = statement exists in the session but was cut out; derived = reference "
        "not stated verbatim; is_abs = reference says the memory lacks the answer):\n"
        f"{json.dumps(packets, ensure_ascii=False)}\n\n"
        f"Propose {k} candidate edits. Rules:\n"
        "- Each candidate addresses ONE root cause and cites the SIM entry it continues, or "
        "names a new one. Use what earlier attempts observed.\n"
        "- Prefer the smallest general change: a knob value (env). For code, give the COMPLETE "
        "new file in patches[].content (one protocol/*.py file per patch); unified diffs with "
        "wrong hunk counts are rejected before execution. Never hardcode answers, question ids "
        "or benchmark text: the selector rejects benchmark-specific edits.\n"
        "- Predict concretely how many of the evolve questions the edit fixes, and name its "
        "main regression risk.\n"
        f"- Reply with ONE JSON object only: {CANDIDATE_JSON}")


def parse_candidates(text: str, k: int) -> list[dict]:
    cands = [c for c in first_json(text).get("candidates") or [] if isinstance(c, dict)]
    out = []
    for i, c in enumerate(cands[:k], 1):
        c["id"] = i  # sequential integers: the model's own ids ("3.5", duplicates) are not trusted
        c["env"] = {str(a): str(b) for a, b in (c.get("env") or {}).items()}
        c["patches"] = [p for p in (c.get("patches") or []) if isinstance(p, dict)]
        out.append(c)
    return out


def screen_prompt(cand: dict, sim_text: str) -> str:
    return (
        "You are the selector of a harness optimizer (arXiv:2611.18856). Screen ONE proposed "
        "edit BEFORE it is executed. Reject it when: it is benchmark-specific (hardcodes "
        "answers, question ids or benchmark text); it contradicts what the memory records "
        "(the same root cause already tried this way and regressed); its diff does not do "
        "what the rationale says; or its regression risk is not addressed. Weigh performance "
        "expectation, complexity, domain specificity and regression risk.\n\n"
        f"Memory:\n{sim_text or '(none)'}\n\n"
        f"Candidate:\n{json.dumps(cand, ensure_ascii=False)}\n\n"
        'Reply with ONE JSON object only: {"accept": true, "reason": "<= 40 words"}')


def parse_screen(text: str) -> tuple[bool, str]:
    try:
        d = first_json(text)
    except ValueError as e:
        return False, f"unparseable screen: {e}"
    return bool(d.get("accept")), str(d.get("reason", ""))[:300]


# ── decision ─────────────────────────────────────────────────────────────

def paired(base: dict[str, bool], cand: dict[str, bool]) -> dict:
    """Paired comparison of a candidate against the current harness on the
    questions both answered. One-sided exact p for 'candidate is better'."""
    common = sorted(set(base) & set(cand))
    a = [base[q] for q in common]
    b = [cand[q] for q in common]
    lost, gained, p2 = stats.mcnemar_exact(a, b)
    diff, lo, hi = stats.paired_difference(a, b)
    return {"n_common": len(common), "gained": gained, "lost": lost, "delta_pp": round(diff, 2),
            "ci95": [round(lo, 2), round(hi, 2)], "p_one_sided": round(p2 / 2 if gained > lost else 1 - p2 / 2, 4)}


def pooled_p(gained: int, lost: int) -> float:
    """One-sided exact binomial on the discordant pairs of all rollouts pooled."""
    n = gained + lost
    return 1.0 if n == 0 else min(1.0, sum(math.comb(n, i) for i in range(lost + 1)) / 2 ** n)


def decide(results: list[tuple[dict, dict, dict]], alpha: float, replicas: dict | None = None,
           require_replica: bool = False) -> tuple[dict | None, dict]:
    """results = [(candidate, summary, paired rollout 1)], replicas = {id: paired rollout 2}.

    Without replication a candidate passes on one rollout (Δ > 0, p < alpha).
    With replication required, only replicated candidates pass, Δ must be > 0 in
    EVERY rollout and the pooled one-sided p must beat alpha: ~10 % of the
    questions flip between two runs of the same harness, so one rollout cannot
    separate a small gain from noise."""
    replicas = replicas or {}
    scored = []
    for cand, summary, p1 in results:
        if summary.get("errors", 1) != 0 or p1["n_common"] == 0:
            continue
        rollouts = [p1] + ([replicas[cand["id"]]] if cand["id"] in replicas else [])
        gained, lost = sum(r["gained"] for r in rollouts), sum(r["lost"] for r in rollouts)
        scored.append((cand, rollouts, {
            "gained": gained, "lost": lost, "net": gained - lost, "n_rollouts": len(rollouts),
            "delta_pp_mean": round(sum(r["delta_pp"] for r in rollouts) / len(rollouts), 2),
            "all_positive": all(r["delta_pp"] > 0 for r in rollouts),
            "p_one_sided": round(pooled_p(gained, lost), 4)}))
    if require_replica:
        passing = [s for s in scored if s[2]["n_rollouts"] >= 2 and s[2]["all_positive"]
                   and s[2]["p_one_sided"] < alpha]
    else:
        passing = [s for s in scored if s[2]["all_positive"] and s[2]["p_one_sided"] < alpha]
    considered = [s[2] for s in scored]
    if not passing:
        return None, {"decision": "keep", "reason": "no candidate beat the harness beyond noise",
                      "considered": considered}
    best = max(passing, key=lambda s: (s[2]["net"], -s[2]["p_one_sided"]))
    return best[0], {"decision": "accept", "chosen": best[0]["id"], "paired": best[2],
                     "rollouts": best[1], "considered": considered}


COMPACT_RETRY = (
    "\n\nIMPORTANT: your previous reply was cut off before the JSON closed, so it was discarded. "
    "Answer again with the same candidates, but compact: env knobs and unified diffs only; for a "
    "file edit give just the changed function(s) as a diff, never the whole file; keep each "
    "rationale under 60 words.")


# ── main loop ────────────────────────────────────────────────────────────

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--condition", choices=memory.CONDITIONS, default="full")
    ap.add_argument("--seed", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--questions", required=True)
    ap.add_argument("--sessions", required=True)
    ap.add_argument("--haystack", required=True)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--limit-evolve", type=int, default=None)
    ap.add_argument("--policy-model", default="glm-5.3-flash")
    ap.add_argument("--judge-model", default="glm-5.4")
    ap.add_argument("--optimizer-model", default="glm-5.4")
    ap.add_argument("--tools", default="ladder")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--replicate-finalists", type=int, default=1,
                    help="replicate the M best candidates; accepted only with a positive delta in "
                         "every rollout and pooled p < alpha (0 disables)")
    ap.add_argument("--env", action="append", default=[], metavar="K=V",
                    help="initial knob override for H_0 (continue from an accepted harness)")
    ap.add_argument("--max-tokens", type=int, default=16000, help="output budget of the proposer")
    args = ap.parse_args()

    run = Path(args.run_dir)
    run.mkdir(parents=True, exist_ok=True)
    ledger_path = run / "ledger.jsonl"
    ledger = [json.loads(line) for line in ledger_path.read_text(encoding="utf-8").splitlines() if line.strip()] \
        if ledger_path.exists() else []
    start_round = len(ledger)

    split = json.loads(Path(args.split).read_text(encoding="utf-8"))
    with open(args.questions, encoding="utf-8") as f:
        questions = {q["qid"]: q for q in map(json.loads, f)}
    evolve = sorted(split["evolve"])
    if args.limit_evolve:
        evolve = sorted(random.Random(split["seed"]).sample(evolve, args.limit_evolve))
    qfile = run / "questions.evolve.jsonl"
    with open(qfile, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(questions[q], ensure_ascii=False) + "\n" for q in evolve)

    sim = memory.load(args.seed)
    sim_path = run / "sim.json"
    if sim_path.exists():
        sim = memory.load(sim_path)
    memory.save(sim, sim_path)
    history = [{"round": e["round"], "id": c["id"], "root_cause": c.get("root_cause"),
                "env": c.get("env"), "rationale": (c.get("rationale") or "")[:200], **c.get("outcome", {})}
               for e in ledger for c in e.get("candidates", [])]
    env_over: dict[str, str] = {}
    for kv in args.env:
        k, v = kv.split("=", 1)
        if k not in KNOBS:
            raise SystemExit(f"unknown knob in --env: {k}")
        env_over[k] = v
    # a resumed run continues from the harness the ledger accepted, not from H_0
    for e in ledger:
        if e.get("decision", {}).get("decision") == "accept":
            chosen = next(c for c in e["candidates"] if c["id"] == e["decision"]["chosen"])
            env_over.update(chosen["env"])

    def latest_rows() -> Path | None:
        """Rows of the latest evaluation of the harness the loop is standing on."""
        if not ledger:
            return None
        e = ledger[-1]
        if e.get("decision", {}).get("decision") == "accept":
            return run / f"r{e['round']:02d}" / f"c{e['decision']['chosen']}" / "results.jsonl"
        return run / f"r{e['round']:02d}" / "h" / "results.jsonl"

    prev_verdicts: dict[str, bool] | None = None
    prev_summary: dict = {}
    if latest_rows() and latest_rows().exists():
        prev_verdicts = verdicts(latest_rows())

    for t in range(start_round, args.rounds):
        rdir = run / f"r{t:02d}"
        rdir.mkdir(exist_ok=True)
        harness_dir = run / f"harness_r{t:02d}"
        if not harness_dir.exists():
            prev = run / f"harness_r{t - 1:02d}" if t else None
            snapshot(prev or ROOT, harness_dir)
        # 1. propose first, on the feedback of the latest evaluation of THIS harness: a failed
        #    proposal must not cost an evaluation of H_t
        feedback_rows = latest_rows() if t else None
        if feedback_rows is None or not feedback_rows.exists():
            hdir = rdir / "h"
            if not ((hdir / "summary.json").exists() and prev_verdicts is not None):
                run_bench(harness_dir, args.haystack, qfile, hdir, env_over, args.tools, args.workers,
                          args.policy_model, args.judge_model)
            feedback_rows = hdir / "results.jsonl"
            prev_verdicts = verdicts(feedback_rows)
        counts = objective_counts(feedback_rows)
        packets = feedback_packets(feedback_rows, questions, Path(args.sessions), split,
                                   f"r{t:02d}", PACKETS_PER_ROUND, split["seed"] + t)
        sim_text = memory.render(sim, args.condition)
        knobs = {**config.cfg(), **env_over}
        prompt = proposer_prompt(harness_dir, sim_text, history, counts, packets, args.k, knobs)
        candidates = []
        for attempt, (budget, temp, extra) in enumerate(((args.max_tokens, 0.2, ""),
                                                         (args.max_tokens, 0.0, COMPACT_RETRY),
                                                         (7000, 0.0, COMPACT_RETRY)), 1):
            try:
                candidates = parse_candidates(llm.chat(prompt + extra, max_tokens=budget, temperature=temp,
                                                       thinking=False, model=args.optimizer_model), args.k)
                break
            except (llm.LLMError, ValueError) as e:
                print(f"[r{t:02d}] proposer failed (attempt {attempt}): {e}", flush=True)

        # 2. evaluate H_t on the evolve set, in the same hour as its candidates
        hdir = rdir / "h"
        if candidates and not ((hdir / "summary.json").exists() and prev_verdicts is not None):
            run_bench(harness_dir, args.haystack, qfile, hdir, env_over, args.tools, args.workers,
                      args.policy_model, args.judge_model)
            prev_verdicts = verdicts(hdir / "results.jsonl")
        if not candidates:
            prev_verdicts = verdicts(feedback_rows)
        summary_rows = hdir if candidates and (hdir / "summary.json").exists() else feedback_rows
        summary_path = (summary_rows / "summary.json") if summary_rows.is_dir() \
            else summary_rows.with_name("summary.json")
        prev_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        print(f"[r{t:02d}] harness: {prev_summary['correct']}/{prev_summary['judged']} correct "
              f"on evolve; feedback {counts}; {len(candidates)} candidates", flush=True)

        entry = {"round": t, "harness_score": prev_summary["correct"], "harness_judged": prev_summary["judged"],
                 "harness_code": prev_summary["config"].get("code"), "feedback": counts, "candidates": []}

        # 3. screen (static, then LLM) and 4. evaluate what passed
        results = []
        for cand in candidates:
            rec = {"id": cand["id"], "root_cause": cand.get("root_cause"),
                   "cites_sim_entry": cand.get("cites_sim_entry"), "env": cand.get("env"),
                   "patches": [p.get("file") for p in cand["patches"]],
                   "rationale": (cand.get("rationale") or "")[:400], "predicted": cand.get("predicted")}
            workdir = Path(tempfile.mkdtemp(prefix=f"simcand_r{t}_", dir=str(run)))
            ok, reason = apply_candidate(harness_dir, cand, workdir)
            try:
                shutil.rmtree(workdir, ignore_errors=True)
            except OSError:
                pass
            if ok:
                ok, reason = parse_screen(llm.chat(screen_prompt(cand, sim_text), max_tokens=300,
                                                    temperature=0.0, thinking=False,
                                                    model=args.optimizer_model))
            if not ok:
                rec["outcome"] = {"status": "rejected", "reason": reason}
                entry["candidates"].append(rec)
                print(f"[r{t:02d}] candidate {cand['id']} rejected: {reason}", flush=True)
                continue
            cdir = rdir / f"c{cand['id']}"
            workdir = cdir / "harness"
            ok, reason = apply_candidate(harness_dir, cand, workdir)
            if not ok:
                rec["outcome"] = {"status": "rejected", "reason": reason}
                entry["candidates"].append(rec)
                continue
            try:
                summary = run_bench(workdir, args.haystack, qfile, cdir, {**env_over, **cand["env"]},
                                    args.tools, args.workers, args.policy_model, args.judge_model)
            except RuntimeError as e:
                rec["outcome"] = {"status": "failed", "reason": str(e)[:300]}
                entry["candidates"].append(rec)
                print(f"[r{t:02d}] candidate {cand['id']} failed: {e}", flush=True)
                continue
            p = paired(prev_verdicts, verdicts(cdir / "results.jsonl"))
            rec["outcome"] = {"status": "evaluated", "score": summary["correct"], "errors": summary["errors"],
                              "code": summary["config"].get("code"), **p}
            entry["candidates"].append(rec)
            results.append((cand, summary, p))
            print(f"[r{t:02d}] candidate {cand['id']} {summary['correct']}/{summary['judged']} "
                  f"Δ{p['delta_pp']:+.2f}pp (gained {p['gained']}, lost {p['lost']}, p1={p['p_one_sided']})",
                  flush=True)
            history.append({"round": t, "id": cand["id"], "root_cause": cand.get("root_cause"),
                            "env": cand.get("env"), "rationale": rec["rationale"], **rec["outcome"]})

        # 4b. replicate the finalists (best M by single-rollout net gain, positive delta only)
        replicas: dict[int, dict] = {}
        if args.replicate_finalists and results:
            ranked = sorted((r for r in results if r[1].get("errors", 1) == 0),
                            key=lambda r: r[2]["gained"] - r[2]["lost"], reverse=True)
            for cand, _summary, p1 in ranked[:args.replicate_finalists]:
                if p1["delta_pp"] <= 0:
                    continue
                rdir2 = rdir / f"c{cand['id']}_replica"
                workdir2 = rdir2 / "harness"
                ok, reason = apply_candidate(harness_dir, cand, workdir2)
                if not ok:
                    raise SystemExit(f"finalist cannot be materialised a second time: {reason}")
                if not (rdir2 / "summary.json").exists():
                    run_bench(workdir2, args.haystack, qfile, rdir2, {**env_over, **cand["env"]},
                              args.tools, args.workers, args.policy_model, args.judge_model)
                p2 = paired(prev_verdicts, verdicts(rdir2 / "results.jsonl"))
                replicas[cand["id"]] = p2
                next(c for c in entry["candidates"] if c["id"] == cand["id"])["outcome"]["replica"] = p2
                print(f"[r{t:02d}] replica of candidate {cand['id']}: Δ{p2['delta_pp']:+.2f}pp "
                      f"(gained {p2['gained']}, lost {p2['lost']})", flush=True)

        # 5. select
        chosen, decision = decide(results, args.alpha, replicas, require_replica=bool(args.replicate_finalists))
        entry["decision"] = decision
        if chosen is None:
            print(f"[r{t:02d}] decision: keep harness ({decision['reason']})", flush=True)
        else:
            out = next(c["outcome"] for c in entry["candidates"] if c["id"] == chosen["id"])
            nxt = run / f"harness_r{t + 1:02d}"
            ok, reason = apply_candidate(harness_dir, chosen, nxt)
            if not ok:
                raise SystemExit(f"accepted candidate cannot be materialised: {reason}")
            env_over.update(chosen["env"])
            prev_verdicts = verdicts(rdir / f"c{chosen['id']}" / "results.jsonl")
            memory.record(sim, str(chosen.get("root_cause")), {
                "modification": json.dumps({"env": chosen["env"], "patches": chosen["patches"]},
                                           ensure_ascii=False)[:4000],
                "rationale": (chosen.get("rationale") or "")[:800],
                "predicted": chosen.get("predicted") or {},
                "observed": {**{k: out[k] for k in ("score", "gained", "lost", "delta_pp", "p_one_sided")},
                             "pooled": decision["paired"], "rollouts": decision["rollouts"]},
                "provenance": {"benchmark": "LongMemEval-S evolve", "policy": args.policy_model,
                               "round": t, "code": out["code"]}}, title=str(chosen.get("root_cause")))
            memory.save(sim, sim_path)
            print(f"[r{t:02d}] decision: ACCEPT candidate {chosen['id']} "
                  f"(pooled net {decision['paired']['net']:+d}, Δ̄ {decision['paired']['delta_pp_mean']:+.2f}pp, "
                  f"p1={decision['paired']['p_one_sided']}, {decision['paired']['n_rollouts']} rollouts); "
                  "recorded in SIM", flush=True)
        with open(ledger_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(f"done: {len(ledger) + args.rounds - start_round} rounds, ledger {ledger_path}, SIM {sim_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
