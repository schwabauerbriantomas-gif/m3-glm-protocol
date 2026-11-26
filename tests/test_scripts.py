"""scripts/: statistics against closed forms, the publisher's refusals, the
re-judge loop with a fake judge, a toy run counted by hand — and the law that
the published tables are this repository's own output over its own artifacts."""
from __future__ import annotations

import contextlib
import importlib
import io
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

publish_run = importlib.import_module("publish_run")
rejudge = importlib.import_module("rejudge")
report_results = importlib.import_module("report_results")
stats = importlib.import_module("stats")

from bench import run_bench

PUBLISHED = ROOT / "results" / "2026-11-26"
Z2 = 1.96 ** 2


def toy_dir(root: str, code: str = "abc123", rejudged=None) -> Path:
    """A run directory as the runner leaves it: three rows, one summary, one CSV."""
    rows = [
        {"qid": "q1", "correct": True, "escalated": False, "answer": "A"},
        {"qid": "q2", "correct": False, "escalated": True, "phase1_correct": True,
         "phase1_answer": "A", "answer": "B"},
        {"qid": "q3", "correct": True, "escalated": True, "phase1_correct": False,
         "phase1_answer": "C", "answer": "A"},
    ]
    d = Path(root)
    d.mkdir(parents=True, exist_ok=True)
    (d / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (d / "summary.json").write_text(json.dumps(
        {"config": {"code": code}, "errors": 0, "judged": len(rows),
         "correct": sum(r["correct"] for r in rows)}), encoding="utf-8")
    (d / "per_question.csv").write_text(
        "qid,correct\n" + "".join(f"{r['qid']},{r['correct']}\n" for r in rows), encoding="utf-8")
    if rejudged is not None:
        (d / "rejudged.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rejudged),
                                          encoding="utf-8")
    return d


# ---- statistics: closed forms, not reference implementations -----------------

def test_wilson_bounds_hit_their_closed_forms_at_the_edges():
    lo, hi = stats.wilson(0, 10)
    assert lo == 0 and abs(hi - 100 * Z2 / (10 + Z2)) < 1e-9
    lo, hi = stats.wilson(10, 10)
    assert abs(lo - 100 * 10 / (10 + Z2)) < 1e-9 and hi == 100


def test_wilson_is_symmetric_and_stays_inside_the_scale():
    for n in (1, 5, 10, 500):
        for k in range(n + 1):
            lo, hi = stats.wilson(k, n)
            assert 0 <= lo <= 100 * k / n <= hi <= 100
            assert abs(lo + stats.wilson(n - k, n)[1] - 100) < 1e-9


def test_wilson_shrinks_with_more_evidence_at_the_same_rate():
    small = stats.wilson(5, 10)
    large = stats.wilson(250, 500)
    assert (small[1] - small[0]) > 4 * (large[1] - large[0])


def test_mcnemar_counts_only_the_discordant_pairs():
    assert stats.mcnemar_exact([True] * 5 + [False] * 5, [False] * 10) == (5, 0, 0.0625)
    a = [True] * 6 + [False] * 14
    b = [False] * 6 + [True] * 2 + [False] * 12
    assert stats.mcnemar_exact(a, b) == (6, 2, 0.2890625)   # 2 * (1 + 8 + 28) / 256
    same = [True, False, True, True]
    assert stats.mcnemar_exact(same, list(same)) == (0, 0, 1.0)


def test_paired_difference_is_b_minus_a_over_all_questions():
    a = [True] * 3 + [False] * 7
    b = [False] * 3 + [True] + [False] * 6
    diff, lo, hi = stats.paired_difference(a, b)
    assert (diff, round(lo, 6), round(hi, 6)) == (-20.0, -59.2, 19.2)
    assert stats.paired_difference([], []) == (0.0, 0.0, 0.0)


def test_cohen_kappa_agrees_with_its_definition():
    mixed = [True, True, True, False, False, False]
    assert stats.cohen_kappa(mixed, list(mixed)) == 1.0
    assert stats.cohen_kappa(mixed, [not x for x in mixed]) == -1.0
    assert abs(stats.cohen_kappa(mixed, [True, True, False, False, False, False]) - 2 / 3) < 1e-12
    assert stats.cohen_kappa([True] * 4, [True] * 4) == 1.0   # no chance-corrected room


# ---- publisher: everything that can refuse, refuses before writing ----------

def test_publish_accepts_a_clean_run_and_copies_it_untouched():
    tmp = tempfile.mkdtemp()
    try:
        run = toy_dir(tmp + "/run")
        assert publish_run.problems(run, "abc123") == []
        real = run_bench.code_hash
        run_bench.code_hash = lambda: "abc123"
        try:
            rc = publish_run.main([str(run), "--arm", "toy", "--dest", tmp + "/out"])
            again = [str(run), "--arm", "toy", "--dest", tmp + "/out"]
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                twice = publish_run.main(again)
            assert publish_run.main(again + ["--overwrite"]) == 0
        finally:
            run_bench.code_hash = real
        assert rc == 0
        assert twice == 2 and "already published" in err.getvalue()   # never twice silently
        assert sorted(p.name for p in Path(tmp + "/out").iterdir()) == [
            "per_question.toy.csv", "rows.toy.jsonl", "summary.toy.json"]
        assert (Path(tmp + "/out") / "rows.toy.jsonl").read_bytes() == \
            (run / "results.jsonl").read_bytes()
    finally:
        shutil.rmtree(tmp)


def test_publish_refuses_a_run_made_by_other_code():
    tmp = tempfile.mkdtemp()
    try:
        problems = publish_run.problems(toy_dir(tmp, code="000000"), "abc123")
        assert len(problems) == 1 and "'000000'" in problems[0] and "'abc123'" in problems[0]
    finally:
        shutil.rmtree(tmp)


def test_publish_refuses_error_rows_even_when_the_summary_claims_none():
    tmp = tempfile.mkdtemp()
    try:
        run = toy_dir(tmp)
        with open(run / "results.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"qid": "q9", "error": "EmptyAnswer: HTTP 429"}) + "\n")
        problems = publish_run.problems(run, "abc123")
        assert any("error rows: 1" in p for p in problems)
    finally:
        shutil.rmtree(tmp)


def test_publish_refuses_files_that_disagree():
    tmp = tempfile.mkdtemp()
    try:
        run = toy_dir(tmp)
        (run / "per_question.csv").write_text("qid,correct\nq1,True\nq2,True\nq3,True\n",
                                             encoding="utf-8")
        problems = publish_run.problems(run, "abc123")
        assert any("disagree" in p for p in problems)
    finally:
        shutil.rmtree(tmp)


def test_publish_refuses_a_rejudge_of_another_run():
    tmp = tempfile.mkdtemp()
    try:
        foreign = [{"qid": "q1", "correct": True, "correct_primary": False},
                   {"qid": "q2", "correct": False, "correct_primary": True},
                   {"qid": "q3", "correct": True, "correct_primary": True}]
        problems = publish_run.problems(toy_dir(tmp, rejudged=foreign), "abc123")
        assert any("rejudged.jsonl does not carry the original verdicts" in p for p in problems)
    finally:
        shutil.rmtree(tmp)


def test_publish_reports_credential_looking_strings_by_position():
    hits = publish_run.credential_hits({"a.csv": "qid,correct\nq1,True\n",
                                       "b.txt": "password: abcdefghijklmnop\n",
                                       "c.txt": "Authorization: Bearer qwertyuiopasdfghjkl\n"})
    assert hits == ["b.txt:0", "c.txt:15"]
    assert publish_run.credential_hits({"rows.jsonl": json.dumps(
        {"prompt_tokens": 4676, "completion_tokens": 103, "answer": "Business Administration"})}) == []


def test_publish_writes_nothing_when_refused():
    tmp = tempfile.mkdtemp()
    try:
        run = toy_dir(tmp + "/run")
        (run / "per_question.csv").write_text("x,sk-ABCDEFGHIJKLMNOPQRSTUVWX\n", encoding="utf-8")
        rc = publish_run.main([str(run), "--arm", "toy", "--dest", tmp + "/out"])
        assert rc == 2
        assert not Path(tmp + "/out").exists()
    finally:
        shutil.rmtree(tmp)


# ---- re-judge: fake judge, resume, the streak stop --------------------------

QUESTIONS = [{"qid": f"q{i}", "question": f"Q{i}?", "answer": "right"} for i in range(1, 11)]


def write_jsonl(path: Path, rows) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def test_rejudge_keeps_the_original_verdict_and_resumes():
    tmp = Path(tempfile.mkdtemp())
    try:
        rows = []
        for i in range(1, 11):
            row = {"qid": f"q{i}", "correct": i % 2 == 0,
                   "answer": "right" if i % 3 else "wrong", "escalated": i % 3 == 0}
            if row["escalated"]:              # the runner logs phase 1 only if phase 2 ran
                row.update(phase1_correct=True, phase1_answer="wrong")
            rows.append(row)
        rows_path = write_jsonl(tmp / "pub" / "rows.toy.jsonl", rows)
        questions_path = write_jsonl(tmp / "questions.jsonl", QUESTIONS)
        calls = []

        def fake(question, answer):
            calls.append(question["qid"])
            if question["qid"] == "q4" and calls.count("q4") == 1:
                raise RuntimeError("HTTP 429")
            return answer == "right"

        out, missing = rejudge.rejudge(rows_path, questions_path, "judge-x", workers=2,
                                       judge_fn=fake, retry_wait=0)
        assert out == tmp / "pub" / "rejudged.toy.jsonl" and missing == 0
        assert calls.count("q4") == 2                      # failed once, retried once
        again = {r["qid"]: r for r in (json.loads(l) for l in out.read_text().splitlines())}
        assert len(again) == 10
        for row in rows:
            assert again[row["qid"]]["correct_primary"] == row["correct"]
            assert again[row["qid"]]["correct"] == (row["answer"] == "right")
            assert again[row["qid"]]["rejudge_model"] == "judge-x"
            if row["escalated"]:                           # phase 1 was re-judged too
                assert again[row["qid"]]["phase1_correct"] is False
                assert again[row["qid"]]["phase1_correct_primary"] is row["phase1_correct"]
            else:
                assert "phase1_correct" not in again[row["qid"]]
        before = len(calls)
        _, missing = rejudge.rejudge(rows_path, questions_path, "judge-x", workers=2,
                                     judge_fn=fake, retry_wait=0)
        assert missing == 0 and len(calls) == before        # nothing left to do
    finally:
        shutil.rmtree(tmp)


def test_rejudge_stops_after_five_failures_in_a_row():
    tmp = Path(tempfile.mkdtemp())
    try:
        rows = [{"qid": f"q{i}", "correct": True, "answer": "a"} for i in range(1, 11)]
        rows_path = write_jsonl(tmp / "run" / "results.jsonl", rows)
        questions_path = write_jsonl(tmp / "questions.jsonl", QUESTIONS)
        calls = []

        def down(question, answer):
            calls.append(question["qid"])
            raise RuntimeError("HTTP 429")

        out, missing = rejudge.rejudge(rows_path, questions_path, "judge-x", workers=1,
                                       judge_fn=down, retry_wait=0)
        assert out == tmp / "run" / "rejudged.jsonl"
        assert missing == 10 and len(calls) == 5           # stopped, did not burn the rest
    finally:
        shutil.rmtree(tmp)


def test_agreement_counts_match_the_four_cells():
    a = rejudge.agreement([True, True, True, False, False],
                          [True, False, False, True, False])
    assert (a["both_yes"], a["only_primary"], a["only_other"], a["both_no"]) == (1, 2, 1, 1)
    assert a["agreement"] == 40.0 and a["primary"] == 3 and a["other"] == 2


# ---- report: a toy run counted by hand ---------------------------------------

def toy_row(qid, correct, escalated, phase1_correct=None, **extra):
    row = {"qid": qid, "correct": correct, "escalated": escalated, "answer": "a",
           "prompt_tokens": 100, "completion_tokens": 10, "calls": 2, "latency_s": 1.0,
           "rounds": 1, "queries": [], "retrieved": ["s1"], "prompt_chars": 1000}
    row.update(extra)
    if escalated:
        row["phase1_correct"] = phase1_correct
        row["phase1_answer"] = "b"
    return row


def toy_arm(directory: Path, name: str, tools: str, rows, code="abc123"):
    write_jsonl(directory / f"rows.{name}.jsonl", rows)
    (directory / f"summary.{name}.json").write_text(json.dumps(
        {"config": {"model": "m1", "tools": tools, "code": code}, "errors": 0,
         "recall_at_k": {"hit": 4, "n": 5}, "keep_refusal": {"questions": 0}}), encoding="utf-8")


def test_report_counts_a_toy_run_by_hand():
    tmp = Path(tempfile.mkdtemp())
    try:
        #            q1 right, no phase 2 | q2 phase-1 wrong -> right (rescue)
        #            q3 phase-1 right -> wrong (regression) | q4 unanswerable, wrong
        #            q5 phase-1 right -> right
        toy_arm(tmp, "toy_ladder", "ladder", [
            toy_row("q1", True, False), toy_row("q2", True, True, False, model_answered=True,
                                                rounds=2, queries=[["lex", "x"], ["search", "y"]]),
            toy_row("q3", False, True, True, rounds=3, queries=[["full", "z"]]),
            toy_row("q4_abs", False, False), toy_row("q5", True, True, True)])
        # same model, tools on every question; phase 1 alone gets q1 wrong here
        toy_arm(tmp, "toy_always", "always", [
            toy_row("q1", True, True, False), toy_row("q2", False, True, False),
            toy_row("q3", True, True, True), toy_row("q4_abs", False, True, False),
            toy_row("q5", True, True, True)])
        out = report_results.report(tmp, None)
        ladder = report_results.stats(report_results.Arm("toy_ladder", tmp), None)
        assert (ladder["correct"], ladder["escalated"], ladder["rescues"], ladder["regressions"],
                ladder["p1_only"], ladder["p1_judged"], ladder["rule_wrong"]) == (3, 3, 1, 1, 3, 3, 1)
        assert (ladder["abs_correct"], ladder["abs_n"], ladder["wrong_answerable"],
                ladder["loop_answered"], ladder["rounds_median"], ladder["at_cap"]) == (0, 1, 1, 1, 2, 0)
        assert ladder["tool_calls"] == {"full": 1, "lex": 1, "search": 1}
        assert "| m1, ladder | 5 | 0 | 3 = 60.0% | 23.1–88.2 | 3 (60%) | 1 / 1 | 3 = 60% | 100, 100 |" in out
        assert "| m1, always | 5 | 0 | 3 = 60.0% |" in out
        # the only pair that differs in one thing: same model, other tools
        assert "| m1: ladder (A) vs always (B) | 3 / 3 | 1 / 1 | +0.0 pp |" in out
        assert out.count("| 1.000 |") == 1 and "| CROSS-JUDGE |" not in out
        # phase 1 alone: [right, wrong, right, wrong, right] vs [wrong, wrong, right, wrong, right]
        assert "ladder` (3) vs `always` (2) for m1: 1 of 5 verdicts flipped" in out
        assert "refusal-signature precision 1/3 = 33.3%, against a base rate of 2/5 = 40%" in out
        assert "n/a (every question escalated: the signature is not a trigger here)" in out
        assert "answer session in the top-5 for n/a (needs --questions)" in out
    finally:
        shutil.rmtree(tmp)


def test_report_refuses_arms_from_different_code():
    tmp = Path(tempfile.mkdtemp())
    try:
        toy_arm(tmp, "a", "ladder", [toy_row("q1", True, False)])
        toy_arm(tmp, "b", "always", [toy_row("q1", True, True, True)], code="other")
        try:
            report_results.report(tmp, None)
        except SystemExit as e:
            assert "different code digests" in str(e)
        else:
            raise AssertionError("arms from different code were reported side by side")
    finally:
        shutil.rmtree(tmp)


# ---- the law: the published tables are this script's output ------------------

def test_published_tables_are_this_scripts_output():
    markers = {"| TABLE |", "| PAIRED |", "| DETAIL |", "| CROSS-JUDGE |",
               "| PAIRED under the second judge |"}
    lines = [l for l in report_results.report(PUBLISHED, None).splitlines()
             if l.startswith("|") and l not in markers]
    assert len(lines) >= 24   # 4 arms: 6 + 6 table lines, 6 cross-judged, 6 under the second judge
    text = (ROOT / "results" / "RESULTS.md").read_text(encoding="utf-8")
    missing = [l for l in lines if l not in text]
    assert not missing, f"{len(missing)} table lines of the script are not in RESULTS.md: {missing[0]}"


def test_published_headline_numbers():
    out = report_results.report(PUBLISHED, None)
    for fragment in (
            "| glm-5.3-flash, ladder | 500 | 0 | 392 = 78.4% | 74.6–81.8 | 16 (3.2%) | 2 / 1 | 391 = 78.2% |",
            "| glm-5.4, ladder | 500 | 0 | 400 = 80.0% | 76.3–83.3 | 19 (3.8%) | 3 / 4 | 401 = 80.2% |",
            "| glm-5.3-flash, always | 500 | 0 | 401 = 80.2% | 76.5–83.5 | 500 (100%) | 48 / 35 | 388 = 77.6% |",
            "| glm-5.4, always | 500 | 0 | 402 = 80.4% | 76.7–83.6 | 500 (100%) | 40 / 40 | 402 = 80.4% |",
            "| ladder: glm-5.3-flash (A) vs glm-5.4 (B) | 392 / 400 | 19 / 27 | +1.6 pp | −1.1 to +4.3 | 0.302 |",
            "| always: glm-5.3-flash (A) vs glm-5.4 (B) | 401 / 402 | 31 / 32 | +0.2 pp | −2.9 to +3.3 | 1.000 |",
            "| glm-5.3-flash: ladder (A) vs always (B) | 392 / 401 | 39 / 48 | +1.8 pp | −1.9 to +5.5 | 0.391 |",
            "| glm-5.4: ladder (A) vs always (B) | 400 / 402 | 37 / 39 | +0.4 pp | −3.0 to +3.8 | 0.909 |",
            "| glm-5.3-flash, ladder | 392 = 78.4% | 393 = 78.6% | 98.2% | 0.947 | 388 / 4 / 5 / 103 |",
            "| glm-5.4, ladder | 400 = 80% | 394 = 78.8% | 98.4% | 0.951 | 393 / 7 / 1 / 99 |",
            "| glm-5.3-flash, always | 401 = 80.2% | 401 = 80.2% | 97.2% | 0.912 | 394 / 7 / 7 / 92 |",
            "| glm-5.4, always | 402 = 80.4% | 400 = 80% | 98% | 0.937 | 396 / 6 / 4 / 94 |",
            "| ladder: glm-5.3-flash (A) vs glm-5.4 (B) | 393 / 394 | 24 / 25 | +0.2 pp | −2.5 to +2.9 | 1.000 |",
            "| always: glm-5.3-flash (A) vs glm-5.4 (B) | 401 / 400 | 34 / 33 | −0.2 pp | −3.4 to +3.0 | 1.000 |",
            "| glm-5.3-flash: ladder (A) vs always (B) | 393 / 401 | 41 / 49 | +1.6 pp | −2.1 to +5.3 | 0.461 |",
            "| glm-5.4: ladder (A) vs always (B) | 394 / 400 | 40 / 46 | +1.2 pp | −2.4 to +4.8 | 0.590 |",
            "29 of 500 verdicts flipped", "27 of 500 verdicts flipped",
            "unanswerable `_abs` 3/30", "unanswerable `_abs` 5/30",
            "unanswerable `_abs` 7/30", "unanswerable `_abs` 10/30",
            "recall@5 491/500", "code 4421f9338b01"):
        assert fragment in out, fragment


def test_second_pass_of_the_rejudge_moves_verdicts():
    """Same answers, same judge model, run twice: the judge is not deterministic."""
    first = {r["qid"]: r for r in publish_run.load_rows(PUBLISHED / "rejudged.flash_ladder.jsonl")}
    second = {r["qid"]: r for r in publish_run.load_rows(
        PUBLISHED / "rejudged.flash_ladder.pass2.jsonl")}
    assert set(first) == set(second) and len(first) == 500
    assert all(first[q]["correct_primary"] == second[q]["correct_primary"] for q in first)
    moved = [q for q in first if first[q]["correct"] != second[q]["correct"]]
    assert len(moved) == 7 and sum(q.endswith("_abs") for q in moved) == 2
    assert sum(bool(first[q]["correct"]) for q in first) == 393
    assert sum(bool(second[q]["correct"]) for q in second) == 394
    assert abs(stats.cohen_kappa([bool(first[q]["correct"]) for q in sorted(first)],
                                 [bool(second[q]["correct"]) for q in sorted(second)]) - 0.958) < 0.001


def test_every_published_arm_comes_from_the_code_in_this_checkout():
    for path in sorted(PUBLISHED.glob("summary.*.json")):
        summary = json.loads(path.read_text(encoding="utf-8"))
        assert summary["config"]["code"] == run_bench.code_hash(), path.name
        assert summary["errors"] == 0 and summary["judged"] == 500, path.name
        rows = path.with_name(path.name.replace("summary.", "rows.").replace(".json", ".jsonl"))
        assert os.path.getsize(rows) > 100_000, rows.name   # the rows are there, not just counts
        verdicts = [json.loads(l) for l in rows.read_text(encoding="utf-8").splitlines()]
        assert len(verdicts) == 500
        assert sum(bool(r["correct"]) for r in verdicts) == summary["correct"], path.name
        rejudged = path.with_name(path.name.replace("summary.", "rejudged.").replace(".json", ".jsonl"))
        again = {r["qid"]: r for r in publish_run.load_rows(rejudged)}      # every arm, both judges
        assert len(again) == 500, rejudged.name
        assert {q: r["correct_primary"] for q, r in again.items()} == \
            {r["qid"]: bool(r["correct"]) for r in verdicts}, rejudged.name
        assert {r["rejudge_model"] for r in again.values()} == {"glm-5.3-flash"}, rejudged.name
