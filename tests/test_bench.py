"""bench.run_bench laws, end to end: a fake LLM over a real haystack."""
from __future__ import annotations

import contextlib
import csv
import io
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bench import build_haystack, run_bench
from protocol import judge, llm
from tests.test_protocol import Script, env, patched

SESSIONS = [
    {"hay_id": "s1", "date": "2023/05/20 (Sat) 02:21", "turns": [
        {"role": "user", "content": "I started remote work on March 3, 2021."}]},
    {"hay_id": "s2", "date": "2023/05/21 (Sun) 11:02", "turns": [
        {"role": "user", "content": "I named the snake plant Fern."}]},
    {"hay_id": "s3", "date": "2023/06/01 (Thu) 09:15", "turns": [
        {"role": "user", "content": "The fence repair cost 480 dollars."}]},
]
QUESTIONS = [
    {"qid": "q1", "qtype": "single-session-user",
     "question": "When did I start remote work?", "qdate": "2023/06/10 (Sat) 10:00",
     "answer": "March 3, 2021", "hay_ids": ["s1", "s2", "s3"],
     "hay_dates": ["2024/01/01 (Mon) 00:00"] * 3, "ans_ids": ["s1"]},
    {"qid": "q2", "qtype": "single-session-preference",
     "question": "Which plant did I name Fern?", "qdate": "2023/06/10 (Sat) 10:00",
     "answer": "the snake plant", "hay_ids": ["s1", "s2", "s3"], "ans_ids": ["s2"]},
    {"qid": "q3_abs", "qtype": "single-session-user",
     "question": "What is my sister's birthday?", "qdate": "2023/06/10 (Sat) 10:00",
     "answer": "The user never mentioned a sister.",
     "hay_ids": ["s1", "s2", "s3"], "ans_ids": []},
]
REFUSAL = "The provided information does not mention any plant."
LOOP = ["[LEX] Fern plant", "[ANSWER] The snake plant"]
NO_SISTER = ["INSUFFICIENT",
             "[ANSWER] There is no information about a sister in these sessions.",
             "yes", "yes"]  # final verdict, then the phase-1 verdict


def _nosleep(_seconds):
    return None


def dataset():
    tmp = tempfile.mkdtemp()
    src = os.path.join(tmp, "sessions.jsonl")
    qpath = os.path.join(tmp, "questions.jsonl")
    db = os.path.join(tmp, "haystack.db")
    with open(src, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(s) + "\n" for s in SESSIONS)
    with open(qpath, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(q) + "\n" for q in QUESTIONS)
    build_haystack.build(src, db, embed=False)
    return db, qpath, os.path.join(tmp, "results.jsonl"), tmp


def run(db, qpath, out, *extra):
    """run_bench.main with its console output captured."""
    with contextlib.redirect_stdout(io.StringIO()):
        return run_bench.main([db, qpath, out, *extra])


def rows_of(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def test_bench_scores_judges_and_summarizes():
    db, qpath, out, tmp = dataset()
    s = Script(["March 3, 2021", "yes", REFUSAL, *LOOP, "yes", "no", *NO_SISTER])
    summary, per_q = os.path.join(tmp, "s.json"), os.path.join(tmp, "q.csv")
    with patched(llm, "chat", s):
        rc = run(db, qpath, out, "--summary", summary, "--per-question", per_q)
    assert rc == 0, s.calls
    got = load_json(summary)
    assert (got["questions"], got["judged"], got["errors"], got["correct"]) == (3, 3, 0, 3)
    assert got["accuracy"] == 100.0 and got["accuracy_itt"] == 100.0
    assert got["phase2"] == {"n": 2, "rescues": 1, "regressions": 0,
                             "phase1_judged": 2, "rounds_median": 1.5}
    assert got["phase1_only"] == {"correct": 2, "n": 3}
    assert got["keep_refusal"] == {"questions": 0, "delta": 0, "accuracy": 100.0}
    assert got["recall_at_k"] == {"hit": 2, "n": 2, "rate": 100.0}
    assert got["config"]["judge"] == "official" and got["config"]["tools"] == "ladder"
    assert [r["qid"] for r in rows_of(out)] == ["q1", "q2", "q3_abs"]
    # the question's own dates reach the prompt (LongMemEval dates per question)
    assert "SESSION s1 (2024/01/01 (Mon) 00:00)" in s.calls[0]["prompt"]
    with open(per_q, encoding="utf-8") as f:
        csv_rows = list(csv.DictReader(f))
    assert len(csv_rows) == 3 and set(csv_rows[0]) == set(run_bench.CSV_FIELDS)


def test_error_rows_are_visible_retried_and_flip_the_exit_code():
    db, qpath, out, _ = dataset()
    boom = llm.LLMError("HTTP 400: sensitive")
    s = Script(["March 3, 2021", "yes", boom, *NO_SISTER,
                REFUSAL, *LOOP, "yes", "no"])
    with patched(llm, "chat", s), patched(run_bench.time, "sleep", _nosleep):
        assert run(db, qpath, out) == 0  # the in-run retry resolved it
    rows = rows_of(out)
    assert [r["qid"] for r in rows] == ["q1", "q3_abs", "q2"]
    assert not any("error" in r for r in rows)

    # a persistent error is reported, flips the exit code and is retried on rerun
    db, qpath, out, _ = dataset()
    summary = out + ".summary.json"
    s = Script(["March 3, 2021", "yes", boom, *NO_SISTER, boom])
    with patched(llm, "chat", s), patched(run_bench.time, "sleep", _nosleep):
        assert run(db, qpath, out, "--summary", summary) == 1
    got = load_json(summary)
    assert got["errors"] == 1 and got["error_ids"] == ["q2"]
    assert got["judged"] == 2 and got["correct"] == 2
    assert [r["qid"] for r in rows_of(out) if "error" in r] == ["q2"]
    again = Script([REFUSAL, *LOOP, "yes", "no"])
    with patched(llm, "chat", again):
        assert run(db, qpath, out) == 0
    rows = rows_of(out)
    assert [r["qid"] for r in rows] == ["q1", "q3_abs", "q2"] and len(again.calls) == 5


def test_a_judge_failure_keeps_the_answer_in_the_error_row():
    """Seen live: the judge model replied empty. The answer must not vanish
    with the verdict — it is what makes the failure diagnosable."""
    db, _, out, tmp = dataset()
    only_q1 = os.path.join(tmp, "q1.jsonl")
    with open(only_q1, "w", encoding="utf-8") as f:
        f.write(json.dumps(QUESTIONS[0]) + "\n")
    boom = judge.JudgeError("judge returned no yes/no verdict after 3 attempt(s)")
    s = Script(["March 3, 2021", boom, "March 3, 2021", boom])
    with patched(llm, "chat", s), patched(run_bench.time, "sleep", _nosleep):
        rc = run(db, only_q1, out)
    assert rc == 1, s.calls
    (row,) = rows_of(out)
    assert "JudgeError" in row["error"] and "correct" not in row
    assert row["answer"] == "March 3, 2021" and row["phase"] == 1


def test_raw_longmemeval_file_is_rejected_with_a_pointer():
    db, _, out, tmp = dataset()
    raw = os.path.join(tmp, "raw.json")
    with open(raw, "w", encoding="utf-8") as f:
        json.dump([{"question_id": "q1", "question": "q",
                    "haystack_sessions": []}], f)
    assert run(db, raw, out) == 2 and not os.path.exists(out)
    bad = os.path.join(tmp, "bad.jsonl")
    with open(bad, "w", encoding="utf-8") as f:
        f.write(json.dumps({"question": "q"}) + "\n")
    assert run(db, bad, out) == 2


def test_resume_refuses_a_different_configuration():
    db, qpath, out, _ = dataset()
    s = Script(["March 3, 2021", "yes", REFUSAL, *LOOP, "yes", "no", *NO_SISTER])
    with patched(llm, "chat", s):
        assert run(db, qpath, out) == 0
        assert run(db, qpath, out, "--tools", "always") == 2


def test_tools_modes_off_and_always():
    db, qpath, _, tmp = dataset()
    out_off = os.path.join(tmp, "off.jsonl")
    s = Script([REFUSAL, "no", REFUSAL, "no", *NO_SISTER])
    with patched(llm, "chat", s):
        assert run(db, qpath, out_off, "--tools", "off") == 0
    rows = rows_of(out_off)
    assert [r["phase"] for r in rows] == [1, 1, 1]
    assert not any(r["escalated"] for r in rows)

    out_always = os.path.join(tmp, "always.jsonl")
    summary = os.path.join(tmp, "always.summary.json")
    s = Script(["March 3, 2021", "[ANSWER] March 3, 2021", "yes", "yes",
                REFUSAL, *LOOP, "yes", "no", *NO_SISTER])
    with patched(llm, "chat", s):
        assert run(db, qpath, out_always, "--tools", "always", "--summary", summary) == 0
    assert [r["phase"] for r in rows_of(out_always)] == [2, 2, 2]
    got = load_json(summary)
    assert got["phase2"]["n"] == 3 and got["phase2"]["rescues"] == 1
    assert got["phase2"]["regressions"] == 0 and got["accuracy"] == 100.0


def test_zero_judged_reports_none_instead_of_dividing_by_zero():
    db, qpath, out, tmp = dataset()
    summary = os.path.join(tmp, "s.json")
    boom = llm.LLMError("HTTP 500: down")
    with patched(llm, "chat", Script([boom] * 6)), \
            patched(run_bench.time, "sleep", _nosleep):
        assert run(db, qpath, out, "--summary", summary) == 1
    got = load_json(summary)
    assert got["judged"] == 0 and got["accuracy"] is None and got["errors"] == 3


def _any_question(prompt, **_kwargs):
    """Answers every question the same way, whatever the sample."""
    if "Is the model response correct" in prompt or "unanswerable" in prompt:
        return "yes"
    return "March 3, 2021"


def test_limit_and_seed_take_a_reproducible_sample():
    db, qpath, out, tmp = dataset()
    with patched(llm, "chat", _any_question):
        assert run(db, qpath, out, "--limit", "2", "--seed", "7") == 0
    first = [r["qid"] for r in rows_of(out)]
    out2 = os.path.join(tmp, "again.jsonl")
    with patched(llm, "chat", _any_question):
        assert run(db, qpath, out2, "--limit", "2", "--seed", "7") == 0
    assert len(first) == 2 and [r["qid"] for r in rows_of(out2)] == first


def test_keep_refusal_policy_and_its_offline_estimate():
    db, _, _, tmp = dataset()
    only_q2 = os.path.join(tmp, "q2.jsonl")
    with open(only_q2, "w", encoding="utf-8") as f:
        f.write(json.dumps(QUESTIONS[1]) + "\n")
    # phase 2 finds nothing new and the model never answers: the final text is
    # the forced guess, and the bench can price the alternative from this run
    out, summary = os.path.join(tmp, "kr.jsonl"), os.path.join(tmp, "kr.json")
    s = Script([REFUSAL, "[LEX] snake plant", "[LEX] plant", "Probably the fern.",
                "yes", "no"])
    with patched(llm, "chat", s), env(M3_MAX_ROUNDS="2"):
        assert run(db, only_q2, out, "--summary", summary) == 0
    row = rows_of(out)[0]
    got = load_json(summary)
    assert got["correct"] == 1 and row["model_answered"] is False
    assert row["new_sessions"] == 0 and row["rounds"] == 2
    assert got["keep_refusal"] == {"questions": 1, "delta": -1, "accuracy": 0.0}
    # the policy itself: the refusal comes back instead of the guess
    out2, summary2 = os.path.join(tmp, "kr2.jsonl"), os.path.join(tmp, "kr2.json")
    s = Script([REFUSAL, "[LEX] snake plant", "[LEX] plant", "Probably the fern.",
                "no", "no"])  # verdict on the refusal, then on the phase-1 answer
    with patched(llm, "chat", s), \
            env(M3_MAX_ROUNDS="2", M3_LADDER_POLICY="keep-refusal"):
        assert run(db, only_q2, out2, "--summary", summary2) == 0
    assert rows_of(out2)[0]["answer"] == REFUSAL
    assert load_json(summary2)["correct"] == 0


def test_prepare_longmemeval_flattens_the_official_file():
    from bench import prepare_longmemeval
    tmp = tempfile.mkdtemp()
    shared = [{"role": "user", "content": "I live in Lisbon."}]
    other = [{"role": "assistant", "content": "Nice."}]
    dates = ["2023/05/20 (Sat) 02:21", "2023/05/21 (Sun) 03:00"]
    official = [
        {"question_id": "q1", "question_type": "single-session-user",
         "question": "Where do I live?", "answer": "Lisbon",
         "question_date": "2023/05/30 (Tue) 23:40",
         "haystack_session_ids": ["a_0", "b_0", "d_0"],
         "haystack_dates": dates + [dates[1]],
         "haystack_sessions": [shared, other, shared],  # d_0 repeats a_0's turns
         "answer_session_ids": ["a_0"]},
        {"question_id": "q2_abs", "question_type": "single-session-user",
         "question": "What is my sister's name?", "answer": "Not mentioned.",
         "question_date": "2023/05/31 (Wed) 09:00",
         "haystack_session_ids": ["b_0", "a_0", "c_0"],
         "haystack_dates": dates[::-1] + [dates[0]],
         "haystack_sessions": [other, shared, []],  # c_0 is empty padding
         "answer_session_ids": []},
    ]
    src = os.path.join(tmp, "official.json")
    with open(src, "w", encoding="utf-8") as f:
        json.dump(official, f)
    out_dir = os.path.join(tmp, "out")
    s = prepare_longmemeval.convert(official, out_dir)
    assert s == {"questions": 2, "sessions": 3, "turns": 3, "shared": 2,
                 "duplicates": 1, "empty": 1, "answer_ids_dropped": 0,
                 "unanswerable": 1}
    sessions = rows_of(os.path.join(out_dir, "sessions.jsonl"))
    assert [x["hay_id"] for x in sessions] == ["a_0", "b_0", "d_0"]
    assert sessions[0] == {"hay_id": "a_0", "date": dates[0], "turns": shared}
    qs = rows_of(os.path.join(out_dir, "questions.jsonl"))
    assert qs[0] == {"qid": "q1", "qtype": "single-session-user",
                     "question": "Where do I live?", "answer": "Lisbon",
                     "qdate": "2023/05/30 (Tue) 23:40",
                     "hay_ids": ["a_0", "b_0", "d_0"], "hay_dates": dates + [dates[1]],
                     "ans_ids": ["a_0"]}
    assert qs[1]["hay_ids"] == ["b_0", "a_0"] and qs[1]["ans_ids"] == []
    assert qs[1]["hay_dates"] == dates[::-1]  # the empty session took its date along
    # the chain is closed: the output builds a haystack and runs
    db = os.path.join(tmp, "h.db")
    assert build_haystack.build(os.path.join(out_dir, "sessions.jsonl"), db,
                                embed=False)["sessions"] == 3
    # an answer id that points at an empty session is reported, not hidden
    s3 = prepare_longmemeval.convert(
        [dict(official[1], question_id="q3", answer_session_ids=["c_0"])],
        os.path.join(tmp, "out3"))
    assert s3["answer_ids_dropped"] == 1 and s3["sessions"] == 2
    # a malformed haystack is refused, not silently truncated
    bad = [dict(official[0], haystack_dates=dates[:1])]
    try:
        prepare_longmemeval.convert(bad, os.path.join(tmp, "bad"))
        raised = False
    except prepare_longmemeval.InputError:
        raised = True
    assert raised
    assert prepare_longmemeval.main([src, os.path.join(tmp, "cli")]) == 0
    assert prepare_longmemeval.main([os.path.join(tmp, "nope.json"), tmp]) == 2
