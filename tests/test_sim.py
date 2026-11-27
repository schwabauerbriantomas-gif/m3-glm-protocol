"""sim/ — split, packet flags, taxonomy, label parsing and the seed report.

Everything offline. The report test rebuilds sim/seed/REPORT_SIM_SEED.md from
the committed labels and fails if the document carries a line the script
does not produce (same discipline as results/RESULTS.md).
"""
import json
import random
import tempfile
from pathlib import Path

from sim import (
    aggregate_sim,
    jsonreply,
    label_errors,
    memory,
    optimize,
    split_questions,
    taxonomy,
)
from sim import build_error_packets as bep

ROOT = Path(__file__).resolve().parent.parent


def test_split_is_disjoint_complete_and_deterministic_for_any_seed():
    rows = [{"qid": f"q{i:03d}", "qtype": "t" if i % 2 else "u"} for i in range(97)]
    for seed in range(25):
        a = split_questions.make_split(rows, seed)
        b = split_questions.make_split(rows, seed)
        assert a == b, f"seed {seed}: split not reproducible"
        assert not set(a["evolve"]) & set(a["heldout"]), "overlap"
        assert set(a["evolve"]) | set(a["heldout"]) == {r["qid"] for r in rows}, "missing qid"
        assert len(a["evolve"]) == len(rows) // 2
    # a different seed is still a valid split of the same population
    c = split_questions.make_split(rows, 99)
    assert set(c["evolve"]) | set(c["heldout"]) == {r["qid"] for r in rows}


def test_committed_split_matches_its_own_definition():
    split = json.loads((ROOT / "sim/splits/split_v1.json").read_text(encoding="utf-8"))
    with open(ROOT / "results/2026-11-26/rows.flash_ladder.jsonl", encoding="utf-8") as f:
        qids = sorted(json.loads(line)["qid"] for line in f)
    assert split["n"] == len(qids) == 500
    again = split_questions.make_split([{"qid": q} for q in qids], split["seed"])
    assert again["evolve"] == split["evolve"] and again["heldout"] == split["heldout"]
    assert not set(split["evolve"]) & set(split["heldout"])
    assert split["composition"]["evolve"]["n"] == split["composition"]["heldout"]["n"] == 250


def test_render_block_respects_both_cuts():
    turns = [{"role": "user", "content": "x" * 1000}] * 20
    for max_turns, max_chars in ((14, 400), (3, 50), (1, 10)):
        lines = bep.render_block(turns, max_turns, max_chars).split("\n")
        assert len(lines) == min(max_turns, 20)
        for line in lines:
            assert line.endswith("…") and len(line) == len("- user: ") + max_chars


def test_flags_are_monotone_from_block_to_session():
    # whatever the reference, "stated in the rendered block" implies "stated in the session"
    rng = random.Random(7)
    words = ["alpha", "beta", "gamma", "delta", "epsilon"]
    for _ in range(200):
        gt = " ".join(rng.sample(words, rng.randint(1, 3)))
        turns = [{"role": "user", "content": " ".join(rng.choices(words, k=12))}
                 for _ in range(rng.randint(1, 30))]
        w = bep.content_words(gt)
        view = bep.session_view(turns, gt, w, 14, 400)
        assert view["in_block"] <= view["in_full"], (gt, view)
        assert (view["turn_index"] is not None) == view["in_full"]
        if view["in_block"]:
            assert view["turn_index"] is not None and view["turn_index"] < 14


def test_gt_in_ignores_case_and_stopwords_but_needs_every_content_word():
    words = bep.content_words("The Business Administration degree")
    assert bep.gt_in("a degree in business administration", "The Business Administration degree", words)
    assert not bep.gt_in("a business degree", "The Business Administration degree", words)
    assert bep.gt_in("yes", "Yes", [])  # no content words: whole reference


def test_taxonomy_is_closed_and_rendered():
    assert len(set(taxonomy.CODES)) == len(taxonomy.CODES) == 9
    assert len(taxonomy.HARNESS_CAUSES) == 7
    text = taxonomy.render_taxonomy()
    assert all(f"- {code}:" in text for code in taxonomy.CODES)


def test_parse_label_normalises_and_rejects_unknown_causes():
    reply = '```json\n{"cause": "TRUNCATED", "answer_equivalent": 1, "rationale": "r", ' \
            '"proposed_edit": {"surface": "context", "summary": "s"}, "expected_gain": 500}\n```'
    label = label_errors.parse_label(reply)
    assert label["cause"] == "OTHER" and label["invalid_cause"] == "TRUNCATED"
    assert label["answer_equivalent"] is True and label["expected_gain"] is None
    assert label["proposed_edit"] == {"surface": "context", "summary": "s"}
    good = label_errors.parse_label('{"cause": "ABSTAIN_MISSING", "expected_gain": 12}')
    assert good["cause"] == "ABSTAIN_MISSING" and good["expected_gain"] == 12
    try:
        label_errors.parse_label("no json here")
    except ValueError:
        pass
    else:
        raise AssertionError("prose accepted as a label")


def test_double_labelling_selection_is_deterministic_and_near_15_percent():
    picks = [label_errors._hash_pct("arm", f"q{i}") < label_errors.DOUBLE for i in range(2000)]
    assert picks == [label_errors._hash_pct("arm", f"q{i}") < label_errors.DOUBLE for i in range(2000)]
    assert 0.13 < sum(picks) / len(picks) < 0.17


def test_agreement_statistics():
    assert aggregate_sim.kappa(["a"] * 5, ["a"] * 5) != aggregate_sim.kappa(["a"] * 5, ["a"] * 5)  # nan: no variance
    assert aggregate_sim.kappa(["a", "a", "b", "b"], ["a", "a", "b", "b"]) == 1
    assert aggregate_sim.kappa(["a", "a", "b", "b"], ["b", "b", "a", "a"]) == -1
    assert abs(aggregate_sim.spearman([1, 2, 3], [10, 20, 30]) - 1) < 1e-9
    assert abs(aggregate_sim.spearman([1, 2, 3], [3, 2, 1]) + 1) < 1e-9


def test_label_errors_skip_failed_rows_and_keep_the_latest():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "l.jsonl"
        p.write_text(json.dumps({"arm": "a", "qid": "1", "label": {"cause": "OTHER"}}) + "\n"
                     + json.dumps({"arm": "a", "qid": "2", "error": "x"}) + "\n"
                     + json.dumps({"arm": "a", "qid": "1", "label": {"cause": "ABSTAIN_MISSING"}}) + "\n",
                     encoding="utf-8")
        rows, errors = aggregate_sim.load_labels([str(p)])
        assert errors == 1 and len(rows) == 1 and rows[0]["label"]["cause"] == "ABSTAIN_MISSING"
        obj = Path(d) / "o.json"
        obj.write_text(json.dumps({"arm": "a", "rows": [{"arm": "a", "qid": "9", "label": {"cause": "OTHER"}}]}),
                       encoding="utf-8")
        rows, errors = aggregate_sim.load_labels([str(obj)])
        assert errors == 0 and [(r["arm"], r["qid"]) for r in rows] == [("a", "9")]


def test_seed_report_is_the_script_output_over_the_committed_labels():
    report = ROOT / "sim/seed/REPORT_SIM_SEED.md"
    if not report.exists():
        return  # seed not committed yet in this checkout
    with tempfile.TemporaryDirectory() as d:
        import sys
        argv = sys.argv
        sys.argv = ["aggregate_sim", "--split", str(ROOT / "sim/splits/split_v1.json"),
                    "--labels", *[str(ROOT / "sim/seed" / f"labels.{a}.json") for a in
                                  ("flash_ladder", "g54_ladder", "flash_always", "g54_always")],
                    "--run", str(ROOT / "results/2026-11-26"),
                    "--seed-out", f"{d}/sim_seed_v1.json", "--report-out", f"{d}/report.md"]
        try:
            code = aggregate_sim.main()
        finally:
            sys.argv = argv
        assert code == 0
        assert Path(f"{d}/report.md").read_text(encoding="utf-8") == report.read_text(encoding="utf-8")
        seed = json.loads(Path(f"{d}/sim_seed_v1.json").read_text(encoding="utf-8"))
        committed = json.loads((ROOT / "sim/seed/sim_seed_v1.json").read_text(encoding="utf-8"))
        assert seed == committed
        evolve = set(json.loads((ROOT / "sim/splits/split_v1.json").read_text(encoding="utf-8"))["evolve"])
        for entry in seed["entries"]:
            for arm in entry["evidence_evolve"].values():
                assert set(arm["qids"]) <= evolve, "held-out qid inside the seed"
            assert entry["attempts"] == []


def test_memory_merges_by_root_cause_and_renders_by_condition():
    attempt = {"modification": "m1", "rationale": "r", "predicted": {"fixes_questions": 5},
               "observed": {"delta_pp": 1.2}, "provenance": {"round": 0, "policy": "p", "benchmark": "b", "code": "abc"}}
    sim = {"entries": []}
    memory.record(sim, "EVIDENCE_TRUNCATED", attempt, title="T", definition="D", surface="S")
    memory.record(sim, "EVIDENCE_TRUNCATED", {**attempt, "modification": "m2"}, title="T")
    memory.record(sim, "NEW: dates not compared", {**attempt, "modification": "m3"})
    assert [e["root_cause"] for e in sim["entries"]] == ["EVIDENCE_TRUNCATED", "NEW: dates not compared"]
    assert [a["modification"] for a in sim["entries"][0]["attempts"]] == ["m1", "m2"]  # history kept
    assert sim["entries"][0]["title"] == "T"
    assert memory.render(sim, "none") == ""
    problems = memory.render(sim, "problems")
    assert "EVIDENCE_TRUNCATED" in problems and "m1" not in problems
    full = memory.render(sim, "full")
    assert "m1" in full and "m2" in full and "abc" in full
    try:
        memory.render(sim, "everything")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown condition accepted")


def test_apply_candidate_accepts_env_and_a_valid_diff_and_rejects_the_rest():
    with tempfile.TemporaryDirectory() as d:
        base, work = Path(d) / "base", Path(d) / "work"
        (base / "protocol").mkdir(parents=True)
        (base / "protocol" / "agent.py").write_text("X = 1\n", encoding="utf-8")
        diff = "--- a/protocol/agent.py\n+++ b/protocol/agent.py\n@@ -1 +1 @@\n-X = 1\n+X = 2\n"
        ok, reason = optimize.apply_candidate(base, {"env": {"M3_BLOCK_MAX_CHARS": "800"},
                                                      "patches": [{"file": "protocol/agent.py", "diff": diff}]}, work)
        assert ok, reason
        assert (work / "protocol" / "agent.py").read_text(encoding="utf-8") == "X = 2\n"
        ok, reason = optimize.apply_candidate(base, {"env": {"NOPE": "1"}, "patches": []}, work)
        assert not ok and "unknown knob" in reason
        stale = diff.replace("-X = 1", "-Y = 1")
        ok, reason = optimize.apply_candidate(base, {"env": {}, "patches": [{"file": "protocol/agent.py", "diff": stale}]}, work)
        assert not ok and "git apply" in reason
        ok, reason = optimize.apply_candidate(base, {"env": {}, "patches": [{"file": "bench/x.py", "diff": diff}]}, work)
        assert not ok and "outside protocol" in reason
        # complete-file replacement: the format the proposer uses for code (LLM diffs get truncated)
        ok, reason = optimize.apply_candidate(base, {"env": {}, "patches": [
            {"file": "protocol/agent.py", "content": "import json\n\nX = json.dumps({'a': 1})\n"}]}, work)
        assert ok, reason
        assert "json.dumps" in (work / "protocol" / "agent.py").read_text(encoding="utf-8")
        ok, reason = optimize.apply_candidate(base, {"env": {}, "patches": [
            {"file": "protocol/agent.py", "content": "X = (\n"}]}, work)
        assert not ok and "compile" in reason
        ok, reason = optimize.apply_candidate(base, {"env": {}, "patches": [
            {"file": "protocol/agent.py", "content": "X = 1\n"}]}, work)
        assert not ok and "identical" in reason
        ok, reason = optimize.apply_candidate(base, {"env": {}, "patches": [
            {"file": "protocol/newmod.py", "content": "X = 1\n"}]}, work)
        assert not ok and "does not exist" in reason
        assert (base / "protocol" / "agent.py").read_text(encoding="utf-8") == "X = 1\n"  # base untouched


def test_paired_and_decide_accept_only_beyond_noise():
    base = {f"q{i}": i < 50 for i in range(100)}
    good_run = {**base, **{f"q{i}": True for i in range(50, 58)}, "q0": False}  # 8 gained, 1 lost
    p = optimize.paired(base, good_run)
    assert (p["gained"], p["lost"], p["n_common"], p["delta_pp"]) == (8, 1, 100, 7.0)
    assert p["p_one_sided"] < 0.05 and p["ci95"][0] > 0
    noisy = {**base, "q0": False, "q50": True}  # 1 gained, 1 lost: a coin flip
    pn = optimize.paired(base, noisy)
    assert pn["p_one_sided"] == 0.5
    assert optimize.paired(base, dict(base))["p_one_sided"] == 0.5  # nothing changed
    with tempfile.TemporaryDirectory() as d:
        rows = Path(d) / "rows.jsonl"
        rows.write_text("\n".join(json.dumps(r) for r in (
            {"qid": "q1", "correct": True}, {"qid": "q2", "correct": False}, {"qid": "q3", "error": "HTTP 429"})) + "\n",
            encoding="utf-8")
        v = optimize.verdicts(rows)
        assert v == {"q1": True, "q2": False}, "an error row is dropped, never a 'wrong' verdict"
    good, bad = {"id": 1}, {"id": 2}
    chosen, decision = optimize.decide([(bad, {"errors": 0}, pn), (good, {"errors": 0}, p)], 0.10)
    assert chosen is good and decision["decision"] == "accept" and decision["paired"]["gained"] == 8
    chosen, decision = optimize.decide([(bad, {"errors": 0}, pn)], 0.10)
    assert chosen is None and decision["decision"] == "keep"
    assert optimize.decide([(good, {"errors": 3}, p)], 0.10)[0] is None  # crashed questions invalidate
    assert optimize.decide([(good, {"errors": 0}, p)], 0.001)[0] is None  # same evidence, stricter alpha
    # replication: a candidate passes only with a positive delta in BOTH rollouts and pooled p < alpha
    strong = {"id": 7}
    roll = {"n_common": 100, "gained": 6, "lost": 2, "delta_pp": 4.0, "ci95": [0, 8], "p_one_sided": 0.07}
    opposite = {**roll, "gained": 2, "lost": 3, "delta_pp": -1.0, "p_one_sided": 0.8}
    chosen, decision = optimize.decide([(strong, {"errors": 0}, roll)], 0.10, {7: roll}, require_replica=True)
    assert chosen is strong and decision["paired"]["n_rollouts"] == 2 and decision["paired"]["net"] == 8
    assert decision["chosen"] == 7  # the ledger names the accepted candidate; a resume rebuilds env from it
    assert decision["paired"]["p_one_sided"] < 0.05 and len(decision["rollouts"]) == 2
    chosen, decision = optimize.decide([(strong, {"errors": 0}, roll)], 0.10, {7: opposite}, require_replica=True)
    assert chosen is None and decision["decision"] == "keep"  # the replica flips the sign
    assert optimize.decide([(strong, {"errors": 0}, roll)], 0.10, {}, require_replica=True)[0] is None
    assert optimize.decide([(strong, {"errors": 0}, p)], 0.10)[0] is strong  # replication not required
    # the proposer's own ids are not trusted: sequential integers, always
    assert [c["id"] for c in optimize.parse_candidates('{"candidates":[{"id":"3.5"},{"id":1}]}', 5)] == [1, 2]
    assert optimize.pooled_p(0, 0) == 1.0 and optimize.pooled_p(8, 1) == 10 / 512 and optimize.pooled_p(1, 8) > 0.99


def test_parse_candidates_and_screen():
    text = ('```json\n{"candidates": [{"id": 3, "root_cause": "EVIDENCE_TRUNCATED", "rationale": "r", '
            '"predicted": {"fixes_questions": 4}, "env": {"M3_BLOCK_MAX_CHARS": 800}, "patches": []}]}\n```')
    cands = optimize.parse_candidates(text, 5)
    assert cands[0]["env"] == {"M3_BLOCK_MAX_CHARS": "800"} and cands[0]["id"] == 1  # sequential, not the model's "id": 3
    assert len(optimize.parse_candidates('{"candidates": [1, 2, {"id": 9}, {"id": 8}, {"id": 7}, {"id": 6}]}', 5)) == 4
    try:
        optimize.parse_candidates("no json", 5)
    except ValueError:
        pass
    else:
        raise AssertionError("prose accepted as candidates")
    assert optimize.parse_screen('{"accept": true, "reason": "ok"}') == (True, "ok")
    # the model emitted the object twice: the first complete object wins (pre-flight, 27-nov)
    twice = '{"candidates": [{"id": 1, "env": {"M3_BLOCK_MAX_CHARS": "800"}}]}\n{"candidates": [{"id": 2}]}'
    assert [c["id"] for c in optimize.parse_candidates(twice, 5)] == [1]
    assert label_errors.parse_label('prose {"cause": "OTHER"} {"cause": "x"}')["cause"] == "OTHER"
    ok, reason = optimize.parse_screen('{"accept": "yes"} trailing {"accept": false}')
    assert ok and reason == ""
    for bad in ("{not json", "[1, 2]", "{{{"):
        try:
            jsonreply.first_json(bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad!r}")
    ok, reason = optimize.parse_screen("nope")
    assert not ok and "unparseable" in reason
