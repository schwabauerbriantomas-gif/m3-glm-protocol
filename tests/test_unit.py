"""Unit tests — pure/deterministic only (no network, no API keys).

The two-phase ladder is tested with a fake search_fn: this is the exact
property that production relies on (phase 2 fires ONLY on total miss).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from protocol.actions import clean_answer, parse_action
from recall.recall import anti_json, bucket_best_gate, expand_query, recall


# ── protocol.actions ─────────────────────────────────────────────────────
def test_parse_last_marker_wins():
    text = "Reasoning that mentions [SEARCH] early...\n[LEX] snake plant date"
    act, content = parse_action(text)
    assert act == "lex"
    assert content == "snake plant date"


def test_parse_answer_strips_content_prefix():
    act, content = parse_action("[ANSWER]\nContent: 500 Mbps")
    assert act == "answer"
    assert content == "500 Mbps"


def test_parse_no_marker():
    assert parse_action("just prose") == (None, "")
    assert parse_action(None) == (None, "")


def test_clean_answer_variants():
    assert clean_answer("[ANSWER] Feb 14, 2023") == "Feb 14, 2023"
    assert clean_answer("content: 42") == "42"
    assert clean_answer("plain") == "plain"


# ── recall.recall ────────────────────────────────────────────────────────
def test_expand_query_stable_and_capped():
    q = expand_query("the WAL checkpoint and compact of splatsdb shards")
    assert q == "checkpoint splatsdb compact shards"  # longest-first, alpha tiebreak
    assert expand_query("ok") is None  # <2 words of 4+ chars


def test_anti_json_filters_json_leading():
    hits = [(0.5, "a", "good"), (0.4, "b", '{"tool": 1}'), (0.45, "c", "[1,2]")]
    assert anti_json(hits) == [(0.5, "a", "good")]


def test_gate_bucket_best():
    sess = [(0.52, "m1", "t1"), (0.80, "m2", "t2")]   # best passes -> both ride
    code = [(0.65, "c1", "k1"), (0.75, "c2", "k2")]   # best <= 0.70 -> 1 rides
    inj = bucket_best_gate(sess, code)
    assert len(inj) == 3 and inj[0][1] == "m1" and inj[-1][1] == "c1"


def test_gate_cuts_when_best_above_band():
    assert bucket_best_gate([(0.60, "m", "t")], [(0.80, "c", "k")]) == []


def test_recall_ladder_rescues_zero():
    """Phase 1 zero -> escalate; phase 2 hits -> arm=2."""
    calls = []

    def search_fn(text):
        calls.append(text)
        if text == "original question about wal":
            return {"sess": [(0.60, "m", "t")], "code": []}   # cut
        return {"sess": [(0.45, "m", "rescued")], "code": []}  # esc passes

    r = recall("original question about wal", search_fn, sid="s1")
    assert r["arm"] == 2
    assert r["esc_query"] == "original question about"  # salient terms, longest first
    assert r["n"] == 1 and "rescued" in r["context"][0]
    assert len(calls) == 2  # exactly one escalation


def test_recall_ladder_honest_zero():
    """Phase 1 zero AND phase 2 zero -> arm=-1, empty context."""
    def search_fn(_):
        return {"sess": [(0.70, "m", "t")], "code": []}
    r = recall("some random message here", search_fn)
    assert r["arm"] == -1 and r["n"] == 0 and r["esc_query"] is not None


def test_recall_no_escalation_when_phase1_hits():
    calls = []

    def search_fn(text):
        calls.append(text)
        return {"sess": [(0.40, "m", "direct")], "code": []}

    r = recall("question", search_fn)
    assert r["arm"] == 0 and r["n"] == 1
    assert len(calls) == 1  # phase 2 never fired


def test_budget_cuts_lines_that_exceed_it():
    """Each injected line is a 200-char snippet: a 450-char budget fits two of
    them, and the default 2400 budget never cuts a full six-slot window."""
    def search_fn(_):
        return {"sess": [(0.50, f"m{i}", "x" * 1000) for i in range(5)], "code": []}

    r = recall("anything at all", search_fn, budget=450)
    assert r["n"] == 2 and all(len(line) == 200 for line in r["context"])
    full = recall("anything at all", search_fn)
    assert full["n"] == 5


def test_gate_accepts_dict_hits_like_tuples():
    inj = bucket_best_gate([{"dist": 0.52, "meta": "m1", "text": "t1"}],
                           [{"dist": 0.65, "meta": "c1", "text": "k1"}])
    assert [(h[1], h[2]) for h in inj] == [("m1", "t1"), ("c1", "k1")]
    assert anti_json([{"text": '{"tool": 1}', "dist": 0.1}]) == []
