"""Protocol laws, exercised with a fake LLM over a real sqlite haystack.

No network, no keys. Each test states a rule the real models forced on the
protocol — the failures that produced them are described in the module
docstrings of protocol/llm.py, protocol/judge.py and protocol/agent.py.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import urllib.error

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bench import build_haystack
from protocol import actions, agent, judge, llm, prompts, tools


@contextlib.contextmanager
def patched(obj, name, value):
    old = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, old)


@contextlib.contextmanager
def env(**kw):
    old = {k: os.environ.get(k) for k in kw}
    os.environ.update(kw)
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


class Script:
    """Fake llm.chat: returns the scripted replies in order and logs the calls.
    A scripted BaseException is raised instead of returned."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls: list[dict] = []

    def __call__(self, prompt, max_tokens=700, temperature=None, thinking=None,
                 model=None, retries=None):
        self.calls.append({"prompt": prompt, "max_tokens": max_tokens,
                           "temperature": temperature, "thinking": thinking,
                           "model": model})
        reply = self.replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        return reply


SESSIONS = [
    {"hay_id": "s1", "date": "2023/05/20 (Sat) 02:21", "turns": [
        {"role": "user", "content": "I started remote work on March 3, 2021."},
        {"role": "assistant", "content": "Noted."}]},
    {"hay_id": "s2", "date": "2023/05/21 (Sun) 11:02", "turns": [
        {"role": "user", "content": "I named the snake plant Fern."}]},
    {"hay_id": "s3", "date": "2023/06/01 (Thu) 09:15", "turns": [
        {"role": "user", "content": "The fence repair cost 480 dollars."}]},
    {"hay_id": "s4", "date": "2023/06/02 (Fri) 19:40", "turns": [
        {"role": "user", "content": "x " * 300} for _ in range(20)]},
    {"hay_id": "s5", "date": "2023/06/03 (Sat) 08:00", "turns": [
        {"role": "user", "content": "The repair of the garage door was cheap."}]},
]
QUESTION = {"question": "When did I start remote work?",
            "qdate": "2023/06/10 (Sat) 10:00", "answer": "March 3, 2021"}
ALLOWED = {"s1", "s2", "s3", "s4", "s5"}


def make_store(embed: bool = False, sessions=None):
    """A real haystack built from SESSIONS on a temporary directory."""
    tmp = tempfile.mkdtemp()
    src = os.path.join(tmp, "sessions.jsonl")
    with open(src, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(s) + "\n" for s in sessions or SESSIONS)
    db = os.path.join(tmp, "haystack.db")
    summary = build_haystack.build(src, db, embed=embed)
    return tools.MemoryStore(db, embed=embed), summary


# ── judge ────────────────────────────────────────────────────────────────
def test_verdict_domain():
    yes = ["Yes", "yes", "YES.", "Yes, the response contains the answer.",
           "yes\n", "The response is correct. Yes"]
    no = ["No", "no", "NO.", "No, the date is wrong", "no\n",
          "It does not say. no", "No, wait — yes"]  # the first yes/no token decides
    unreadable = ["", "   ", "Maybe", "The response is partially correct.",
                  "correct", "Y", "N", "<think>hmm</think>", None]
    for t in yes:
        assert judge.parse_verdict(t) is True, t
    for t in no:
        assert judge.parse_verdict(t) is False, t
    for t in unreadable:
        assert judge.parse_verdict(t) is None, t


def test_unreadable_judge_reply_is_an_error_never_a_false():
    """The published bug: an empty judge reply used to score every answer
    as wrong. Now it is loud."""
    s = Script(["", "   ", "maybe"])
    with patched(llm, "chat", s):
        try:
            judge.judge(QUESTION, "March 3, 2021")
            raised = False
        except judge.JudgeError:
            raised = True
    assert raised
    assert len(s.calls) == 3  # three attempts, then the error


def test_empty_response_is_wrong_without_calling_the_judge_model():
    s = Script([])
    with patched(llm, "chat", s):
        assert judge.judge(QUESTION, "   ") is False
    assert s.calls == []


def test_judge_raises_the_budget_when_the_reply_comes_back_empty():
    """Seen live (GLM-5.4, 2026-11-26): the whole judge budget went to
    reasoning, the content came back empty with finish_reason=length, and the
    same budget reproduced the same empty reply. The budget must grow."""
    budgets = []

    def fake_chat(prompt, max_tokens=700, temperature=None, thinking=None,
                  model=None, retries=None):
        budgets.append(max_tokens)
        if max_tokens < 256:
            raise llm.EmptyAnswer("glm-5.4: empty content (finish_reason=length)")
        return "Yes"

    with patched(llm, "chat", fake_chat):
        assert judge.judge(QUESTION, "March 3, 2021") is True
    assert budgets == [16, 256]


def test_judge_prompt_follows_the_official_longmemeval_templates():
    q, a, r = "What did I name the plant?", "Fern", "You named it Fern."
    tail = (f"\n\nQuestion: {q}\n\nCorrect Answer: {a}\n\nModel Response: {r}\n\n"
            "Is the model response correct? Answer yes or no only.")
    common = prompts.judge_prompt("single-session-user", q, a, r)
    assert common.startswith("I will give you a question, a correct answer, and a "
                             "response from a model.")
    assert common.endswith(tail)
    assert prompts.judge_prompt("single-session-assistant", q, a, r) == common
    assert prompts.judge_prompt("multi-session", q, a, r) == common
    assert "do not penalize off-by-one errors" in prompts.judge_prompt(
        "temporal-reasoning", q, a, r)
    assert "updated answer" in prompts.judge_prompt("knowledge-update", q, a, r)
    pref = prompts.judge_prompt("single-session-preference", q, a, r)
    assert f"\n\nRubric: {a}\n\n" in pref and "Correct Answer" not in pref
    assert prompts.judge_prompt("some-new-type", q, a, r) == common  # unknown → common
    ab = prompts.judge_prompt("single-session-user", q, a, r, abstention=True)
    assert "unanswerable" in ab and f"\n\nExplanation: {a}\n\n" in ab


def test_abs_questions_use_the_abstention_template():
    s = Script(["yes"])
    q = {"qid": "f4f1d8a4_abs", "question": "q", "answer": "explanation",
         "qtype": "single-session-user"}
    with patched(llm, "chat", s):
        assert judge.judge(q, "INSUFFICIENT") is True
    assert "unanswerable" in s.calls[0]["prompt"]


def test_judge_call_settings():
    s = Script(["No."])
    with patched(llm, "chat", s):
        assert judge.judge(QUESTION, "x") is False
    call = s.calls[0]
    assert call["max_tokens"] == 16      # not 8: the old budget went to thinking
    assert call["thinking"] is False
    assert call["temperature"] == 0.0


# ── llm client ───────────────────────────────────────────────────────────
ENDPOINT = {"GLM_BASE_URL": "https://example.invalid/v4", "GLM_API_KEY": "k"}
def _nosleep(_seconds):
    return None


def _ok(content, prompt_tokens=10, completion_tokens=3):
    return {"choices": [{"message": {"content": content}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": prompt_tokens,
                      "completion_tokens": completion_tokens}}


def _empty():
    return {"choices": [{"message": {"content": ""}, "finish_reason": "length"}]}


def test_chat_never_hands_back_an_empty_completion():
    bodies = iter([_empty(), _empty(), _empty(), _ok("  March 2021  ")])
    seen = []

    def fake_call(url, body, headers, timeout):
        seen.append(body)
        return next(bodies)

    with env(**ENDPOINT), patched(llm, "_call", fake_call), \
            patched(llm.time, "sleep", _nosleep):
        out = llm.chat("prompt", max_tokens=700, temperature=0.2,
                       thinking=True, model="m", retries=4)
    assert out == "March 2021"
    # the ladder: as asked → reasoning off → reasoning off, 2x budget → 4x
    assert [b.get("thinking") for b in seen] == [
        None, {"type": "disabled"}, {"type": "disabled"}, {"type": "disabled"}]
    assert [b["max_tokens"] for b in seen] == [700, 700, 1400, 2800]


def test_chat_raises_when_the_model_never_answers():
    with env(**ENDPOINT), patched(llm, "_call", lambda *a: _empty()), \
            patched(llm.time, "sleep", _nosleep):
        try:
            llm.chat("prompt", max_tokens=10, retries=3)
            raised = False
        except llm.EmptyAnswer:
            raised = True
    assert raised


def test_chat_without_credentials_fails_loudly():
    with env(GLM_BASE_URL="", GLM_API_KEY=""):
        try:
            llm.chat("prompt")
            raised = False
        except llm.LLMError as e:
            raised = "GLM_BASE_URL" in str(e)
    assert raised


def test_http_400_fails_fast_carrying_the_provider_message():
    calls = []

    def fake_call(url, body, headers, timeout):
        calls.append(body)
        raise urllib.error.HTTPError(
            url, 400, "Bad Request", {},
            io.BytesIO(b'{"error":{"code":"1301","message":"sensitive content"}}'))

    with env(**ENDPOINT), patched(llm, "_call", fake_call), \
            patched(llm.time, "sleep", _nosleep):
        try:
            llm.chat("prompt")
            message = ""
        except llm.LLMError as e:
            message = str(e)
    assert "HTTP 400" in message and "1301" in message
    assert len(calls) == 1  # a 4xx is not retried


def test_http_429_is_retried():
    codes = iter([429, 200])

    def fake_call(url, body, headers, timeout):
        if next(codes) == 429:
            raise urllib.error.HTTPError(url, 429, "Too Many Requests", {},
                                         io.BytesIO(b"busy"))
        return _ok("ok")

    with env(**ENDPOINT), patched(llm, "_call", fake_call), \
            patched(llm.time, "sleep", _nosleep):
        assert llm.chat("prompt") == "ok"


def test_usage_is_accounted_per_call():
    llm.reset_usage()
    with env(**ENDPOINT), patched(llm, "_call", lambda *a: _ok("x", 7, 5)):
        llm.chat("prompt")
        llm.chat("prompt")
    assert llm.take_usage() == {"calls": 2, "prompt_tokens": 14,
                                "completion_tokens": 10}
    assert llm.take_usage()["calls"] == 0  # taking resets


def test_embed_without_url_fails_loudly():
    with env(EMBED_URL=""):
        try:
            llm.embed(["x"])
            raised = False
        except llm.LLMError as e:
            raised = "EMBED_URL" in str(e)
    assert raised


# ── forced commit and refusal signature ──────────────────────────────────
def test_forced_commit_never_returns_an_empty_answer():
    with patched(llm, "chat", Script(["[ANSWER]", "   "])):
        try:
            agent.commit_answer("When?", "2023/01/01 (Sun)", "SESSION a:\n- user: hi")
            raised = False
        except agent.AgentError:
            raised = True
    assert raised


def test_whole_prompt_fits_the_cap_and_the_cut_is_visible():
    with env(M3_MAX_PROMPT_CHARS="2000"):
        for size in (0, 10, 1500, 5000, 50000):
            p = agent.fit_prompt(prompts.FINAL_PROMPT, "information", "k" * size,
                                 question="When?", qdate="2023/01/01 (Sun)")
            assert len(p) <= 2000, (size, len(p))
            assert ("...[truncated]" in p) == (size > 1000), size  # room ≈ 1085 chars


REFUSALS = [
    "INSUFFICIENT",
    "The provided information does not contain any mention of the event.",
    "There is no mention of a fence in the provided sessions.",
    "I don't have enough information to answer this question.",
    "There is no information about when the fence was built in the context.",
    "The chat history does not include the date you started remote work.",
    "I couldn't find any record of that in the memory bank.",
    "The answer cannot be determined from the provided information.",
    "Not specified in the given context.",
    "Unclear.",
    "The exact date is unknown.",
    "The exact date is not specified in the context provided.",
    "The user did not mention a sister.",
    "It is not clear from the context.",
    "",
]
COMMITS = [
    ("The exact date is not specified, but based on the context, you most likely "
     "started remote work in March 2021, when you mentioned closing the office "
     "lease and setting up the home desk in the living room with the second monitor."),
    ("You most likely moved to Austin in 2019, since that is when you mention "
     "looking for apartments there."),
    "2019",
    ("March 2021 (most likely), as your first message about the new flat is dated "
     "March 3, 2021."),
    "Most likely March 3, 2021 — the exact day is not specified.",
    "Unclear, but probably around 2019.",
]


def test_refusal_rule_separates_backing_out_from_hedged_commits():
    for a in REFUSALS:
        assert agent.looks_like_refusal(a), a
    for a in COMMITS:
        assert not agent.looks_like_refusal(a), a


# ── action parser ────────────────────────────────────────────────────────
def test_last_marker_wins_even_after_an_earlier_answer():
    act, content = actions.parse_action(
        "[ANSWER] early guess\n[SEARCH] fence repair date\n...\n[ANSWER] April 12")
    assert (act, content) == ("answer", "April 12")
    assert actions.parse_action("[Full] s1") == ("full", "s1")
    assert actions.parse_action("the [lexicon] is not a marker") == (None, "")
    assert actions.parse_action("[answer]\nAnswer: 42") == ("answer", "42")
    assert actions.clean_answer("Sure. [ANSWER]\nContent: 500 Mbps") == "500 Mbps"


# ── tools ────────────────────────────────────────────────────────────────
def test_every_retrieved_session_is_allowed_and_distinct():
    store, summary = make_store()
    assert summary["sessions"] == 5 and summary["turns"] == 25
    for allowed in ({"s1", "s2"}, {"s4"}, set(), ALLOWED, ["s3", "s1", "s1"]):
        for k in (1, 3, 10):
            got = store.initial_context("fence repair cost", allowed, k=k)
            assert set(got) <= set(allowed)
            assert len(got) == len(set(got)) <= k
    assert store.initial_context("fence repair cost", {"s3"}) == ["s3"]


def test_lexical_search_ranks_and_honours_have():
    store, _ = make_store()
    assert store.lexical_search("snake plant Fern", {"s1", "s2", "s3"},
                                have={"s2"}) == []
    assert store.lexical_search("snake plant Fern", {"s1", "s2", "s3"}, set()) == ["s2"]
    # ALL the words first: s5 lacks "fence", so only s3 comes back
    assert store.lexical_search("fence repair", {"s3", "s5"}, set(), k=2) == ["s3"]
    # no session holds every word → ANY-word fallback: both come back
    assert store.lexical_search("fence repair cheap", {"s3", "s5"}, set(), k=2) == ["s3", "s5"]
    # ... bm25-ranked: the session matching more words (s5: 4) outranks the other
    assert store.lexical_search("fence repair garage cheap door", {"s3", "s5"}, set(), k=1) == ["s5"]
    assert store.lexical_search("", {"s1"}, set()) == []
    assert store.lexical_search("the and for", {"s1"}, set()) == []  # stopwords only


def test_semantic_search_ranks_by_distance_and_respects_allowed():
    def onehot(text):
        return ([1, 0, 0, 0] if "remote" in text else [0, 1, 0, 0] if "snake" in text
                else [0, 0, 1, 0] if "fence" in text else [0, 0, 0, 1])

    fake_embed = lambda texts, prompt_name=None, model=None: [
        onehot(t) for t in texts]
    with env(EMBED_URL="https://example.invalid/v1/embeddings"), \
            patched(llm, "embed", fake_embed):
        store, summary = make_store(embed=True)
        assert summary["vectors"] == 5 and summary["dims"] == 4
        got = store.semantic_search("remote", {"s1", "s2", "s3"}, set(), k=2)
        assert got[0] == "s1" and len(got) == 2 and set(got) <= {"s1", "s2", "s3"}
        assert store.semantic_search("remote", {"s1", "s2", "s3"}, have={"s1"})[0] != "s1"
        assert store.semantic_search("remote", {"s2"}, set()) == ["s2"]
        assert store.initial_context("remote", ["s1", "s2", "s3"], k=2)[0] == "s1"


def test_truncation_is_always_visible():
    store, _ = make_store()
    block = store.session_block("s4", max_turns=14, max_chars=400)
    assert block.count("- user:") == 14
    assert "6 more turns not shown" in block and "[Full]" in block and "…" in block
    full = store.full_block("s4")
    assert full.count("- user:") == 20 and "more turns not shown" not in full
    tiny = store.full_block("s4", max_chars=1000)
    assert "truncated" in tiny and len(tiny) < 1200
    assert "not found" in store.full_block("nope")


# ── the ladder ───────────────────────────────────────────────────────────
def test_phase2_fires_only_on_a_refusal():
    store, _ = make_store()
    plant = {"question": "Which plant did I name Fern?", "qdate": "2023/06/10 (Sat) 10:00"}
    s = Script(["The snake plant."])
    with patched(llm, "chat", s):
        r = agent.answer(store, plant, allowed=ALLOWED)
    assert r["phase"] == 1 and r["answer"] == "The snake plant."
    assert r["escalated"] is False and r["rounds"] == 0 and r["queries"] == []
    assert len(s.calls) == 1 and set(r["retrieved"]) <= ALLOWED

    s = Script(["The provided information does not mention any plant.",
                "[LEX] remote work March",
                "[ANSWER] March 3, 2021"])
    with patched(llm, "chat", s):
        r = agent.answer(store, plant, allowed=ALLOWED)
    assert r["phase"] == 2 and r["escalated"] is True
    assert r["answer"] == "March 3, 2021"
    assert [c[0] for c in r["queries"]] == ["lex", "answer"]
    assert r["new_sessions"] == 1 and r["rounds"] == 2
    assert r["phase1_answer"].startswith("The provided information does not")
    assert "March 3, 2021" in s.calls[2]["prompt"]  # the loop saw the new session


def test_empty_forced_commit_escalates_instead_of_returning_nothing():
    store, _ = make_store()
    s = Script(["[ANSWER]", "[ANSWER] March 3, 2021"])
    with patched(llm, "chat", s):
        r = agent.answer(store, QUESTION, allowed=ALLOWED)
    assert r["answer"] == "March 3, 2021" and r["phase"] == 2


def test_no_path_returns_an_empty_answer():
    store, _ = make_store()
    s = Script(["[ANSWER]"] * 7)  # phase 1 + five rounds + the final commit
    with patched(llm, "chat", s):
        try:
            agent.answer(store, QUESTION, allowed=ALLOWED)
            raised = False
        except agent.AgentError:
            raised = True
    assert raised and len(s.calls) == 7


def test_invalid_tool_use_feeds_back_and_still_terminates():
    store, _ = make_store()
    s = Script(["I don't know.",
                "[FULL] nope",           # unknown id → visible feedback next round
                "[SEARCH] nothing here",  # no vectors in this haystack
                "",                       # blank round → still no answer
                "[ANSWER] March 3, 2021"])  # the final forced commit
    with patched(llm, "chat", s), env(M3_MAX_ROUNDS="3"):
        r = agent.answer(store, QUESTION, allowed=ALLOWED)
    assert r["answer"] == "March 3, 2021" and r["rounds"] == 3
    assert [c[0] for c in r["queries"]] == ["full", "search", "answer"]
    assert "not found" in s.calls[2]["prompt"]
    assert "(no new results in the haystack)" in s.calls[3]["prompt"]


def test_keep_refusal_only_replaces_a_forced_guess():
    # phase 2 searched, found nothing new, and the model never answered: the
    # loop's text is a forced guess
    loop = ["I don't know.", "[LEX] remote", "[LEX] work", "Probably March 2021."]
    store, _ = make_store()
    with patched(llm, "chat", Script(loop)), env(M3_MAX_ROUNDS="2"):
        r = agent.answer(store, QUESTION, allowed=ALLOWED)  # default: commit
    assert r["answer"] == "Probably March 2021." and r["model_answered"] is False
    assert r["new_sessions"] == 0 and r["phase1_answer"] == "I don't know."
    with patched(llm, "chat", Script(loop)), \
            env(M3_MAX_ROUNDS="2", M3_LADDER_POLICY="keep-refusal"):
        r = agent.answer(store, QUESTION, allowed=ALLOWED)
    assert r["answer"] == "I don't know." and r["phase"] == 2
    # …but never an answer the model actually gave, even with no new session
    s = Script(["I don't know.", "[FULL] s1", "[ANSWER] March 3, 2021"])
    with patched(llm, "chat", s), env(M3_LADDER_POLICY="keep-refusal"):
        r = agent.answer(store, QUESTION, allowed=ALLOWED)
    assert r["answer"] == "March 3, 2021" and r["model_answered"] is True
    assert r["new_sessions"] == 0 and "[FULL]" in s.calls[2]["prompt"]


def test_per_question_dates_override_the_flat_ones():
    store, _ = make_store()
    own = "SESSION s1 (2023/05/20 (Sat) 02:21):"
    assert store.session_block("s1").startswith(own)
    assert store.full_block("s1").startswith(own.removesuffix(":") + " [FULL]:")
    assert store.session_block("s1", date="2024/01/01 (Mon) 00:00").startswith(
        "SESSION s1 (2024/01/01 (Mon) 00:00):")
    s = Script(["March 3, 2021"])
    with patched(llm, "chat", s):
        r = agent.answer(store, QUESTION, allowed=ALLOWED,
                         dates={"s1": "2024/01/01 (Mon) 00:00"})
    assert "SESSION s1 (2024/01/01 (Mon) 00:00)" in s.calls[0]["prompt"]
    assert r["retrieved"] == ["s1"]


def test_tools_off_never_escalates():
    store, _ = make_store()
    s = Script(["I don't know."])
    with patched(llm, "chat", s):
        r = agent.answer(store, QUESTION, allowed=ALLOWED, ladder=False)
    assert r["phase"] == 1 and len(s.calls) == 1


# ── haystack build ───────────────────────────────────────────────────────
def test_haystack_build_refuses_an_unknown_schema():
    tmp = tempfile.mkdtemp()
    src, db = os.path.join(tmp, "raw.json"), os.path.join(tmp, "h.db")
    with open(src, "w", encoding="utf-8") as f:
        json.dump([{"question_id": "q1",
                    "haystack_sessions": [{"role": "user", "content": "x"}]}], f)
    try:
        build_haystack.build(src, db, embed=False)
        message = ""
    except build_haystack.InputError as e:
        message = str(e)
    assert "yielded no turn" in message
    assert "question_id" in message and "hay_id" in message  # what it saw, what it wants
    assert not os.path.exists(db)
    assert build_haystack.main([src, db, "--no-embed"]) == 2


def test_haystack_needs_an_embed_url_or_an_explicit_no_embed():
    tmp = tempfile.mkdtemp()
    src, db = os.path.join(tmp, "s.jsonl"), os.path.join(tmp, "h.db")
    with open(src, "w", encoding="utf-8") as f:
        f.write(json.dumps(SESSIONS[0]) + "\n")
    with env(EMBED_URL=""):
        assert build_haystack.main([src, db]) == 2          # loud, exit 2
        assert not os.path.exists(db)
        assert build_haystack.main([src, db, "--no-embed"]) == 0
    store = tools.MemoryStore(db)
    assert store._has_vec is False and store._has_fts is True
    assert store.semantic_search("remote", {"s1"}, set()) == []


def test_haystack_accepts_the_legacy_list_layout_too():
    tmp = tempfile.mkdtemp()
    src, db = os.path.join(tmp, "legacy.json"), os.path.join(tmp, "l.db")
    with open(src, "w", encoding="utf-8") as f:
        json.dump([{"session_id": "L1", "hay": [
            {"role": "user", "content": "legacy turn", "date": "2023/01/01 (Sun)"}]}], f)
    s = build_haystack.build(src, db, embed=False)
    assert s["sessions"] == 1 and s["turns"] == 1
    store = tools.MemoryStore(db)
    assert store.lexical_search("legacy turn", {"L1"}, set()) == ["L1"]
