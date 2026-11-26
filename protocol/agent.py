"""The two-phase ladder.

Phase 1 (cheap): one forced-commit call over the initial retrieval.
Phase 2 (only when phase 1 backed out — or when the bench forces it): the
action loop with tools, ending in a forced commit over everything gathered.

Design rules, each covered by a regression test in tests/test_protocol.py:
  * no path returns an empty answer — an empty forced commit raises;
  * phase 2 fires on a refusal signature, never by default;
  * every tool call is recorded in `queries`.
What that is worth in accuracy is a measurement, not a property of the code:
see results/RESULTS.md.
"""
from __future__ import annotations

import re

from . import actions, llm, tools
from .config import cfg
from .prompts import ACTION_PROMPT, FINAL_PROMPT


class AgentError(Exception):
    """The protocol could not produce an answer."""


# Refusal signature of a forced-commit answer. STRONG phrases count anywhere.
# HEDGE phrases ("not specified", "unclear"…) count only when the answer shows
# no sign of committing, because a committing answer routinely hedges and still
# commits ("the exact date is not specified, but you most likely … in March 2021").
STRONG_REFUSAL = re.compile(
    r"\binsufficient\b"
    r"|\bdoes(?:n't| not) (?:contain|mention|include|provide|specify|state|say)\b"
    r"|\bno mention of\b"
    r"|\bthere is no (?:information|record|mention|reference|indication|detail)s?\b"
    r"|\bno (?:information|record|mention|reference|details?) (?:about|of|on|regarding)\b"
    r"|\bcould(?:n't| not) (?:find|locate|determine|identify)\b"
    r"|\bcan(?:not|'t) be (?:determined|found|answered)\b"
    r"|\bunable to (?:determine|find|answer|locate)\b"
    r"|\b(?:do not|don't) (?:have|recall) (?:any |enough |sufficient )?"
    r"(?:information|details?|records?|memory|memories|context)\b"
    r"|\bnot enough information\b|\bi do(?:n't| not) know\b"
    r"|\bno relevant (?:information|sessions?|context|history)\b",
    re.IGNORECASE)
HEDGE_REFUSAL = re.compile(
    r"\bnot specified\b|\bnot stated\b|\bnot mentioned\b|\bnot included\b|\bunclear\b"
    r"|\bunknown\b|\bnot enough\b|\bno specific\b|\bno record\b|\bnot found\b"
    r"|\bnot clear\b|\bdid not (?:mention|specify|state|provide|say)\b"
    r"|\bno (?:date|details?|explicit)\b|\bcannot answer\b|\bunknowable\b"
    r"|\bnot (?:available|given|provided)\b"
    r"|\bnot (?:in|within) the (?:context|information|sessions?|history|context provided)\b",
    re.IGNORECASE)
COMMIT_MARK = re.compile(
    r"\b(?:most likely|probably|likely|presumably|but|however)\b", re.IGNORECASE)


def looks_like_refusal(answer: str) -> bool:
    a = (answer or "").strip()
    if not a:
        return True
    if a.upper().startswith("INSUFFICIENT") or STRONG_REFUSAL.search(a):
        return True
    return bool(HEDGE_REFUSAL.search(a)) and not COMMIT_MARK.search(a)


def fit_prompt(template: str, slot: str, knowledge: str, **fields) -> str:
    """Fill `template` so that the WHOLE prompt fits M3_MAX_PROMPT_CHARS; the
    knowledge is the only part that gets cut, and the cut is visible."""
    marker = "\n...[truncated]"
    overhead = len(template.format(**fields, **{slot: ""}))
    room = max(500, cfg()["max_prompt_chars"] - overhead - len(marker))
    if len(knowledge) > room:
        knowledge = knowledge[:room] + marker
    return template.format(**fields, **{slot: knowledge})


def commit_answer(question: str, qdate: str, knowledge: str) -> tuple[str, int]:
    """Forced commit: one call. Returns (answer, prompt_chars); an empty answer
    raises instead of being returned as if the model had answered."""
    prompt = fit_prompt(FINAL_PROMPT, "information", knowledge,
                        question=question, qdate=qdate)
    out = llm.chat(prompt, max_tokens=cfg()["commit_max_tokens"])
    ans = actions.clean_answer(out)
    if not ans.strip():
        raise AgentError("forced commit returned an empty answer")
    return ans, len(prompt)


def action_loop(store: tools.MemoryStore, question: dict, allowed, blocks: list,
                have: set, dates: dict | None = None) -> dict:
    """Phase 2: up to M3_MAX_ROUNDS tool rounds, then a forced commit over
    everything gathered if the model never answered."""
    c = cfg()
    dates = dates or {}
    calls: list[tuple[str, str]] = []
    new_sessions = 0
    final = ""
    rounds_used = 0
    model_answered = False
    act = None  # stays None when M3_MAX_ROUNDS is 0: straight to the commit
    for rnd in range(1, c["max_rounds"] + 1):
        rounds_used = rnd
        prompt = fit_prompt(ACTION_PROMPT, "knowledge", tools.render_knowledge(blocks),
                            question=question["question"], rounds_left=c["max_rounds"] - rnd + 1)
        out = llm.chat(prompt, max_tokens=c["loop_max_tokens"])
        act, content = actions.parse_action(out)
        if act is None:  # no marker: the model bled prose — take it as the answer
            final = actions.clean_answer(out)
            calls.append(("answer", ""))
            if final:
                model_answered = True
                break
        elif act == "answer":
            final = content
            calls.append(("answer", ""))
            if final:
                model_answered = True
                break
        elif act == "full":
            sid = content.split()[0] if content.split() else ""
            calls.append(("full", sid))
            if sid in allowed:
                blocks.append((f"full: {sid}",
                               [store.full_block(sid, date=dates.get(sid))]))
                have.add(sid)
            else:
                note = (f"(session id {sid[:40]!r} not found — use an id "
                        "from a SESSION block)")
                blocks.append(("", [note]))
        else:
            content = content.strip().strip('"').strip()
            calls.append((act, content))
            new = (store.semantic_search(content, allowed, have) if act == "search"
                   else store.lexical_search(content, allowed, have))
            label = f"{act}: {content[:60]}"
            if new:
                have.update(new)
                new_sessions += len(new)
                blocks.append((label, [store.session_block(
                    s, c["block_max_turns"], c["block_max_chars"], date=dates.get(s))
                    for s in new]))
            else:
                blocks.append((label, ["(no new results in the haystack)"]))
        if act in (None, "answer") and not final:
            blocks.append(("", ["([Answer] was empty — write the answer after the marker)"]))
    if not final:
        final, _ = commit_answer(question["question"], question.get("qdate", ""),
                                 tools.render_knowledge(blocks))
    return {"answer": final, "rounds": rounds_used, "queries": calls, "phase": 2,
            "new_sessions": new_sessions, "model_answered": model_answered}


def answer(store: tools.MemoryStore, question: dict, allowed=None,
           ladder: bool = True, force_tools: bool = False,
           dates: dict | None = None) -> dict:
    """question = {question, qdate?, answer?, qtype?}. Returns a dict with the
    answer, the phase that produced it (1|2), the rounds and tool calls, the
    phase-1 retrieval (`retrieved`), and — when phase 2 ran — `phase1_answer`,
    `new_sessions` and `model_answered`. `dates` = {session_id: date} overrides
    the sessions' own dates (LongMemEval dates a session per question)."""
    if allowed is None:
        allowed = store.all_sessions()
    c = cfg()
    dates = dates or {}
    sids = store.initial_context(question["question"], allowed, k=c["initial_k"])
    have = set(sids)
    blocks = [("initial retrieval", [store.session_block(
        s, c["block_max_turns"], c["block_max_chars"], date=dates.get(s))
        for s in sids])]
    try:
        a1, chars = commit_answer(question["question"], question.get("qdate", ""),
                                  tools.render_knowledge(blocks))
    except AgentError:
        if not ladder:
            raise
        a1, chars = "", 0  # the cheap path produced nothing: let the tools try
    refused = looks_like_refusal(a1)
    out = {"answer": a1, "phase": 1, "rounds": 0, "queries": [], "retrieved": sids,
           "escalated": False, "prompt_chars": chars}
    if not (ladder and (force_tools or refused)):
        return out
    r2 = action_loop(store, question, allowed, blocks, have, dates)
    final = r2["answer"]
    # keep-refusal: the tools brought nothing new and the model never answered,
    # so the loop's text is a forced guess — the refusal it replaced is the
    # more honest answer and scores better on the unanswerable questions
    if (refused and not force_tools and c["ladder_policy"] == "keep-refusal"
            and not r2["model_answered"] and r2["new_sessions"] == 0):
        final = a1
    return {**r2, "answer": final, "retrieved": sids, "escalated": True,
            "refusal": refused, "phase1_answer": a1}
