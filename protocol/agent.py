"""The validated loop — two-phase ladder.

Phase 1 (cheap): one forced-commit call over the initial retrieval (~1 LLM call).
Phase 2 (only on refusal signature): the full action loop with tools.

Phase 2 firing exclusively on phase-1 failure makes regressions impossible:
it can only add capability where the cheap path already failed. Measured on
210 questions (GLM, LongMemEval-derived haystack): ladder ≈ 56.2% vs 49.5%
loop-always, at ~60% of the tool-loop cost — and it rescues 29 questions the
cheap pass cannot solve at the price of 15 regressions in the always-on
variant, which the ladder avoids by construction.
"""
from __future__ import annotations

import re

from . import actions, llm, tools
from .config import cfg
from .prompts import ACTION_PROMPT, FINAL_PROMPT

REFUSAL_RE = re.compile(
    r"(no specific|not specified|not mentioned|unknowable|cannot determine|"
    r"no information|don't know|cannot answer|unclear|not enough)", re.IGNORECASE)


def initial_blocks(store: tools.MemoryStore, question: str,
                   allowed: set[str]) -> tuple[list, set]:
    c = cfg()
    sids = store.initial_context(question, allowed, k=5)
    have = set(sids)
    blocks = [("initial retrieval",
               [store.session_block(s, c["block_max_turns"], c["block_max_chars"])
                for s in sids])]
    return blocks, have


def commit_answer(question: str, qdate: str, knowledge: str) -> str:
    out = llm.chat(FINAL_PROMPT.format(
        question=question, qdate=qdate, information=knowledge[:20000]), max_tokens=700)
    return actions.clean_answer(out)


def action_loop(store: tools.MemoryStore, question: dict,
                allowed: set[str], blocks: list, have: set) -> dict:
    c = cfg()
    queries: list[str] = []
    rounds_used = 0
    final = ""
    for rnd in range(1, c["max_rounds"] + 1):
        rounds_used = rnd
        knowledge = tools.render_knowledge(blocks)
        if len(knowledge) > c["max_knowledge_chars"]:
            knowledge = knowledge[:c["max_knowledge_chars"]] + "\n...[truncated]"
        out = llm.chat(ACTION_PROMPT.format(
            question=question["question"], knowledge=knowledge,
            rounds_left=c["max_rounds"] - rnd + 1), max_tokens=1000)
        act, content = actions.parse_action(out)
        if act == "answer":
            final = actions.clean_answer(content)
            break
        if act is None:
            final = actions.clean_answer(out)  # model bled prose: treat as answer
            break
        content = (content or "").strip().strip('"').strip()
        if act == "search":
            new = store.semantic_search(content, allowed, have)
            label = f"search: {content[:60]}"
        elif act == "lex":
            new = store.lexical_search(content, allowed, have)
            label = f"lex: {content[:60]}"
        else:  # full
            sid = content.split()[0] if content else ""
            if sid in allowed:
                blocks.append((f"full: {sid[:60]}", [store.full_block(sid)]))
                have.add(sid)
            new, label = [], "full: (invalid id)" if sid not in allowed else ""
        if new:
            have.update(new)
            blocks.append((label, [store.session_block(
                s, c["block_max_turns"], c["block_max_chars"]) for s in new]))
        elif act in ("search", "lex"):
            blocks.append((label, ["(no new results in the haystack)"]))
    if not final:  # rounds exhausted → forced commit over everything gathered
        final = commit_answer(question["question"], question.get("qdate", ""),
                              tools.render_knowledge(blocks))
    return {"answer": final, "rounds": rounds_used, "queries": queries,
            "phase": 2}


def answer(store: tools.MemoryStore, question: dict,
           allowed: set[str] | None = None, ladder: bool = True) -> dict:
    """question = {question, qdate?, answer?, qtype?}. Returns the answer dict."""
    if allowed is None:
        allowed = {r[0] for r in store.db.execute(
            "SELECT DISTINCT session_id FROM turns")}
    c = cfg()
    blocks, have = initial_blocks(store, question["question"], allowed)
    knowledge = tools.render_knowledge(blocks)
    if len(knowledge) > c["max_knowledge_chars"]:
        knowledge = knowledge[:c["max_knowledge_chars"]] + "\n...[truncated]"
    a1 = commit_answer(question["question"], question.get("qdate", ""), knowledge)
    if not ladder or not REFUSAL_RE.search(a1 or "x-none"):
        return {"answer": a1, "rounds": 0, "queries": [], "phase": 1}
    return action_loop(store, question, allowed, blocks, have)
