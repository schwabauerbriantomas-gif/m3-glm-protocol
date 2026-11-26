"""Entailment judge — LongMemEval's official templates, by question type.

A verdict is True or False. Anything the judge model does that is not a clear
yes/no raises JudgeError — it is never folded into a silent False. (The first
published version of this file gave the judge 8 tokens with reasoning on; the
model spent them thinking, the content came back empty, and every answer in
the run was scored as wrong.)
"""
from __future__ import annotations

import re

from . import llm, prompts
from .config import cfg

_YES = re.compile(r"\byes\b", re.IGNORECASE)
_NO = re.compile(r"\bno\b", re.IGNORECASE)
STYLES = ("official", "generic")
# The official judge gets 10 tokens. These are the budgets of the successive
# attempts — see judge().
JUDGE_BUDGETS = (16, 256, 1024)


class JudgeError(Exception):
    """The judge model did not produce a readable yes/no verdict."""


def parse_verdict(text: str | None) -> bool | None:
    """The first yes/no token decides: 'Yes, because…' → True, 'No.' → False.
    'Maybe', '' or a reply with neither word → None."""
    t = text or ""
    y, n = _YES.search(t), _NO.search(t)
    if y and n:
        return y.start() < n.start()
    if y:
        return True
    if n:
        return False
    return None


def judge(question: dict, response: str, style: str = "official",
          model: str | None = None, attempts: int = 3) -> bool:
    """question = {question, answer, qtype?}. An empty response is wrong
    without a model call; an unreadable judge reply raises JudgeError."""
    if style not in STYLES:
        raise ValueError(f"unknown judge style {style!r}; expected one of {STYLES}")
    if not (response or "").strip():
        return False
    q, a = str(question["question"]), question["answer"]
    qtype = str(question.get("qtype") or "")
    # LongMemEval marks its unanswerable questions with an `_abs` id suffix and
    # scores them with a dedicated template.
    abstention = "_abs" in str(question.get("qid") or "")
    if style == "official" or abstention:
        prompt = prompts.judge_prompt(qtype, q, a, response, abstention=abstention)
    else:
        prompt = prompts.JUDGE_PROMPT.format(
            qtype=qtype, question=q, answer=a, response=response)
    judge_model = model or cfg()["judge_model"] or None
    last = None
    # Each attempt raises the budget: a judge model can spend the whole budget
    # before the yes/no (the content comes back empty, finish_reason=length)
    # and retrying the SAME budget reproduces the same empty reply — seen live
    # with GLM-5.4 on 2026-11-26, eight times in a row up to 64 tokens.
    for budget in JUDGE_BUDGETS[:max(1, attempts)]:
        try:
            raw = llm.chat(prompt, max_tokens=budget, temperature=0.0,
                           thinking=False, model=judge_model)
        except llm.LLMError as e:  # still empty after the transport ladder
            last = f"{type(e).__name__}: {e}"
            continue
        verdict = parse_verdict(raw)
        if verdict is not None:
            return verdict
        last = raw
    raise JudgeError(f"judge returned no yes/no verdict after "
                     f"{min(max(1, attempts), len(JUDGE_BUDGETS))} attempt(s): {last!r}")
