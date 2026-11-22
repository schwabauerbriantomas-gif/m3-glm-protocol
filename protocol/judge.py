"""Entailment judge — mirrors the paper's web-branch reward (binary Yes/No)."""
from . import llm
from .prompts import JUDGE_PROMPT


def judge(question: dict, response: str) -> bool:
    """question = {qtype, question, answer}. True iff the key facts of the
    reference answer are present or logically inferable from the response."""
    out = llm.chat(JUDGE_PROMPT.format(
        qtype=question.get("qtype", ""), question=question.get("question", ""),
        answer=question.get("answer", ""), response=response or ""), max_tokens=8)
    return out.strip().lower().startswith("yes")
