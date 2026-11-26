"""Prompts.

ACTION_PROMPT and FINAL_PROMPT are this protocol's own text. They adapt ideas
from the M3-Agent paper (ByteDance-Seed/M3-Agent, mmagent/prompts.py,
Apache-2.0, arXiv 2508.09736) — chiefly the forced-commit rule ("the answer
must be definite… do not refuse") — but they are NOT verbatim copies of the
paper's prompts. Whatever is measured in results/RESULTS.md was measured with
the exact text in this file.

The judge templates are LongMemEval's official ones, one per question type,
carried over from the runner used for the first measurements (2026-11-22).
"""

ACTION_PROMPT = """You are an agent answering a question about a long chat history using tools.

Tools:
- [Search] <keywords> — semantic search over the memory bank; retrieves up to 3 related sessions.
- [Lex] <words> — exact keyword search (names, dates, product names, numbers); retrieves up to 3 sessions containing those words.
- [Full] <session id> — retrieve the COMPLETE content of a session already listed below (use it if a SESSION block looks truncated for what you need).
- [Answer] <answer> — give the final answer.

First think briefly (2-3 sentences) about what is known and what is missing. Then output exactly ONE action on its own line. Keyword queries must be compact (max 12 words) and must NOT repeat earlier queries — vary the angle. For "when did X happen" questions, search the specific event plus date words.

You have {rounds_left} rounds left.

Question: {question}

Knowledge:
{knowledge}

Output:"""

# Forced commit — the single highest-leverage prompt in the protocol: the model
# is not allowed to back out, it has to commit to the most reasonable answer.
FINAL_PROMPT = """Based on all the information provided, answer the question. If multiple pieces of information are relevant, synthesize them into one clear, definitive answer. Resolve any minor contradictions in favor of the most specific, most recent statement.

Your final answer must be definite and specific — even if the information is partial or ambiguous, you must infer the most reasonable, most likely answer from the context. Do not refuse to answer or say that the answer is unknowable. You must include concrete details (names, dates, numbers) wherever the context supports them.

Question asked on {qdate}: {question}

Information:
{information}

Output your final answer now:"""

# ── Judge ─────────────────────────────────────────────────────────────────
# `official` (default): LongMemEval's per-type templates. `generic`: a cheaper
# one-shot entailment check — measured as more lenient than the official one
# (see results/RESULTS.md), kept for relative comparisons only.
JUDGE_PROMPT = """You are evaluating whether a reference answer can be logically inferred from a response, both about the same conversation.

Question type: {qtype}
Question: {question}
Reference answer: {answer}
Response: {response}

If the response contains the key facts of the reference answer (or they can be logically inferred from it), answer Yes. If it contradicts them, omits the key facts, or answers a different question, answer No.

Answer with exactly one word, Yes or No."""

_JUDGE_COMMON = (
    "I will give you a question, a correct answer, and a response from a model. "
    "Please answer yes if the response contains the correct answer. Otherwise, "
    "answer no. If the response is equivalent to the correct answer or contains "
    "all the intermediate steps to get the correct answer, you should also "
    "answer yes. If the response only contains a subset of the information "
    "required by the answer, answer no. ")
_JUDGE_TEMPORAL = (
    "In addition, do not penalize off-by-one errors for the number of days. "
    "If the question asks for the number of days/weeks/months, etc., and the "
    "model makes off-by-one errors (e.g., predicting 19 days when the answer "
    "is 18), the model's response is still correct. ")
_JUDGE_KNOWLEDGE_UPDATE = (
    "I will give you a question, a correct answer, and a response from a model. "
    "Please answer yes if the response contains the correct answer. Otherwise, "
    "answer no. If the response contains some previous information along with "
    "an updated answer, the response should be considered as correct as long "
    "as the updated answer is the required answer.")
_JUDGE_PREFERENCE = (
    "I will give you a question, a rubric for desired personalized response, "
    "and a response from a model. Please answer yes if the response satisfies "
    "the desired response. Otherwise, answer no. The model does not need to "
    "reflect all the points in the rubric. The response is correct as long as "
    "it recalls and utilizes the user's personal information correctly.")


_JUDGE_ABSTENTION = (
    "I will give you an unanswerable question, an explanation, and a response "
    "from a model. Please answer yes if the model correctly identifies the "
    "question as unanswerable. The model could say that the information is "
    "incomplete, or some other information is given but the asked information "
    "is not.\n\nQuestion: {question}\n\nExplanation: {answer}\n\n"
    "Model Response: {response}\n\nDoes the model correctly identify the "
    "question as unanswerable? Answer yes or no only.")


def judge_prompt(qtype: str, question: str, answer, response: str,
                 abstention: bool = False) -> str:
    """LongMemEval judge prompt for one (question, reference, response) triple.
    abstention=True uses the official template for unanswerable questions
    (question ids ending in `_abs`). Unknown question types fall back to the
    common template."""
    if abstention:
        return _JUDGE_ABSTENTION.format(question=question, answer=answer,
                                        response=response)
    qtype = qtype or ""
    head = _JUDGE_COMMON
    if qtype == "temporal-reasoning":
        head += _JUDGE_TEMPORAL
    elif qtype == "knowledge-update":
        head = _JUDGE_KNOWLEDGE_UPDATE
    elif qtype == "single-session-preference":
        head = _JUDGE_PREFERENCE
    label = "Rubric" if qtype == "single-session-preference" else "Correct Answer"
    return (f"{head}\n\nQuestion: {question}\n\n{label}: {answer}\n\n"
            f"Model Response: {response}\n\n"
            "Is the model response correct? Answer yes or no only.")
