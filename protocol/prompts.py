"""Prompts — the action prompt and forced-commit are verbatim adaptations of
the M3-Agent protocol (mmagent/prompts.py, Apache-2.0, arXiv 2508.09736).

The decisive piece is prompt_answer_with_retrieval_final (forced commit):
without it the model "quotes the right session" and still refuses to answer
(measured: 5.3% vs 49.5% accuracy on the same questions).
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

# Forced commit — verbatim semantics from the paper (this is the single
# highest-leverage prompt in the whole protocol: +44 pts in our ablation).
FINAL_PROMPT = """Based on all the information provided, answer the question. If multiple pieces of information are relevant, synthesize them into one clear, definitive answer. Resolve any minor contradictions in favor of the most specific, most recent statement.

Your final answer must be definite and specific — even if the information is partial or ambiguous, you must infer the most reasonable, most likely answer from the context. Do not refuse to answer or say that the answer is unknowable. You must include concrete details (names, dates, numbers) wherever the context supports them.

Question asked on {qdate}: {question}

Information:
{information}

Output your final answer now:"""

# Entailment judge (paper's web branch uses GPT-4o with this shape; any
# instruction-following model works). Returns the raw verdict text.
JUDGE_PROMPT = """You are evaluating whether a reference answer can be logically inferred from a response, both about the same conversation.

Question type: {qtype}
Question: {question}
Reference answer: {answer}
Response: {response}

If the response contains the key facts of the reference answer (or they can be logically inferred from it), answer Yes. If it contradicts them, omits the key facts, or answers a different question, answer No.

Answer with exactly one word, Yes or No."""
