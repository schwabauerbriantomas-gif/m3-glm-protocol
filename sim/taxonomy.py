"""Closed taxonomy of harness problems.

A root cause names a *mechanism of the harness* that let a question fail, not
the topic of the question. The seed is labelled against this list so that the
same cause is spelled the same way across arms, models and splits — SIM merges
entries by root-cause text, and free prose never merges.
"""

# code -> (title, definition, harness surface the optimizer can edit)
CAUSES: dict[str, tuple[str, str, str]] = {
    "ABSTAIN_MISSING": (
        "Forced commit on an unanswerable question",
        ("The reference says the memory does not contain the answer; the "
         "protocol has no way to say so and produced a definite answer."),
        "phase-1 prompt / ladder policy (M3_LADDER_POLICY)",
    ),
    "EVIDENCE_NOT_RETRIEVED": (
        "Answer session never reached the context",
        ("None of the sessions that hold the answer were retrieved in phase 1 "
         "or phase 2, so the model could not have answered from the context."),
        "retrieval: initial_k, embedding, query formulation, search tools",
    ),
    "EVIDENCE_TRUNCATED": (
        "Answer session retrieved, answer statement cut out",
        ("The answer session was in the context, but the turn or the characters "
         "that state the answer were beyond what the harness rendered (first-N "
         "turns, per-turn cut, prompt cap)."),
        "context format: block_max_turns/chars, max_prompt_chars, full_max_chars",
    ),
    "WRONG_COMMITMENT": (
        "Answer visible in the context, wrong definite answer",
        ("The statement holding the answer was rendered; the model still "
         "committed to another entity, date, value, or an outdated fact, or "
         "mis-aggregated across sessions."),
        "answer prompt, reasoning mode, commit budget",
    ),
    "NEVER_ESCALATED": (
        "Wrong phase-1 answer, no escalation",
        ("Phase 1 was wrong, the reply did not match the refusal signature, so "
         "the tool loop never ran although the tools could have found it."),
        "refusal signature (STRONG_REFUSAL / HEDGE_REFUSAL), ladder policy",
    ),
    "ESCALATION_REGRESSION": (
        "Phase 1 was right, phase 2 replaced it",
        ("The forced commit was correct; the escalation searched, got "
         "distracted, and overwrote it with a wrong answer."),
        "ladder policy (commit vs keep-phase-1), phase-2 answer selection",
    ),
    "ESCALATION_FAILED": (
        "Phase 2 ran and still failed",
        ("The loop ran its rounds and the final answer stayed wrong: queries "
         "did not surface the evidence, actions were misparsed, or the loop "
         "answered from the wrong session."),
        "phase-2 prompt, search query formulation, action parsing, max rounds",
    ),
    "JUDGE_FALSE_NEGATIVE": (
        "Answer equivalent to the reference, judged wrong",
        ("The model's answer is correct or semantically equivalent to the "
         "reference; the judge rejected it. Not a harness problem."),
        "none (evaluation)",
    ),
    "OTHER": (
        "Something else",
        "No cause above fits; the rationale must say what happened.",
        "-",
    ),
}

CODES = tuple(CAUSES)

# Causes a harness edit could in principle remove (the headroom set).
HARNESS_CAUSES = tuple(c for c in CODES if c not in ("JUDGE_FALSE_NEGATIVE", "OTHER"))


def render_taxonomy() -> str:
    return "\n".join(f"- {code}: {title}. {definition} (surface: {surface})"
                     for code, (title, definition, surface) in CAUSES.items())
