# m3-glm-protocol

Agentic memory retrieval protocol for GLM (validated on GLM-4.6/5.3-flash-class
models via OpenAI-compatible APIs), based on the M3-Agent paper methodology
(Apache-2.0, ByteDance-Seed) — **without the RL model**.

## Why

Loading an entire memory corpus into the LLM context is expensive **and fails**:

| Strategy | Context / question | Accuracy* |
|---|---|---|
| Full-context dump (everything in the prompt) | ~28K tokens | **5.3%** |
| Paper protocol: forced-commit + action loop | ~4-6K tokens | **49.5%** |
| + tool scaffold (semantic / lexical / full-session) | ~6-10K tokens | **56.2%** |

*Same 210 questions, same judge, GLM prompted (no RL, no fine-tuning).
Measured on a LongMemEval-S-derived haystack (details in `results/RESULTS.md`).

The failure of full-context is not retrieval — the model *quotes the right
session* and still refuses to commit ("no specific date mentioned"). The cure
is the **control protocol**: binary actions (`[Answer]` / `[Search]`), a hard
forced-commit rule, and a two-phase ladder that only escalates when the first
pass commits nothing.

## The protocol (what the paper attributes to RL, achieved with prompts)

1. **Binary action loop** (max N rounds): the model either answers or searches.
   No "insufficient information" allowed mid-loop.
2. **Forced commit** (verbatim from `mmagent/prompts.py`, Apache-2.0):
   > Your final answer must be definite and specific — even if the information
   > is partial or ambiguous, you must infer... Do not refuse to answer or say
   > that the answer is unknowable.
3. **Two-phase ladder** (our addition, regression-proof by construction):
   - Phase 1: one cheap forced-commit over the initial retrieval.
   - Phase 2 (only if phase 1 injected nothing usable): escalate to the tool
     loop — semantic re-query, lexical FTS5, full-session fetch.
   - Phase 2 never fires when phase 1 worked → it cannot break a working path.

## Layout

```
protocol/
  config.py    # endpoints via env vars (no keys in code)
  llm.py       # OpenAI-compatible chat + embeddings client
  prompts.py   # action prompt, forced-commit final, entailment judge
  actions.py   # [ANSWER]/[SEARCH]/[LEX]/[FULL] parser
  tools.py     # MemoryStore: sqlite turns + embeddings + FTS5 + full session
  judge.py     # entailment judge (Yes/No)
  agent.py     # the validated loop (ladder included)
bench/
  build_haystack.py  # LongMemEval-S session JSON -> sqlite haystack
  run_bench.py       # runs the protocol over a haystack + question set
results/
  RESULTS.md         # the measured evidence
```

## Quick start

```bash
export GLM_BASE_URL="https://api.z.ai/api/paas/v4"   # any OpenAI-compatible API
export GLM_API_KEY="..."
export GLM_MODEL="glm-4.6"
export EMBED_URL="http://127.0.0.1:8860/v1/embeddings"  # OpenAI-compatible embeddings
export EMBED_MODEL="embeddinggemma-2"

python -m bench.build_haystack longmemeval_s.json haystack.db
python -m bench.run_bench haystack.db questions.jsonl results.jsonl
```

## Honest limits

- Judge is an LLM entailment check (Yes/No) — relative comparisons are valid;
  absolute numbers carry judge noise.
- The RL model of the paper (Qwen3-32B + GRPO multi-turn) is **not** reproduced
  here; this is the prompted protocol, which captures the large majority of the
  gap in our measurements (+44 pts over full-context, +6.7 pts from scaffolding).
- Escalation doubles-ish wall time per question (~35-65 s vs ~25 s) — it only
  pays when the cheap pass fails.

## License

MIT for this code. The prompts quoted from M3-Agent are Apache-2.0
(ByteDance-Seed/M3-Agent). Paper: arXiv 2508.09736.
