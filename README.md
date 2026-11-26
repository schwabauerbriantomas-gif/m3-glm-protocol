# m3-glm-protocol

Agentic memory protocol for GLM models behind an OpenAI-compatible API: a
**forced commit** over a small retrieval first, escalated to a tool loop only
when that pass refuses. It adapts the M3-Agent paper's methodology
(Apache-2.0, ByteDance-Seed) with prompts alone — no RL, no fine-tuning — and
it is measured end to end on LongMemEval-S with that benchmark's official judge.

## Why

Given a large memory dump, a prompted model tends to *quote the right session
and still refuse to commit*. The protocol removes the ways out:

1. **Forced commit.** Phase 1 gets the top-5 sessions for the question and has
   to answer: definite, specific, one line. Reasoning is off by default
   (`M3_THINKING`), so the token budget cannot be eaten by hidden
   chain-of-thought.
2. **Refusal signature → tool loop.** Only if the phase-1 answer reads as a
   refusal does phase 2 start: up to `M3_MAX_ROUNDS` rounds of `[Search]`
   (semantic re-query), `[Lex]` (FTS5), `[Full]` (complete session) and
   `[Answer]`.
3. **No empty answer.** An empty reply is never returned as an answer: every
   call retries on a fixed ladder (as asked → reasoning off → 2x budget →
   4x budget), phase 1 included.

The prompts are an *adaptation* of the paper's, not a verbatim copy.

## Results

LongMemEval-S, all 500 questions, judge glm-5.4 for every arm, one run per
arm, zero error rows:

| Arm | Accuracy | Wilson 95% | Phase 2 ran on | Prompt tokens / q (median) |
|---|---|---|---|---|
| glm-5.3-flash, ladder | 392/500 = 78.4% | 74.6–81.8 | 16 | 4,676 |
| glm-5.4, ladder | 400/500 = 80.0% | 76.3–83.3 | 19 | 4,677.5 |
| glm-5.3-flash, always | 401/500 = 80.2% | 76.5–83.5 | 500 | 9,962 |
| glm-5.4, always | 402/500 = 80.4% | 76.7–83.6 | 500 | 9,748.5 |

- **No pairwise difference is significant** (McNemar exact, 0.30 ≤ p ≤ 1.00).
  Re-running the identical phase-1 procedure flipped 27–29 of 500 verdicts,
  so gaps of 1–2 pp sit below the noise floor.
- **Phase 1 alone carries the ladder arms** (391 and 401 correct without
  phase 2). Tools on every question cost 2.4–2.7x the prompt tokens and about
  3x the latency for +0.4 to +1.8 pp.
- **The failures are not retrieval failures.** An answer session is in the
  top-5 on 491/500 questions, and on 90–92% of the wrong answers.
- **The judge is one of the two models.** Re-judged with glm-5.3-flash, the
  ladder arms score 78.6% and 78.8% (agreement 98.2–98.4%, kappa 0.95) and
  the gap between them shrinks from 8 answers to 1; the always arms score
  80.2% and 80.0% (kappa 0.91–0.94). No pair is significant under either
  judge. The judge is not deterministic either: a second pass of that
  re-judge over the same answers moved 7 of 500 verdicts.

Provenance of every number, the 2026-11-22 runs and their caveats:
`results/RESULTS.md`.

## Layout

```
protocol/   forced commit + action loop + tools + official judge (stdlib only)
bench/      LongMemEval converter, haystack builder, benchmark runner
recall/     reference port of the production retrieval gate (docs/RECALL.md)
scripts/    publish a run, re-judge it, rebuild the result tables
tests/      stdlib runner; a fake LLM over a real sqlite store, no network
results/    RESULTS.md + published runs: complete rows, verdicts, summaries
```

## Quick start

Python 3.12+, no third-party packages. You need an OpenAI-compatible chat
endpoint and an OpenAI-compatible embeddings endpoint; the bench refuses to
run without vectors (`EMBED_URL`).

```bash
export GLM_BASE_URL="https://api.z.ai/api/paas/v4"
export GLM_API_KEY="..."
export GLM_MODEL="glm-5.3-flash"
export JUDGE_MODEL="glm-5.4"          # optional: judge != answerer
export EMBED_URL="http://127.0.0.1:8860/v1/embeddings"
export EMBED_MODEL="embeddinggemma-2"

# 1. official release — 278,025,796 bytes, sha256 08d8dad4…7894
curl -L -o longmemeval_s \
  https://huggingface.co/datasets/xiaowu0162/longmemeval/resolve/main/longmemeval_s
# 2. -> data/sessions.jsonl (19,206 sessions) + data/questions.jsonl (500)
python -m bench.prepare_longmemeval longmemeval_s data/
# 3. -> haystack.db: FTS5 index + 768-d vectors, one document per session
python -m bench.build_haystack data/sessions.jsonl haystack.db
# 4. run — one directory per arm; the runner resumes its results.jsonl
mkdir -p runs/flash_ladder
python -m bench.run_bench haystack.db data/questions.jsonl runs/flash_ladder/results.jsonl \
    --tools ladder --judge official --workers 4 \
    --summary runs/flash_ladder/summary.json \
    --per-question runs/flash_ladder/per_question.csv
```

- `--tools ladder` (default) runs phase 2 only on a refusal; `--tools always`
  forces the tool loop on every question; `--tools off` is the forced commit
  alone.
- `--limit 20 --seed 20261122` for a first sample.
- The runner resumes an existing `results.jsonl` when its configuration
  fingerprint (model, prompts budget, judge, tools, code digest) matches, and
  exits non-zero if any question ended in an error. Re-run the same command
  to retry them.
- Worker count and the provider's rate limit (`HTTP 429`, code 1302): two
  ladder arms at four workers each ran with zero errors; two arms at six
  workers each sharing one judge hit the limit. `--tools always` issues more
  calls per question and left 6–8% of the rows in error at four workers
  (run two arms at a time); the in-run retry and one re-run brought both to
  zero.

## Publishing a run

A result belongs in `results/<date>/` only with its provenance, and no number
is typed by hand:

```bash
# 1. checks, then copies. Refuses a run made by other code (the digest in
#    summary.json must be this checkout's), error rows, files that disagree
#    with each other, a credential-looking string, and a file already
#    published under the same arm name.
python scripts/publish_run.py runs/flash_ladder --arm flash_ladder --dest results/<date>
# 2. cross-judge: the judge is one of the compared models, so re-judge the
#    saved answers with the other one. The agent is not re-run; resumable.
python scripts/rejudge.py runs/flash_ladder/results.jsonl data/questions.jsonl \
    --judge-model glm-5.3-flash
python scripts/publish_run.py runs/flash_ladder --arm flash_ladder \
    --dest results/<date> --rejudge --overwrite
# 3. rebuild every table of results/RESULTS.md from the published files
python scripts/report_results.py results/<date> --questions data/questions.jsonl
```

`rows.<arm>.jsonl` is the complete row of every question (the model's answers,
its queries, the ids it retrieved; no conversation text). That is what makes
each figure of `RESULTS.md` re-countable from the repository alone — a test
rebuilds the tables and fails if the document carries a line the script does
not produce.

## Tests

```bash
python tests/run_tests.py        # 77 tests, offline
```

CI (`.github/workflows/ci.yml`): `compileall`, `ruff==0.17.6` and the suite on
Python 3.12 / 3.13 / 3.14. Twenty-two of the tests cover `scripts/` and the
published artifacts: the tables of `results/RESULTS.md` are rebuilt from
`results/`, and a test fails if the document carries a table line the script
does not produce.

## Configuration (environment)

| Variable | Default | Meaning |
|---|---|---|
| `GLM_BASE_URL` `GLM_API_KEY` `GLM_MODEL` | – / – / `glm-5.3-flash` | chat endpoint (OpenAI-compatible); keys are read from the environment only |
| `JUDGE_MODEL` | `GLM_MODEL` | model used by the judge |
| `EMBED_URL` `EMBED_MODEL` | – / `embeddinggemma-2` | embeddings endpoint |
| `M3_THINKING` | `off` | reasoning mode of every chat call |
| `M3_TEMPERATURE` | `0.2` | sampling temperature |
| `M3_RETRIES` `M3_TIMEOUT` | `4` / `180` | attempts per call / seconds per request |
| `M3_MAX_ROUNDS` | `5` | phase-2 action-loop rounds |
| `M3_MAX_PROMPT_CHARS` | `24000` | hard cap on a formatted prompt |
| `M3_INITIAL_K` | `5` | sessions retrieved for phase 1 |
| `M3_BLOCK_MAX_TURNS` `M3_BLOCK_MAX_CHARS` | `14` / `400` | size of a session block |
| `M3_FULL_MAX_CHARS` | `16000` | size of a `[Full]` fetch |
| `M3_COMMIT_MAX_TOKENS` `M3_LOOP_MAX_TOKENS` | `700` / `1000` | answer budget, phase 1 / per loop round |
| `M3_LADDER_POLICY` | `commit` | `commit` = phase 2 always replaces the phase-1 answer; `keep-refusal` = keeps the refusal when the tools found no new session and the model never answered |

## Honest limits

- The judge is an LLM entailment check (yes/no, temperature 0). Paired
  comparisons between arms are the robust reading; absolute numbers carry
  judge noise — `results/RESULTS.md` reports the cross-judge agreement.
- Every answer is forced. On questions whose ground truth is "there is not
  enough information" the protocol pays for that; the `_abs` accuracy is
  reported separately.
- Phase 2 fires on a *guess* about what a refusal looks like. When that guess
  is wrong, phase 2 can replace a right answer with a wrong one — the
  regressions are counted, not assumed away. On this benchmark the signature
  fired on 3–4% of questions and caught 7–9% of the phase-1 errors.
- One run per arm. At temperature 0.2 the same phase-1 procedure, run twice,
  disagreed on 27–29 of 500 verdicts; treat 1–2 pp gaps between arms as noise.
- The paper's RL model (Qwen3-32B + GRPO multi-turn) is not reproduced here.
- Measured on one benchmark (LongMemEval-S) and GLM models; other models and
  other embeddings were not measured.

## License

MIT for this code. The prompts are adapted from M3-Agent (Apache-2.0,
ByteDance-Seed/M3-Agent). Paper: arXiv 2508.09736.
