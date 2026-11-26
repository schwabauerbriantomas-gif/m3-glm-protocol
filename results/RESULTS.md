# Results — what was measured, with what, and what it does not say

Every count below is a count over raw per-question verdict files, not a
re-typing. There are several generations of measurements and they are **not
comparable to each other** — populations, judges and harnesses differ. Each
one states its own.

## 1. 2026-11-26 — repaired harness, full LongMemEval-S (500 questions)

**Setup.** Official release `longmemeval_s` (sha-256
`08d8dad4be43ee2049a22ff5674eb86725d0ce5ff434cde2627e5e8e7e117894`) →
`bench/prepare_longmemeval.py` → 19,206 sessions / 199,641 turns. One 768-d
EmbeddingGemma-2 vector per session (prompt on the query side only).
Retrieval = top-5 of the question's own haystack (median 48 sessions, median
490,360 chars). Judge = the official LongMemEval templates, including the
abstention template for the 30 `_abs` questions; judge model glm-5.4 for
**every** arm, temperature 0, the first yes/no token decides. Answerer:
temperature 0.2, reasoning off, 4 workers. Code digest `4421f9338b01`, the
same for the four arms (the runner refuses to resume a file produced by
other code). Per-question verdicts and summaries: `results/2026-11-26/`.

| Arm | Judged | Errors | Accuracy | Wilson 95% | Phase 2 ran on | Rescues / regressions | Phase 1 alone | Prompt tokens / q (median, mean) |
|---|---|---|---|---|---|---|---|---|
| glm-5.3-flash, ladder | 500 | 0 | 392 = 78.4% | 74.6–81.8 | 16 (3.2%) | 2 / 1 | 391 = 78.2% | 4,676, 5,482 |
| glm-5.4, ladder | 500 | 0 | 400 = 80.0% | 76.3–83.3 | 19 (3.8%) | 3 / 4 | 401 = 80.2% | 4,677.5, 5,425 |
| glm-5.3-flash, always | 500 | 0 | 401 = 80.2% | 76.5–83.5 | 500 (100%) | 48 / 35 | 388 = 77.6% | 9,962, 15,030 |
| glm-5.4, always | 500 | 0 | 402 = 80.4% | 76.7–83.6 | 500 (100%) | 40 / 40 | 402 = 80.4% | 9,748.5, 12,923 |

`ladder` = phase 2 only when the phase-1 reply carries the refusal signature;
`always` = tools offered on every question. "Phase 1 alone" re-counts each
question by its phase-1 verdict. Cost per question, flash ladder / glm-5.4
ladder / flash always / glm-5.4 always: calls mean 2.28 / 2.29 / 5.27 / 4.87;
latency median 5.5 / 4.8 / 17.6 / 16.0 s; prompt tokens over the run 2,741,086
/ 2,712,542 / 7,514,880 / 6,461,428.

**Paired comparisons** (same 500 questions; McNemar exact; CI = Wald on the
discordant pairs):

| Pair | Correct | Only A / only B | Difference (B − A) | 95% CI | p |
|---|---|---|---|---|---|
| ladder: glm-5.3-flash (A) vs glm-5.4 (B) | 392 / 400 | 19 / 27 | +1.6 pp | −1.1 to +4.3 | 0.302 |
| always: glm-5.3-flash (A) vs glm-5.4 (B) | 401 / 402 | 31 / 32 | +0.2 pp | −2.9 to +3.3 | 1.000 |
| glm-5.3-flash: ladder (A) vs always (B) | 392 / 401 | 39 / 48 | +1.8 pp | −1.9 to +5.5 | 0.391 |
| glm-5.4: ladder (A) vs always (B) | 400 / 402 | 37 / 39 | +0.4 pp | −3.0 to +3.8 | 0.909 |

**What it says**

1. **Forced commit carries the score.** On ~4,680 prompt tokens (median),
   phase 1 alone answers 391/500 and 401/500 correctly. Phase 2 with the
   ladder ran on 16 and 19 questions and netted +1 and −1.
2. **Always-on tools do not pay.** With tools on every question the model
   answered inside the loop on 436/500 and 473/500 questions, mostly in
   round 1 (median rounds 1), for 2.7x / 2.4x the prompt tokens and 3.2x /
   3.3x the median latency of the ladder arm. The paired gain is +1.8 pp
   (p = 0.39) for glm-5.3-flash and +0.4 pp (p = 0.91) for glm-5.4. The
   "+6.7 pts from the tool scaffold" of 2026-11-22 (section 2) does not
   replicate here.
3. **Run-to-run noise is larger than every arm difference.** Phase 1 is the
   same procedure in the ladder and in the always arm; re-run, it flips
   29/500 verdicts for glm-5.3-flash (391 vs 388) and 27/500 for glm-5.4
   (401 vs 402). One run per arm cannot resolve differences of 1–2 pp.
4. **glm-5.4 vs glm-5.3-flash: +1.6 pp on the ladder arm (p = 0.30) and
   +0.2 pp with tools always on (p = 1.00).** Neither is significant. At
   n = 500 the ladder comparison excludes a gap larger than 4.3 pp in
   either direction; it does not establish parity.
5. **Errors are not retrieval failures.** Recall@5 is 491/500 = 98.2% in
   every arm. Of the wrong answerable questions, the answer session was in
   the top-5 for 73/81 (flash) and 69/77 (glm-5.4) on the ladder arm, and
   for 68/74 and 71/78 with tools always on.
6. **The refusal signature is a weak trigger.** It fired on 16 and 19
   questions. The phase-1 answer was wrong in 10 of the 16 and 7 of the 19
   (62.5% and 36.8%; base rate 21.6% and 20.0%), which is 10 of the 109 and
   7 of the 99 phase-1 errors. It was not re-tuned on this benchmark.
7. **Unanswerable questions** (30 `_abs`): 3/30 and 7/30 on the ladder,
   5/30 and 10/30 with tools always on. Forced commit is weakest exactly
   where the right answer is "not enough information".
8. **`keep-refusal` would have changed 0 answers** on the ladder arms:
   every escalation found new sessions or the model answered inside the loop.
9. **Context:** the median phase-1 prompt is 20,078 chars against a median
   490,360-char haystack (−95.9%). No phase-1 prompt reached the 24,000-char
   cap.

**Deviations from the official judge.** `max_tokens` 16 instead of 10 (then
256, then 1024, only when the reply comes back empty — glm-5.4 returned empty
content with `finish_reason=length` eight times in a row at 64 tokens);
verdict = first yes/no token instead of the substring `yes` (a reply starting
`No… yes` exists); reasoning explicitly disabled.

**Not shown here.** One run per arm. One dataset, one language, two models.
30 unanswerable questions are too few for a rate. Phase 2 fired on 16–19
questions per ladder arm: its net effect (±1) is a count, not an estimate.

**Cross-judge.** The judge model is one of the two models being compared.
All four arms were therefore re-judged with glm-5.3-flash from the saved
answers, without re-running the agent and with 0 failed calls
(`scripts/rejudge.py` for the always arms; the same procedure, before it
moved into the repository, for the ladder arms — `rejudge.<arm>.log` is that
console). `rejudged.<arm>.jsonl` holds both verdicts per question:

| Arm | Judge glm-5.4 | Judge glm-5.3-flash | Agreement | Cohen's kappa | Both yes / only glm-5.4 / only glm-5.3-flash / both no |
|---|---|---|---|---|---|
| glm-5.3-flash, ladder | 392 = 78.4% | 393 = 78.6% | 98.2% | 0.947 | 388 / 4 / 5 / 103 |
| glm-5.4, ladder | 400 = 80% | 394 = 78.8% | 98.4% | 0.951 | 393 / 7 / 1 / 99 |
| glm-5.3-flash, always | 401 = 80.2% | 401 = 80.2% | 97.2% | 0.912 | 394 / 7 / 7 / 92 |
| glm-5.4, always | 402 = 80.4% | 400 = 80% | 98% | 0.937 | 396 / 6 / 4 / 94 |

The same pairs, on the verdicts of glm-5.3-flash:

| Pair | Correct | Only A / only B | Difference (B − A) | 95% CI | p |
|---|---|---|---|---|---|
| ladder: glm-5.3-flash (A) vs glm-5.4 (B) | 393 / 394 | 24 / 25 | +0.2 pp | −2.5 to +2.9 | 1.000 |
| always: glm-5.3-flash (A) vs glm-5.4 (B) | 401 / 400 | 34 / 33 | −0.2 pp | −3.4 to +3.0 | 1.000 |
| glm-5.3-flash: ladder (A) vs always (B) | 393 / 401 | 41 / 49 | +1.6 pp | −2.1 to +5.3 | 0.461 |
| glm-5.4: ladder (A) vs always (B) | 394 / 400 | 40 / 46 | +1.2 pp | −2.4 to +4.8 | 0.590 |

Under the flash judge the ladder gap between the models is +1 answer (394 vs
393; only-flash 24, only-glm-5.4 25; p = 1.00) instead of +8 (p = 0.30), and
the always-on gap is −1 (400 vs 401) instead of +1. Each arm's absolute
score moves by at most 6 answers (1.2 pp). No pair is significant under
either judge, and tools on every question still do not pay: +1.6 pp
(p = 0.46) for glm-5.3-flash and +1.2 pp (p = 0.59) for glm-5.4.

**The re-judge does not repeat to the verdict.** `scripts/rejudge.py` was
then run a second time over the same 500 saved answers of the first row,
with the same judge model: 394 correct instead of 393, **7 verdicts
different** (3 lost, 4 gained, two of them `_abs`;
`rejudged.flash_ladder.pass2.jsonl`; kappa 0.958 between the two passes).
Temperature 0 does not make the judge deterministic. One re-judge moves
7 of 500 verdicts (1.4 pp) on its own — more than the one answer that
separates the two models under it, and about a quarter of what the
answerer itself moves between two runs (27–29 of 500, finding 3).

**Files** in `results/2026-11-26/` (19 files, 4.8 MB). Per arm:
`summary.<arm>.json` (counts, per-type accuracy, cost, configuration with the
code digest); `per_question.<arm>.csv`, one row per question with
`qid, qtype, phase, rounds, escalated, new_sessions, correct,
phase1_correct, prompt_tokens, completion_tokens, calls, latency_s`;
`rows.<arm>.jsonl`, the complete row the runner wrote for every question:
those fields plus the model's answers (phase 1 and final), its search
queries, the ids of the sessions it retrieved, whether it answered inside the
loop and the size of each prompt. No conversation text is in them: the
answers are a model's replies to a public benchmark. Also
`rejudged.<arm>.jsonl` for the four arms, `rejudge.<arm>.log` for the two
ladder arms, and `rejudged.flash_ladder.pass2.jsonl`. **Every table above is
the output of** `python scripts/report_results.py results/2026-11-26
--questions data/questions.jsonl` over those files, and a test rebuilds them
from the repository alone and fails if `RESULTS.md` carries a table line the
script does not produce.

## 2. 2026-11-22 — the three original arms (210 questions)

Re-counted on 2026-11-26 against that day's raw JSONL: the counts hold, the
framing did not.

| Arm | What it actually was | Accuracy |
|---|---|---|
| A | The **same 5 sessions as B**, cut to 28,000 **characters** (median 28,071; 193/210 at the cap; each question's haystack has ~48 sessions), plus a second search turn that fired on 83/210 and produced 6 of its 11 correct answers | 11/210 = 5.2% |
| B | Forced commit + action loop (median 1 round; rounds 1→108, 2→73, 3→15, 4→8, 5→5) | 104/210 = 49.5% |
| C | B + tool scaffold (semantic / lexical / full-session) | 118/210 = 56.2% |

- Paired B vs C: 29 rescues, 15 regressions, both correct 89, neither 77;
  McNemar exact p = 0.0488.
- Per type (C vs B): temporal-reasoning 32/58 = 55.2% vs 56%;
  multi-session 56.6% vs 45.8%; single-session-assistant 9/10 vs 5/10;
  knowledge-update 43.2% vs 43.2%.
- One error row in B and one in C (HTTP 400); both count as incorrect.
- **Population: these 210 questions are exactly the incorrect set of a
  single-shot run (`w5`, 290/500 = 58.0%).** That was never stated. So A's
  5.2% is a *conditional* accuracy and the "+44 pts" is measured on a hard
  subset, with a retrieval that was never published.
- A → B changes four things at once (prompt, removal of the `INSUFFICIENT`
  escape, context format and size, the loop). "Commitment, not retrieval" is
  a plausible reading, not an isolation. Related datum: of the 11 questions
  whose ground truth is "not enough information", A gets 6 and B/C get 1 —
  the forced commit costs about 10 questions there.
- Judge: the repo's generic entailment prompt, cross-checked by hand on 42
  answers (28/30 judged-correct confirmed beyond doubt, 0 clear false
  positives; 0 clear false negatives among 12 judged-incorrect). Against the
  official LongMemEval judge on 80 real B answers: 91.2% agreement,
  sensitivity 100%, but it accepts 17.5% of what the official judge rejects.
- Model: GLM-5.3-flash via API, reasoning on. Harness: the private runner of
  that date, not this repository.

## 3. The ladder was not measured on 2026-11-22

The code comment "ladder ≈ 56.2% … at ~60% of the tool-loop cost" described a
run that never happened. Simulated over the B/C outputs (phase 1 := B's
answer; escalate if it matches the refusal regex; phase 2 := C's answer):
**106/210 = 50.5%**, not 56.2%. The trigger matched 17/210 of B's answers —
P(signature | incorrect) = 14.2% (15/106) — and rescued 2 of the 29 possible.
"Regression-proof by construction" holds only if signature ≡ failure, which
is not the case. The ladder was measured for real on 2026-11-26 (section 1).

## 4. GLM-5.4 on 2026-11-25 (separate harness, not this repo)

An external run over all 500 questions with its own retrieval (98.6%
recall@5), reasoning off, and the repo's generic judge cross-checked between
models:

| | GLM-5.4 | GLM-5.3-flash | Paired difference |
|---|---|---|---|
| Rerun (499 judged) | 81.46% | 80.16% | +1.30 pp, McNemar 30/21, p = 0.2624 |
| Run 1 | 81.46% | 79.56% | — |

Context reduction 93.76% in both models; cross-judge kappa 0.94 / 0.92. An
independent recount reproduces these figures to four decimals. Under the
strict definition (correct = both judges agree) the rerun gives 25/20,
p = 0.55, and run 1 gives 31/14, p = 0.016: the rerun's conclusion does not
change, run 1's does depend on that choice.

What it supports: *GLM-5.4 is not inferior to GLM-5.3-flash on this protocol,
with the same context reduction.* "Nearly identical" is literal — 1.3 pp, not
significant. It is not a reproduction of section 2.

## 5. Reproduce

```bash
python -m bench.prepare_longmemeval longmemeval_s data/
python -m bench.build_haystack data/sessions.jsonl haystack.db
mkdir -p runs/flash_ladder
python -m bench.run_bench haystack.db data/questions.jsonl runs/flash_ladder/results.jsonl \
    --tools ladder --judge official --workers 4 \
    --summary runs/flash_ladder/summary.json \
    --per-question runs/flash_ladder/per_question.csv
# publish: refuses another code's run, error rows, files that disagree, secrets,
# and a file already published under the same arm name (needs --overwrite)
python scripts/publish_run.py runs/flash_ladder --arm flash_ladder --dest results/<date>
# cross-judge the saved answers, then publish that too
python scripts/rejudge.py runs/flash_ladder/results.jsonl data/questions.jsonl \
    --judge-model glm-5.3-flash
python scripts/publish_run.py runs/flash_ladder --arm flash_ladder \
    --dest results/<date> --rejudge
# rebuild every table of section 1 from the published files
python scripts/report_results.py results/<date> --questions data/questions.jsonl
```

`summary.json` records the full configuration fingerprint, including a digest
of the protocol and bench sources, so a result file states which code
produced it. `scripts/publish_run.py` compares that digest with the checkout
it is run from. The scripts live outside `protocol/` and `bench/`, so adding
one does not change the digest of the measured code.
