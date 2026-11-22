# Results — GLM prompted, LongMemEval-S-derived haystack (measured 2026-11-22)

Same 210 questions, same retrieval backend, same entailment judge. The model
is GLM-4.6-class via API — no RL, no fine-tuning, no 32B model.

| Run | Protocol | Accuracy | Notes |
|---|---|---|---|
| A | Full-context dump (all sessions in prompt) | 5.3% (11/209) | ~28K tokens/question; model quotes the right session and still refuses to commit |
| B | Paper protocol: forced-commit + action loop | 49.5% (104/210) | +44 pts over A; median 1 round — mostly just commits |
| C | B + tool scaffold (semantic/lexical/full-session, reason-then-act) | 56.2% (118/210) | rescues 29 of B's failures; costs 15 regressions if always-on — use the two-phase ladder |

## Key findings

1. **The paper's diagnosis replicates**: prompted models drown in raw context
   (5.3%) — the failure is *commitment*, not retrieval.
2. **The cure is mostly the protocol, not RL**: forced-commit + binary actions
   capture a 9.4x improvement for free. The paper's RL (Qwen3-32B + GRPO,
   5-turn rollouts) plausibly adds the remaining margin, but we could not
   verify that locally (65.5 GB model vs consumer GPU).
3. **Median rounds = 1** in run B: the model rarely needs to search — it needs
   *permission to commit*.
4. **Tools rescue the tail**: run C solves 29 questions run B cannot, all with
   heavy tool use (median 4 rounds). Always-on tools also break 15 questions
   run B solved — hence the ladder: escalate only on refusal signature.
5. Per-type accuracy (C vs B): temporal 56% = 56%, multi-session 57% vs 46%,
   single-session-assistant 90% vs 50%, knowledge-update 43% = 43%.

## Reproduce

See README Quick start. Judge is an LLM entailment check — treat ±3 pp as
noise at n=210; paired McNemar on B-vs-C discordant pairs gives p≈0.05.
