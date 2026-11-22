# Recall methodology — how memory is SELECTED (measured, not guessed)

The protocol side (`../protocol/`) is how the model *consumes* memory. This
doc is the retrieval half: how the right memory is found and injected. Every
decision below was measured on production traffic with ground truth — the
ones that failed measurement were reverted, and are listed as such.

## Pipeline

```
message ──┬─> embeddings (768d, asymmetric query prompt) ──┐
          └─> FTS5 lexical (phrase-AND, OR fallback >=2 terms) ──┤
                                                                 v
                                       single gate over the UNION (bucket-best)
                                                                 v
                                    window 5 sessions + budget 2400 chars
                                                                 v
                            injected with numbered blocks + citation rule
```

## Measured decisions

| Decision | Evidence | Outcome |
|---|---|---|
| Window 3 -> 5 sessions | GT answer_session_ids: recall@contexto 53.2 -> 63.1% | KEEP |
| Injection budget 1300 -> 2400 chars | hits 4-5 died at the budget cut after the window change | KEEP |
| Medium band 0.55-0.62 (inject 1) | replay 101 injections: 4% usage there vs 19% in strong band (Fisher p=0.029) | REMOVE |
| Recency-weighting dist*(1-w*strength) | sweep: 63.1 vs 62.8 — no effect | DISCARD |
| Anti-JSON filter PRE-gate | 13.8% of a code corpus is JSON-leading; post-gate a JSON top-hit consumed the only code slot | KEEP |
| Fast-accept dist<=0.25 | ~14 ms saved (invisible), changed output | REVERT |
| Gate on ranks 2..n (per-hit) | A/B: strictly fewer injections, 4/78 queries diverged | REVERT (bucket-best kept) |
| Two-phase ladder (escalate on zero) | offline: 3/5 historical zero-fires rescued; the 2 non-rescues stayed honestly above threshold | DEPLOYED |

## The gate: bucket-best over the union

Lexical hits (FTS5, pseudo-distance 0.40 for exact matches) are merged into
the semantic candidate list BEFORE any threshold. One gate implementation
then applies per bucket (sessions / code): the band applies to the best hit;
the rest of the window rides on the ranking. Splitting the gate per hit
yields strictly fewer injections for no measured benefit.

## The ladder: escalate only on total miss

- Phase 1: search + gate + inject (1 embed + 1 search per hub, ~15 ms).
- Phase 2 (only if phase 1 injected NOTHING): deterministic keyword
  expansion (longest salient terms, stable order) -> re-query -> re-gate.
- In production telemetry each fire logs `arm`: 0 = injected, 2 = rescued by
  the ladder, -1 = cut (with the cut distance, keeping the decision
  falsifiable). ~5% of real traffic hits phase 2.

Why trigger-on-zero: in an A/B where tools were always on, the loop rescued
29 previously-failing questions but broke 15 it used to solve (over-search
distracts). Gating escalation on a total miss removes the regression class
entirely — phase 2 can only fill a zero.

## Calibration bands (squared-L2 distance, GPU backend required)

- sessions: literal ~0.42-0.51, paraphrase ~0.53-0.60, junk ~0.60-0.81
- code: on-corpus ~0.67-0.70, alien ~0.70-0.76
- Scores are only comparable across queries when the request carries the
  embedding and the backend is GPU; a CPU fallback emits a different scale —
  the reference implementation fails closed on non-GPU backends for the
  semantic path.

## End-to-end effect

Recall feeds the protocol: 5.3% (full-context) -> 49.5% (protocol, cheap
retrieval) -> 56.2% (protocol + tool scaffold). See ../results/RESULTS.md.
