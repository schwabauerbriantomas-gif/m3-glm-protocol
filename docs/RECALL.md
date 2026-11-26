# Recall methodology — how memory is SELECTED

The protocol side (`../protocol/`) is how the model *consumes* memory. This
doc is the retrieval half: how the right memory is found and injected.

`recall/recall.py` is a reference implementation of that half. It is NOT what
the benchmark uses — `bench/` retrieves through `protocol/tools.py` (top-k
semantic search over the question's own sessions, plus FTS5) so that retrieval
is the same for every arm. `recall/` is the pure, dependency-free port of the
gate + ladder used by a production memory hook, kept here because the protocol
was designed against it.

## What is verified here, and what is not

* **Reproducible from this repo** (unit tests, offline): the gate's semantics
  (bucket-best over the union of semantic + lexical hits), the pre-gate
  anti-JSON filter, the deterministic query expansion, the window of 5 and the
  2400-char budget with its 200-char per-item cut, and the ladder firing only
  on a total miss. On 2026-11-26 the constants were checked against the
  production hook: window 5, 200-char cuts, budget 2400 — identical.
* **Not reproducible from this repo**: the numbers in the evidence column
  below. They are the hook author's measurements on production traffic; the
  data is not published. They are reported as recorded, not re-measured.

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

## Recorded decisions

| Decision | Evidence as recorded (production traffic) | Outcome |
|---|---|---|
| Window 3 -> 5 sessions | GT answer_session_ids: recall@contexto 53.2 -> 63.1% | KEEP |
| Injection budget 1300 -> 2400 chars | hits 4-5 died at the budget cut after the window change | KEEP |
| Medium band 0.55-0.62 (inject 1) | replay 101 injections: 4% usage there vs 19% in strong band (Fisher p=0.029) | REMOVE |
| Recency-weighting dist*(1-w*strength) | sweep: 63.1 vs 62.8 — no effect | DISCARD |
| Anti-JSON filter PRE-gate | 13.8% of a code corpus is JSON-leading; post-gate a JSON top-hit consumed the only code slot | KEEP |
| Fast-accept dist<=0.25 | ~14 ms saved (invisible), changed output | REVERT |
| Gate on ranks 2..n (per-hit) | A/B: strictly fewer injections, 4/78 queries diverged | REVERT (bucket-best kept) |

## The gate: bucket-best over the union

Lexical hits (FTS5, pseudo-distance 0.40 for exact matches) are merged into
the semantic candidate list BEFORE any threshold. One gate implementation
then applies per bucket (sessions / code): the band applies to the best hit;
the rest of the window rides on the ranking. Splitting the gate per hit
yields strictly fewer injections for no recorded benefit.

## The ladder: escalate only on total miss

- Phase 1: search + gate + inject (1 embed + 1 search per hub).
- Phase 2 (only if phase 1 injected NOTHING): deterministic keyword
  expansion (longest salient terms, stable order) -> re-query -> re-gate.
- Each fire logs `arm`: 0 = injected, 2 = rescued by the ladder, -1 = cut
  (with the cut distance, so the decision stays falsifiable).
- How often phase 2 fires in production: in the telemetry available on
  2026-11-26 (184 fires, 172 after de-duplication) **`arm=2` occurred in
  0**. An earlier version of this doc said "~5% of real traffic"; that figure
  had no source behind it and is withdrawn.

Why trigger-on-zero: escalating can only fill a zero, so phase 2 can never
displace a working injection. The same argument does NOT carry over to the
protocol's ladder (`protocol/agent.py`): there, phase 2 fires on a *refusal
signature* in the phase-1 answer, which is a fallible guess — see
`../results/RESULTS.md` for how often that guess is right.

## Calibration bands (squared-L2 distance, GPU backend required)

- sessions: literal ~0.42-0.51, paraphrase ~0.53-0.60, junk ~0.60-0.81
- code: on-corpus ~0.67-0.70, alien ~0.70-0.76
- Scores are only comparable across queries when the request carries the
  embedding and the backend is GPU; a CPU fallback emits a different scale —
  the reference implementation fails closed on non-GPU backends for the
  semantic path.
