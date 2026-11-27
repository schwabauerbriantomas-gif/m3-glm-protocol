# SIM seed — root causes of the published run (2026-11-26)

Produced by `python -m sim.aggregate_sim` from the committed labels; no number here is typed by hand. Scale: one failed question = 0.2 points of the 500.

## 1. Labeler agreement with itself (15 % labelled twice, glm-5.4)

- cause: 51/56 identical = 91.1 %, Cohen's kappa 0.88
- answer_equivalent: 56/56 identical

## 2. Where the failures sit

| Arm | Split | Errors | ABSTAIN_MISSING | EVIDENCE_NOT_RETRIEVED | EVIDENCE_TRUNCATED | WRONG_COMMITMENT | NEVER_ESCALATED | ESCALATION_REGRESSION | ESCALATION_FAILED | JUDGE_FALSE_NEGATIVE | OTHER |
|---|---|---|---|---|---|---|---|---|---|---|---|
| flash_always | evolve | 50 | 14 | 3 | 5 | 15 | 0 | 12 | 1 | 0 | 0 |
| flash_always | heldout | 49 | 10 | 4 | 11 | 4 | 0 | 18 | 1 | 1 | 0 |
| flash_always | all | 99 | 24 | 7 | 16 | 19 | 0 | 30 | 2 | 1 | 0 |
| flash_ladder | evolve | 53 | 15 | 4 | 18 | 16 | 0 | 0 | 0 | 0 | 0 |
| flash_ladder | heldout | 55 | 11 | 7 | 18 | 18 | 0 | 0 | 0 | 1 | 0 |
| flash_ladder | all | 108 | 26 | 11 | 36 | 34 | 0 | 0 | 0 | 1 | 0 |
| g54_always | evolve | 49 | 10 | 2 | 6 | 9 | 0 | 20 | 2 | 0 | 0 |
| g54_always | heldout | 49 | 8 | 5 | 9 | 9 | 0 | 18 | 0 | 0 | 0 |
| g54_always | all | 98 | 18 | 7 | 15 | 18 | 0 | 38 | 2 | 0 | 0 |
| g54_ladder | evolve | 49 | 9 | 4 | 19 | 15 | 0 | 2 | 0 | 0 | 0 |
| g54_ladder | heldout | 51 | 12 | 7 | 21 | 10 | 0 | 1 | 0 | 0 | 0 |
| g54_ladder | all | 100 | 21 | 11 | 40 | 25 | 0 | 3 | 0 | 0 | 0 |

## 3. Concentration (are the causes few?)

| Arm | Errors | Top-1 cause | Share | Top-3 share | Causes for >= 80 % |
|---|---|---|---|---|---|
| flash_always | 99 | ESCALATION_REGRESSION (30) | 30.3 % | 73.7 % | 4 |
| flash_ladder | 108 | EVIDENCE_TRUNCATED (36) | 33.3 % | 88.9 % | 3 |
| g54_always | 98 | ESCALATION_REGRESSION (38) | 38.8 % | 75.5 % | 4 |
| g54_ladder | 100 | EVIDENCE_TRUNCATED (40) | 40.0 % | 86.0 % | 3 |

## 4. Recurrence across arms (models and tool modes)

| Cause | flash_always | flash_ladder | g54_always | g54_ladder |
|---|---|---|---|---|
| ABSTAIN_MISSING | 24 | 26 | 18 | 21 |
| EVIDENCE_NOT_RETRIEVED | 7 | 11 | 7 | 11 |
| EVIDENCE_TRUNCATED | 16 | 36 | 15 | 40 |
| WRONG_COMMITMENT | 19 | 34 | 18 | 25 |
| NEVER_ESCALATED | 0 | 0 | 0 | 0 |
| ESCALATION_REGRESSION | 30 | 0 | 38 | 3 |
| ESCALATION_FAILED | 2 | 0 | 2 | 0 |
| JUDGE_FALSE_NEGATIVE | 1 | 1 | 0 | 0 |
| OTHER | 0 | 0 | 0 | 0 |

- Spearman rank correlation between arms over the 9 causes: median 0.73 (min 0.43, max 0.98)
- Questions wrong in >= 2 arms: 120; share of them whose most frequent cause covers all their labels: 74.2 % (mean coverage 0.90)
- Harness causes present in every arm (>= 3 errors each): ABSTAIN_MISSING, EVIDENCE_NOT_RETRIEVED, EVIDENCE_TRUNCATED, WRONG_COMMITMENT

## 5. Does the evolve set predict the held-out set?

| Arm | Held-out errors | Covered by a cause with >= 3 evolve errors | Uncovered (new cause) |
|---|---|---|---|
| flash_always | 49 | 47 (95.9 %) | 2 |
| flash_ladder | 55 | 54 (98.2 %) | 1 |
| g54_always | 49 | 44 (89.8 %) | 5 |
| g54_ladder | 51 | 50 (98.0 %) | 1 |

- Pooled over arms: 195/204 held-out errors = 95.6 % carry a cause that already has >= 3 evolve errors; Spearman evolve vs held-out over the 9 causes: 0.91

## 6. Headroom on the held-out set (harness causes only, points on the 500 scale)

| Cause | flash_always | flash_ladder | g54_always | g54_ladder |
|---|---|---|---|---|
| ABSTAIN_MISSING | 10 (+2.0) | 11 (+2.2) | 8 (+1.6) | 12 (+2.4) |
| EVIDENCE_NOT_RETRIEVED | 4 (+0.8) | 7 (+1.4) | 5 (+1.0) | 7 (+1.4) |
| EVIDENCE_TRUNCATED | 11 (+2.2) | 18 (+3.6) | 9 (+1.8) | 21 (+4.2) |
| WRONG_COMMITMENT | 4 (+0.8) | 18 (+3.6) | 9 (+1.8) | 10 (+2.0) |
| NEVER_ESCALATED | 0 (+0.0) | 0 (+0.0) | 0 (+0.0) | 0 (+0.0) |
| ESCALATION_REGRESSION | 18 (+3.6) | 0 (+0.0) | 18 (+3.6) | 1 (+0.2) |
| ESCALATION_FAILED | 1 (+0.2) | 0 (+0.0) | 0 (+0.0) | 0 (+0.0) |

## 7. The seed

`sim_seed_v1.json`: 6 entries keyed by root cause, evolve-set evidence only (201 question-arm labels), `attempts` empty — the first optimizer round fills them. 0 labeler errors were dropped; 405 labels kept over 4 arms.
