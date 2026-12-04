# X7: answers to the npj review questions, part 2 (R2 exploratory job 7)

Label: EXPLORATORY (dagger): added after the forecasts were scored; R2 job 7 (X7, npj review); no refit of the twin, no SBC; the GQ executable of record on stored draws; aggregates only.

Job id: none. Status: FAIL: Gate 0; no X7 number computed. Seconds: 9.5. Mock: True.
Script rescore7.py sha256 `3f8030b5cd8b446ef2f9015147ea777dbb6621f426ea6636b261ee82c1129f4f`. Specification and addendum sha256: `QUESTIONS_X7_npj_review_2026-12-03.md` a3720d8b1775, `ADDENDUM_X7_2026-12-03.md` 00dc19f0b267. Python 3.13.18, numpy 2.4.6, pandas 3.0.5.
Code commit: none; the pipeline of record is the cluster working copy (HEAD and status printed above this report) plus the scripts hashed here (addendum G-a).

Q1, Q5 and Q10 were answered from the records before this job: `X7_ANSWERS_PART1_Q1_Q5_Q10.md`.

## Gate 0

| | check | value of record | reproduced |
|---|---|---|---|
| PASS | job 1 gate: pooled twin c95, c50, CRPS and counts vs pooled_scores.json | 18 values and 6 counts | max abs diff 0.0 |
| PASS | job 2 checks: plain LMM by the general EM; LMM draws regenerated | < 1e-6 and < 1e-9 | {"lmm_reproduction_max_abs": 1.71e-13, "lmm_draws_regenerated_crps_max_abs": 0.0} |
| PASS | fair-CRPS recorder: every recorded plain CRPS equals the stored per-target column | max abs diff 0, no unassigned call | {"fold_1": {"unassigned_calls": 0, "max_abs_diff": 3.02e-14}, "fold_3": {"unassigned_calls": 0, "max_abs_diff": 2.4e-14}, "fold_4": {"unassigned_calls": 0, "max_abs_diff": 3.38e-14}} |
| PASS | G0.1 twin c95 MDS-UPDRS-III PD, all horizons (400 draws) | [0.9814, 0.9593, 1.0]; targets 161; participants 48 | [0.9814, 0.9593, 1.0]; targets 161; participants 48 |
| PASS | G0.1 twin c95 MDS-UPDRS-III Prodromal, all horizons (400 draws) | [0.9664, 0.9262, 1.0]; targets 149; participants 46 | [0.9664, 0.9262, 1.0]; targets 149; participants 46 |
| PASS | G0.1 twin c95 MoCA PD, all horizons (400 draws) | [0.9701, 0.9427, 0.9935]; targets 167; participants 48 | [0.9701, 0.9427, 0.9935]; targets 167; participants 48 |
| PASS | G0.1 twin c95 MoCA Prodromal, all horizons (400 draws) | [0.9679, 0.9416, 0.9928]; targets 156; participants 47 | [0.9679, 0.9416, 0.9928]; targets 156; participants 47 |
| PASS | G0.1 twin c95 SCOPA-AUT PD, all horizons (400 draws) | [0.8931, 0.8387, 0.9463]; targets 159; participants 48 | [0.8931, 0.8387, 0.9463]; targets 159; participants 48 |
| PASS | G0.1 twin c95 SCOPA-AUT Prodromal, all horizons (400 draws) | [0.9367, 0.8919, 0.9787]; targets 158; participants 47 | [0.9367, 0.8919, 0.9787]; targets 158; participants 47 |
| PASS | G0.2 Supplementary Table 33: rescore2_out.json C4_release.pooled, every cell | 84 cells | 84 cells; 420 numbers compared; max abs diff 0.0; 0 mismatches; keys equal True |
| PASS | G0.4 Table 3 twin minus LOCF CRPS MDS-UPDRS-III, all horizons, comparison set (plain estimator) | [-5.3437, -6.6621, -4.227]; targets 310 | [-5.3437, -6.6621, -4.227]; targets 310; fair estimator gives [-5.2523, -6.5693, -4.1388] |
| PASS | G0.4 Table 3 twin minus LOCF CRPS MoCA, all horizons, comparison set (plain estimator) | [-0.3555, -0.4916, -0.2357]; targets 323 | [-0.3555, -0.4916, -0.2357]; targets 323; fair estimator gives [-0.3422, -0.4786, -0.2223] |
| PASS | G0.4 Table 3 twin minus LOCF CRPS SCOPA-AUT, all horizons, comparison set (plain estimator) | [-0.9119, -1.2403, -0.6157]; targets 317 | [-0.9119, -1.2403, -0.6157]; targets 317; fair estimator gives [-0.8767, -1.2052, -0.5797] |

twin 95% coverage and fair-CRPS difference from LOCF, 12 cells, against job 197802 (rescore4_out.json); tolerance 0.0001: 72 numbers, largest absolute difference 0.0009999999999998899: **FAIL**.

Five-fold pool against job 2 (C4_release, every cell): {"max_abs_diff": 0.0, "mismatches": 0, "numbers_compared": 420, "pass": true}.

## Q2. Each target on its own grid

(not computed)

## Q3. Coverage by steps between origin and target

## Q4. Divergent transitions among the draws of record

## Q6. Test participants with and without a target after the origin

## Q7. Joint rule over the five-fold pool

## Q8. Twin against the LMM with covariates by history before the origin

## Q9. Multivariate mixed model

