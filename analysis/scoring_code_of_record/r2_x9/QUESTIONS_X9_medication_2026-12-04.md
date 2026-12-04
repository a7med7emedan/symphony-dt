# Questions for the seventh rescoring job (X9): motor forecasts on medication

Answer each question from the stored fold posteriors and forecast draws of record. Refit nothing. Keep the 400 thinned draws per fold, the primary pool (folds 1, 3 and 4), the participant cluster bootstrap (1,000 resamples, seed 20261021), coverage read from the continuous draws, and the examination-state strata of Supplementary Table 37 exactly as in the paper.

**Rules fixed before computation.** The rules below are written here, before any number is computed, and must not change after a result is seen. Report every number to four decimals, with its 95% interval where one is asked for. Suppress any cell with fewer than 10 participants and merge it with its neighbour, saying which.

**Gate 0.** Before answering, reproduce the stored twin, LMM and LMM with covariates 95% coverage of the Parkinson's disease motor targets in each examination-state stratum of Supplementary Table 37 (off, on, treated with state unrecorded, untreated) and report the largest absolute difference. If it is above 0.0001, stop and report.

## The question

The twin's motor coverage in Parkinson's disease fell to 0.854 on targets rated on medication, while both separate mixed models held between 0.897 and 0.904. The mixed models also have no medication-state term, so the cause must lie in a part only the twin has. Three candidates are tested below. Each has its rule.

**Q1. Switch of examination state.** Split the Parkinson's disease motor targets rated on medication, and separately those rated off medication, by the examination state of the last motor score in the fit (off, on, unrecorded, untreated). For each group give the number of targets and participants, and the 95% and 50% coverage, mean 95% width, mean signed error (observed minus forecast median) and the shares of misses below and above the 95% interval, for the twin, the LMM and the LMM with covariates.
*Rule.* The paper may say that a switch of examination state explains the twin's on-medication shortfall only if twin 95% coverage on targets rated on medication whose last fitted score was also on medication has a lower bound at or above 0.90, and coverage on those whose last fitted score was off medication has an upper bound below 0.90. Otherwise the paper says that state switches do not explain it.

**Q2. Dose carried forward.** For the same on-medication targets, split by the change in levodopa equivalent daily dose between the last fitted visit and the target visit: within 10% of the carried dose, increased by more than 10%, decreased by more than 10%, and dose unrecorded at the target. Give the same measures as Q1 for the three forecasters.
*Rule.* The paper may say that carrying the last dose forward explains the shortfall only if twin 95% coverage in the unchanged-dose group has a lower bound at or above 0.90 and coverage in at least one changed-dose group has an upper bound below 0.90. Otherwise the paper says that the carried dose does not explain it.

**Q3. Direction of the misses.** For all Parkinson's disease motor targets rated on medication, give the twin's held out PIT histogram in ten equal bins with counts, and the same for the LMM with covariates. State the share of twin misses below the 95% interval and above it, with 95% intervals.
*Rule.* Report only. If more than two thirds of twin misses fall on one side, the paper says the on-medication forecasts are shifted in that direction. Otherwise it says they are too narrow on both sides.

## What to return

One table per question, the code commit used, the hash of this specification file, and the gate 0 difference. Do not interpret the results.
