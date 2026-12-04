# X8: reliability against resolution (R2 exploratory job 8)

Label: EXPLORATORY (dagger): added after the forecasts were scored; R2 job 8 (X8); reliability against resolution; stored forecasts of record; aggregates only.

Job id: none. Status: COMPLETE. Seconds: 40.1. Mock: True. Bootstrap resamples: 10.
Script rescore8.py sha256 `94bd94a622f470498881c08bdd46651aef8a942d0ccde28093e7b52ab3c88b10`; rules `ADDENDUM_X8_2026-12-04.md` `c98523c73070`. Python 3.13.18, numpy 2.4.6, pandas 3.0.5.

## Gate 0

```
{
 "C4_release_pooled": {
  "numbers_compared": 420,
  "max_abs_diff": 0.0,
  "mismatches": 0,
  "pass": true
 },
 "mv_start_checks": {
  "fold_1": {
   "pass": true,
   "start_loglik_minus_sum_of_univariate": 9.09e-13,
   "start_predictor_vs_lmm_cov_mean_max_abs": 1.42e-14,
   "start_predictor_vs_lmm_cov_sd_max_abs": 8.88e-16
  },
  "fold_3": {
   "pass": true,
   "start_loglik_minus_sum_of_univariate": 0.0,
   "start_predictor_vs_lmm_cov_mean_max_abs": 2.13e-14,
   "start_predictor_vs_lmm_cov_sd_max_abs": 1.78e-15
  },
  "fold_4": {
   "pass": true,
   "start_loglik_minus_sum_of_univariate": 0.0,
   "start_predictor_vs_lmm_cov_mean_max_abs": 2.84e-14,
   "start_predictor_vs_lmm_cov_sd_max_abs": 3.55e-15
  }
 },
 "twin_c95_from_quantiles_equals_stored": {
  "max_abs_diff": 0.0,
  "pass": true
 },
 "pass": true
}
```

## T1. CORP decomposition (score = MCB − DSC + UNC; lower MCB = better calibrated; higher DSC = more resolution). Estimates; the recalibration is fitted in sample, so intervals are given only for the paired differences below, where that fitting affects both forecasters alike.

| cell | forecaster | score S | MCB | DSC | UNC |
|---|---|---|---|---|---|
| UPDRS-III|PD|all | twin | 3.0757 | 0.9334 | 10.4935 | 12.6358 |
| UPDRS-III|PD|all | LMM with covariates | 7.4095 | 1.3798 | 6.606 | 12.6358 |
| UPDRS-III|PD|all | multivariate | 7.2839 | 1.3208 | 6.6727 | 12.6358 |
| UPDRS-III|Prodromal|all | twin | 3.2368 | 1.0798 | 17.4898 | 19.6468 |
| UPDRS-III|Prodromal|all | LMM with covariates | 7.2011 | 1.7194 | 14.1651 | 19.6468 |
| UPDRS-III|Prodromal|all | multivariate | 7.0397 | 1.8575 | 14.4646 | 19.6468 |
| MoCA|PD|all | twin | 0.9219 | 0.1769 | 0.8413 | 1.5863 |
| MoCA|PD|all | LMM with covariates | 1.2177 | 0.1632 | 0.5318 | 1.5863 |
| MoCA|PD|all | multivariate | 1.222 | 0.1544 | 0.5188 | 1.5863 |
| MoCA|Prodromal|all | twin | 0.8941 | 0.1898 | 0.7673 | 1.4717 |
| MoCA|Prodromal|all | LMM with covariates | 0.9751 | 0.1748 | 0.6715 | 1.4717 |
| MoCA|Prodromal|all | multivariate | 0.9903 | 0.1768 | 0.6582 | 1.4717 |
| SCOPA-AUT|PD|all | twin | 2.1338 | 0.4691 | 3.7698 | 5.4345 |
| SCOPA-AUT|PD|all | LMM with covariates | 2.7806 | 0.4829 | 3.1368 | 5.4345 |
| SCOPA-AUT|PD|all | multivariate | 2.7486 | 0.4592 | 3.1452 | 5.4345 |
| SCOPA-AUT|Prodromal|all | twin | 2.0401 | 0.4244 | 3.4808 | 5.0965 |
| SCOPA-AUT|Prodromal|all | LMM with covariates | 2.8048 | 0.4779 | 2.7697 | 5.0965 |
| SCOPA-AUT|Prodromal|all | multivariate | 2.8259 | 0.4371 | 2.7077 | 5.0965 |

## T2 and T3. Spread and skill; coverage by tertile

| cell | forecaster | Spearman(width, abs error) | coverage by width tertile (narrow, mid, wide) | range | coverage by last-value tertile (low, mid, high) | range |
|---|---|---|---|---|---|---|
| UPDRS-III|PD|all | twin | 0.0839 [-0.0098, 0.2409] | [0.9444, 1.0, 1.0] | 0.0556 [0.0197, 0.079] | [0.963, 0.9815, 1.0] | 0.037 [0.0197, 0.0945] |
| UPDRS-III|PD|all | LMM with covariates | 0.1363 [0.0801, 0.2672] | [0.8889, 0.8889, 0.9057] | 0.0168 [0.0188, 0.165] | [0.9815, 0.8519, 0.8491] | 0.1324 [0.1217, 0.3403] |
| UPDRS-III|PD|all | multivariate | 0.1344 [0.0937, 0.2639] | [0.9074, 0.8148, 0.9245] | 0.1097 [0.0369, 0.2255] | [0.9815, 0.8704, 0.7925] | 0.189 [0.1061, 0.3561] |
| UPDRS-III|Prodromal|all | twin | -0.0332 [-0.2032, 0.0595] | [0.9, 1.0, 1.0] | 0.1 [0.01, 0.1749] | [0.9, 1.0, 1.0] | 0.1 [0.01, 0.1312] |
| UPDRS-III|Prodromal|all | LMM with covariates | 0.3637 [0.118, 0.4154] | [0.98, 0.96, 0.8776] | 0.1024 [0.0266, 0.2019] | [0.98, 0.94, 0.898] | 0.082 [0.0455, 0.2449] |
| UPDRS-III|Prodromal|all | multivariate | 0.2977 [0.0538, 0.3502] | [0.98, 0.96, 0.898] | 0.082 [0.0424, 0.2222] | [0.98, 0.96, 0.898] | 0.082 [0.0455, 0.2449] |
| MoCA|PD|all | twin | 0.0548 [-0.0675, 0.1872] | [0.9464, 0.9821, 0.9818] | 0.0357 [0.0182, 0.0749] | [1.0, 0.9821, 0.9273] | 0.0727 [0.0578, 0.1162] |
| MoCA|PD|all | LMM with covariates | 0.1359 [0.0741, 0.2635] | [0.9643, 0.9464, 0.8909] | 0.0734 [0.0393, 0.1817] | [0.8571, 0.9821, 0.9636] | 0.125 [0.052, 0.24] |
| MoCA|PD|all | multivariate | 0.1512 [0.069, 0.2631] | [0.9643, 0.9643, 0.8727] | 0.0916 [0.0379, 0.1881] | [0.8571, 0.9821, 0.9636] | 0.125 [0.052, 0.24] |
| MoCA|Prodromal|all | twin | -0.0664 [-0.1021, 0.079] | [0.9615, 0.9615, 0.9808] | 0.0192 [0.0204, 0.1024] | [0.9808, 0.9423, 0.9808] | 0.0385 [0.0169, 0.102] |
| MoCA|Prodromal|all | LMM with covariates | 0.029 [-0.2004, 0.1502] | [0.9808, 0.9615, 0.9615] | 0.0192 [0.0181, 0.0819] | [0.9808, 0.9423, 0.9808] | 0.0385 [0.021, 0.12] |
| MoCA|Prodromal|all | multivariate | 0.0425 [-0.2115, 0.1391] | [0.9808, 0.9615, 0.9808] | 0.0192 [0.0048, 0.0675] | [0.9808, 0.9808, 0.9615] | 0.0192 [0.0182, 0.0789] |
| SCOPA-AUT|PD|all | twin | -0.1186 [-0.1711, 0.0687] | [0.7925, 0.8868, 1.0] | 0.2075 [0.1534, 0.2675] | [0.7358, 0.9811, 0.9623] | 0.2453 [0.1773, 0.2939] |
| SCOPA-AUT|PD|all | LMM with covariates | 0.062 [-0.0851, 0.1748] | [0.9623, 0.9245, 1.0] | 0.0755 [0.0494, 0.1693] | [0.9811, 0.9811, 0.9245] | 0.0566 [0.0165, 0.1649] |
| SCOPA-AUT|PD|all | multivariate | 0.0569 [-0.0776, 0.1667] | [0.9623, 0.9245, 0.9811] | 0.0566 [0.0459, 0.1555] | [0.9811, 0.9811, 0.9057] | 0.0755 [0.0332, 0.1876] |
| SCOPA-AUT|Prodromal|all | twin | 0.0135 [-0.1127, 0.1522] | [0.9057, 0.9245, 0.9808] | 0.0751 [0.0243, 0.1534] | [0.9434, 0.9057, 0.9615] | 0.0559 [0.0243, 0.1351] |
| SCOPA-AUT|Prodromal|all | LMM with covariates | 0.2347 [0.0792, 0.3587] | [0.9434, 0.9811, 0.9423] | 0.0388 [0.0214, 0.1018] | [0.9434, 0.9811, 0.9423] | 0.0388 [0.0218, 0.0871] |
| SCOPA-AUT|Prodromal|all | multivariate | 0.2043 [0.0178, 0.346] | [0.9245, 0.9811, 0.9615] | 0.0566 [0.0214, 0.0877] | [0.9623, 0.9811, 0.9231] | 0.0581 [0.0061, 0.0976] |

## Differences twin minus comparator: estimate [95%] and the 99.17% interval used by the rules

| cell | comparator | MCB | DSC | score S | Spearman | range by width | range by last value |
|---|---|---|---|---|---|---|---|
| UPDRS-III|PD|all | LMM with covariates | -0.4463 [-1.2568, -0.3279] [-1.3314, -0.3172] | 3.8875 [3.3388, 5.8454] [3.3344, 6.1305] | -4.3338 [-6.5053, -3.8062] [-6.7069, -3.8038] | -0.0523 [-0.1319, 0.1099] [-0.1324, 0.1319] | 0.0388 [-0.1251, 0.0553] [-0.133, 0.0606] | -0.0954 [-0.2972, -0.0876] [-0.322, -0.0864] |
| UPDRS-III|PD|all | multivariate | -0.3874 [-1.27, -0.2782] [-1.313, -0.271] | 3.8208 [3.2427, 5.4832] [3.232, 5.7588] | -4.2082 [-6.1097, -3.6196] [-6.2708, -3.6171] | -0.0505 [-0.1337, 0.0886] [-0.1368, 0.1018] | -0.0542 [-0.1788, 0.0358] [-0.19, 0.0403] | -0.152 [-0.2998, -0.0567] [-0.3119, -0.0414] |
| UPDRS-III|Prodromal|all | LMM with covariates | -0.6396 [-1.4314, -0.6975] [-1.4438, -0.642] | 3.3247 [1.6771, 4.062] [1.5914, 4.1059] | -3.9643 [-5.4064, -2.7703] [-5.48, -2.7249] | -0.3969 [-0.5908, -0.1268] [-0.6061, -0.1245] | -0.0024 [-0.1581, 0.1083] [-0.1598, 0.1127] | 0.018 [-0.1792, 0.0827] [-0.1822, 0.0895] |
| UPDRS-III|Prodromal|all | multivariate | -0.7777 [-1.5619, -0.7857] [-1.5877, -0.7419] | 3.0252 [1.4062, 3.8688] [1.3218, 3.9242] | -3.8029 [-5.1833, -2.5478] [-5.2484, -2.5057] | -0.3309 [-0.5436, -0.0626] [-0.5591, -0.0592] | 0.018 [-0.1581, 0.1083] [-0.1598, 0.1127] | 0.018 [-0.1792, 0.0827] [-0.1822, 0.0895] |
| MoCA|PD|all | LMM with covariates | 0.0137 [-0.0911, 0.0523] [-0.1013, 0.0604] | 0.3095 [0.148, 0.4392] [0.1402, 0.4471] | -0.2958 [-0.4629, -0.1826] [-0.4704, -0.1814] | -0.0811 [-0.3309, 0.0488] [-0.3648, 0.049] | -0.0377 [-0.119, 0.0] [-0.1198, 0.0] | -0.0523 [-0.1495, 0.0526] [-0.1646, 0.0603] |
| MoCA|PD|all | multivariate | 0.0224 [-0.0841, 0.0569] [-0.0944, 0.0659] | 0.3225 [0.1544, 0.4554] [0.1474, 0.4666] | -0.3 [-0.4712, -0.1886] [-0.4775, -0.1881] | -0.0965 [-0.3288, 0.0707] [-0.3514, 0.075] | -0.0558 [-0.1388, 0.0] [-0.1434, 0.0] | -0.0523 [-0.1495, 0.0526] [-0.1646, 0.0603] |
| MoCA|Prodromal|all | LMM with covariates | 0.0149 [-0.0548, 0.0389] [-0.0566, 0.0416] | 0.0959 [0.0394, 0.123] [0.0393, 0.126] | -0.0809 [-0.1291, -0.0209] [-0.1319, -0.0134] | -0.0954 [-0.1725, 0.2443] [-0.1753, 0.2748] | 0.0 [-0.0136, 0.0617] [-0.0166, 0.062] | 0.0 [-0.0721, 0.0693] [-0.0811, 0.0768] |
| MoCA|Prodromal|all | multivariate | 0.013 [-0.0626, 0.0515] [-0.0685, 0.0556] | 0.1091 [0.0358, 0.1318] [0.0339, 0.1319] | -0.0962 [-0.147, -0.0337] [-0.1479, -0.0248] | -0.1089 [-0.1896, 0.2566] [-0.1924, 0.2949] | 0.0 [-0.0308, 0.0825] [-0.0339, 0.0828] | 0.0192 [-0.036, 0.075] [-0.0407, 0.0783] |
| SCOPA-AUT|PD|all | LMM with covariates | -0.0138 [-0.1177, 0.0761] [-0.1189, 0.0812] | 0.633 [0.336, 0.8469] [0.3087, 0.8488] | -0.6468 [-0.9189, -0.3968] [-0.9518, -0.3748] | -0.1806 [-0.2603, -0.005] [-0.2675, -0.0047] | 0.1321 [0.0424, 0.2008] [0.0398, 0.2187] | 0.1887 [0.0322, 0.2672] [0.0202, 0.2694] |
| SCOPA-AUT|PD|all | multivariate | 0.0098 [-0.0967, 0.0833] [-0.0968, 0.0863] | 0.6246 [0.3593, 0.8347] [0.3485, 0.8428] | -0.6148 [-0.8941, -0.4039] [-0.9329, -0.3924] | -0.1755 [-0.1989, 0.0326] [-0.199, 0.0418] | 0.1509 [0.0635, 0.1936] [0.0616, 0.202] | 0.1698 [0.0184, 0.2573] [0.0031, 0.2581] |
| SCOPA-AUT|Prodromal|all | LMM with covariates | -0.0535 [-0.2442, 0.0206] [-0.2456, 0.0359] | 0.7112 [0.5006, 0.9583] [0.4996, 0.9911] | -0.7647 [-1.0876, -0.4981] [-1.1168, -0.4667] | -0.2212 [-0.437, 0.0474] [-0.4657, 0.0791] | 0.0363 [-0.0267, 0.065] [-0.0332, 0.0673] | 0.0171 [-0.0169, 0.0939] [-0.0169, 0.1082] |
| SCOPA-AUT|Prodromal|all | multivariate | -0.0127 [-0.3113, 0.0276] [-0.3314, 0.0376] | 0.7731 [0.5173, 1.0277] [0.5168, 1.0539] | -0.7858 [-1.2246, -0.5106] [-1.2281, -0.485] | -0.1908 [-0.3588, 0.0596] [-0.3651, 0.0683] | 0.0185 [-0.0453, 0.082] [-0.0509, 0.085] | -0.0022 [-0.0464, 0.1219] [-0.0494, 0.1348] |

## Rules (fixed before computation)

| cell | comparator | R1 twin better calibrated | R2 comparator better resolution | R3 twin uncertainty more informative | R4 more uniform by width | R4 more uniform by last value |
|---|---|---|---|---|---|---|
| UPDRS-III|PD|all | LMM with covariates | yes | no | no | no | yes |
| UPDRS-III|PD|all | multivariate | yes | no | no | no | yes |
| UPDRS-III|Prodromal|all | LMM with covariates | yes | no | no | no | no |
| UPDRS-III|Prodromal|all | multivariate | yes | no | no | no | no |
| MoCA|PD|all | LMM with covariates | no | no | no | no | no |
| MoCA|PD|all | multivariate | no | no | no | no | no |
| MoCA|Prodromal|all | LMM with covariates | no | no | no | no | no |
| MoCA|Prodromal|all | multivariate | no | no | no | no | no |
| SCOPA-AUT|PD|all | LMM with covariates | no | no | no | no | no |
| SCOPA-AUT|PD|all | multivariate | no | no | no | no | no |
| SCOPA-AUT|Prodromal|all | LMM with covariates | no | no | no | no | no |
| SCOPA-AUT|Prodromal|all | multivariate | no | no | no | no | no |
