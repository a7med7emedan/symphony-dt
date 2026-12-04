# R1 rescoring package: test report, 2026-11-27 (v2, after coordinator changes 1 to 4)

`rescore.py` 2,333 lines, sha256 `978fc1a298f0445608caac1bf12077479bca4dd3319a5d55f87c87196cc2cba2`.
`rescore.sbatch` 20 lines, `153f4f2ad7c33c7dac89fd0144212be9ed964a40e6ce7c09fd8de76401258bc5` (`--time=48:00:00`).
`PASTE_1_CREATE.sh` (compressed) 621 lines, 48,212 bytes, `e143fca7b7110d69646b703b86c6c482d0782b21e8ab61d607978772d89e5297`.
`PASTE_1_CREATE_plain.sh` (fallback) 2,361 lines, 116,232 bytes, `9c9ab29799e9a2eccf6eae318e371fe14378ee06136f44fe7970128b800a22fa`.
There are 0 `$` signs in any deliverable. The full log is in `build/test_log.txt`, written by `build/run_all_tests.sh`.

## Changes in v2

1. **Defaults.**
   - Whole-cohort chains default to `symphony_v2/results/03_inference/_real_fits/fold_01/chains`. `FULLFIT_DIR`
     overrides it. Discovery runs only if the directory is absent, and the result is UNAVAILABLE otherwise. Each
     chain's draw count is checked against the recorded 15,033.
   - SBC campaigns: prior regime in `symphony_v2/results/03_inference/_model_validation/`, posterior regime in
     `b_sbc/`. For each campaign the job lists record files (counts by extension, example relative paths) and reports
     the top-level keys, types and second-level keys of one record (names only). Analysis follows only if the fields
     exist. The earlier probe of the `paths` module is removed.
2. **Robustness.**
   - Each item is written to its own `out/item__<name>.json` as soon as it finishes (privacy check, then atomic
     replace). M-09 also writes after each fold.
   - Order: items 1 to 8 (primary pool, then five-fold pool), then 11 (M-07), then 9 (M-09), then 10 (M-46).
   - `rescore_out.json` and the summary are rebuilt after every item from whatever item files exist. `--summarise-only`
     rebuilds them after a stop and reads no data.
   - Each item logs `ITEM_STATUS <item> <state> <s> s`, and each fold load logs `LOAD_STATUS`.
   - Wall time is 48 h.
3. **Events.** M-66 uses `bridge_gate.py` block B, as confirmed: confirmed motor, confirmed cognitive and composite,
   checked against `bridge_g1.json`. The M-48 seed is 20261132, as confirmed.
4. **Paste.**
   - PASTE_1 is one quoted heredoc of base64(gzip(tar)) decoded by `base64 -d | tar -xzf - -C r1_rescore`. The archive
     is reproducible: fixed mtime, gzip mtime 0, ustar format, uid and gid 0, mode 0644.
   - The full-heredoc version is kept as `PASTE_1_CREATE_plain.sh`.
   - PASTE_3 now ships only `rescore_out.json` and `rescore_summary.txt`, which hold every item. The per-item files stay
     on the cluster as the TIMEOUT backup.
   - `PASTE_3_IF_STOPPED_FIRST.txt` runs `--summarise-only`.

## How rescore.py is built

`build/rescore_template.py` plus `build/assemble.py`. The assembler checks the code-of-record shas (`score_fold.py`
946eb88b, `combine_fold.py` fccd8244, `bridge_gate.py` 94e10984). It then splices these 12 functions in by ast line
spans, so none is retyped: `node_times`, `obs_table`, `crps_samples`, `lmm_em`, `lmm_condition`, `read_gq`, `event_p`,
`chain_id`, `chain_files`, `ev_cond`, `auc_w`, `recal`.

The per-target loop of `score_fold.py` `main()` and the record builder of `bridge_gate.py` block B are kept line for
line. Extra lines only add widths, interval scores and discrete readings. At run time every copied function is
re-checked against the cluster's own files.

## The mock (`mock/build_mock.py`, output in `mock/tree/`)

The mock has 1,000 synthetic participants in five folds, PD and Prodromal, with sex, enrolment flags, conversions, SAA
and LEDD. It has three bounded integer scores, masked after 2.0 years.

- **Fold chains.** Folds 1, 3 and 4 have 8 converged chains (fold 1 in `chains/` and `chains_ext/`). Folds 2 and 5 have
  12 non-converged chains in `chains_a/b/c`. Each is a CmdStan-like CSV with 1,500 draws.
- **Whole cohort.** Four chains of **15,033 draws** at `REPO/results/03_inference/_real_fits/fold_01/chains`.
- **SBC, prior regime.** 80 `phase1/rep_NNNN/record.json` plus `fit.log`, and one malformed JSON, under
  `_model_validation/`. The records carry `replicate`, `admissible`, `theta_true` and `posterior_sd`.
- **SBC, posterior regime.** 30 `runs/rNNN/record.json` and `ranks.csv` under `home/b_sbc/`, in a different format:
  `rep`, `ranks`, `diagnostics` and `seed`, with no truths.
- **Code-of-record output.** Every stored artefact rescore.py reads was produced by the code of record on the mock:
  `thin_fold.py` and `thin_sens.py`, a mock GQ taking the exact CmdStan command line, `score_fold.py --test` and
  `score_sens.py --test`, `pool_folds.py`, `pool_sens.py`, `fold_events.py` (its regression PASS) and
  `bridge_gate.py --test`.

rescore.py runs in cluster mode with only the roots moved. In mock mode the fold-1 data sha is non-fatal, because the
mock cannot carry the real fold-1 constant.

## Results (`build/test_log.txt`)

| test | result |
|---|---|
| Full run, all items, default paths (no `--fullfit-dir`) | `COMPLETE`, rc 0, about 27 s; 21 item files plus merged JSON and summary; the only UNAVAILABLE string is the posterior-regime campaign, whose mock records have no truths (intended) |
| Reproduction gate vs mock `cv_pooled/pooled_scores.json` | PASS, max abs diff 0.0 (18 values plus 6 counts) |
| Per-target regression vs `target_scores.csv`, five folds | match (max 3.6e-15); LMM vs `scores.json` 0.0; LOCF bins equal |
| Verbatim check of copied functions | all True; `score_fold.py` sha equals the code of record |
| Confirmed events vs `bridge_g1.json` (`all` subset) | n and events equal; points and CIs max abs diff 0.0 |
| Five-fold pool vs `cv_pooled_sens/pooled_scores.json` | max abs diff 0.0 |
| M-46 on the default directory | located `default`; 15,033 draws per chain, equal to the record; 1,504 kept per chain |
| M-07 format report | prior regime: `{.json: 81, .log: 80}`, example `phase1/rep_0000/record.json`, keys `replicate, admissible, theta_true, posterior_sd`, KS and contraction computed. Posterior regime: `{.csv: 30, .json: 30}`, keys `rep, ranks, diagnostics, seed`, UNAVAILABLE with format listed |
| Independent recomputation, 18 values (pandas, numpy `inverted_cdf`, explicit bootstrap loop, raw GQ and chain CSVs) | 18 of 18 PASS |
| ESS vs arviz-stats 1.3.3, 480 cases with ties and a floor | max relative difference 7.4e-15 |
| Determinism: two full runs | identical apart from timings; the earlier `out/` moved to `stale/STALE_<utc>_*` |
| A. gate reference +0.0001 | STOP, rc 2 |
| B. a required `gq_ho.csv` missing | STOP with the path, rc 2 |
| C. one per-target value changed by 1e-6 | STOP fold_4, rc 2 |
| D. fold 1 not converged | STOP, rc 2 |
| E. both SBC dirs absent; default whole-cohort dir absent; fold 2 without draws | COMPLETE; both campaigns `UNAVAILABLE: directory not found`; M-46 `done` via discovery; five-fold pool UNAVAILABLE |
| F. omics absent; visits time column unrecognised; fold 3 with 12 chains; GQ exits 3 | COMPLETE; SAA and dose strata UNAVAILABLE with reasons (columns listed without identifier names); M-09 per fold reasons |
| G. cluster mode without `SLURM_JOB_ID` | STOP, nothing written, rc 2 |
| **Hard kill (SIGKILL at 45 s, as a TIMEOUT) during M-09 fold 3** | rc 137; 20 item files intact (16 pool items, both meta files, M-07, and M-09 partial with fold_1 done); no temp file left; `--summarise-only` rc 0 rebuilds the merged JSON: gate kept, all items, M-09 `running; finished so far: fold_1`, M-46 absent |
| Privacy unit tests | refuses `patno`, `i`, `Participant`, counts 7 and 1, a 201-item list, a `patno` string; the writer withholds offending nodes and records `privacy_withheld` |
| Compressed PASTE_1 round trip (prefix redirected) | `rescore.py` and `rescore.sbatch` reproduced **byte for byte** (`cmp`); a second paste moves earlier files to `STALE_*` |
| Plain fallback PASTE_1 | both files reproduced (prefix-adjusted sha equal) |
| PASTE_3 round trip | 63,205 base64 characters; untarred `rescore_out.json` identical to the source |

## Assumptions about cluster paths and record formats

VERIFIED = seen in the code of record, the evidence files, or the project record as given by the coordinator.
ASSUMED = not seen. The script checks each item and stops (core) or writes UNAVAILABLE (optional).

| # | item | label | where seen / how handled |
|---|---|---|---|
| 1 | HOLD, REPO, PY, GQ; fold dirs and file names; `score/` files; `data_record.json` folds 2 to 5; fold-1 sha constants | VERIFIED | `score_fold.py`, `make_jobs.py`, `fit_fold.py`, `combine_fold.py`, `pool_folds.py` |
| 2 | Chain dirs `chains`, `chains_ext`, `chains_a/b/c`; ids 1..8 or 1..12; 1,500 draws per fold chain | VERIFIED | `combine_fold.py`, `thin_fold.py`, `fit_record_cv.json` |
| 3 | Folds 3 and 4 have exactly 8 chains | ASSUMED | M-09 marks a non-8-chain fold UNAVAILABLE |
| 4 | GQ command line and seed 20261021 | VERIFIED | `make_jobs.py`, `sens.sbatch` |
| 5 | GQ output rows keep the fitted_params order (needed for the per-chain ESS split) | ASSUMED | CmdStan behaviour |
| 6 | GQ accepts a 2,000-draw input whose header comments say 1,500 samples | ASSUMED | the 400-draw `thin.csv` has the same header |
| 7 | Folds 2 and 5 from `score_sens/` | VERIFIED | `fold_events.py`, `fold_events.json` |
| 8 | `cv_pooled/`, `cv_pooled_sens/`, `bridge_g1/bridge_g1.json` locations; gate values | VERIFIED | `pool_folds.py`, `make_sens.py`, G1 paste, `evidence/pooled_scores.json` |
| 9 | Participant order, test set, sex coding, cohort strings | VERIFIED | `score_fold.py`, `pool_folds.py` |
| 10 | `paths.PREPROC_DIR` and `SPLITS_DIR` equal `results/02_preprocessing` and `results/01_splits` | ASSUMED | brief; usage of `paths` is VERIFIED; equality recorded in the output |
| 11 | Importing `paths` writes nothing | ASSUMED | `score_fold.py` does the same import; Python runs with `-B` |
| 12 | `baseline.csv` `enrl_*` and `converted_to_pd` columns and coding | ASSUMED | brief; missing columns listed |
| 13 | `omics.csv` (`patno`, `saa_positive`, `saa_missing`), rule "any known positive row" | ASSUMED | brief; else UNAVAILABLE |
| 14 | `visits.csv` `ledd` plus a years-since-baseline column on the forecasts' time origin; nearest visit within 0.125 years | ASSUMED | else UNAVAILABLE with the column names |
| 15 | Whole-cohort directory, 4 chains of about 29.2 GB, 15,033 draws, no saved warm-up | VERIFIED (project record via coordinator) | existence checked; draws checked against 15,033 |
| 16 | Whole-cohort column names `a.1`, `b.1`, `sigma_xi.1`, `sigma_obs.1`, `mu_r.1`, `c_MM`, `c_CM`, `c_CC`, `c_CN`, `c_NM`, `c_NN` | VERIFIED for fold chains; ASSUMED for the whole-cohort CSV | a missing column gives UNAVAILABLE |
| 17 | SBC campaign directories `_model_validation/` and `b_sbc/` | VERIFIED (project record via coordinator) | existence checked |
| 18 | SBC record format: JSON with a truth field (`theta_true`, `true_values`, `truth`, `true`, `theta`), an admissibility flag (`admissible`, `is_admissible`, `admissible_replicate`), and posterior SDs (`posterior_sd`, `post_sd`, ...), at most one nesting level, within 6 directory levels | ASSUMED | if not matched, UNAVAILABLE, but the format of one record is listed so the next run can read it |
| 19 | Fold-fit chain lines are the same size as whole-cohort lines (about 1.9 MB), so about 23 GB read and about 10 GB of scratch per fold | ASSUMED | free scratch checked per fold |
| 20 | `/scratch/<SLURM_JOB_ID>` can be created, and is wiped at job end | VERIFIED (coordinator) | the job checks `/scratch` exists |
| 21 | `--qos=standard`, `--partition=cpu`, logs `%j`; partition max 168 h | VERIFIED | `make_jobs.py`, `sens.sbatch`, coordinator |
| 22 | `clip.sh` takes about 63 to 100 KB on stdin | ASSUMED | same pattern as G1/G2 |
| 23 | GNU `base64 -d` and `tar -xzf -` on the frontend | ASSUMED | standard on Linux; the plain paste is the fallback |

## What the mock could not test

- Real scale: about 29k targets; 117 GB M-46 stream; about 70 GB M-09 read; memory and storage throughput; GQ run time.
  The run-time figures are estimates.
- The real GQ executable on 2,000 draws: header validation, output layout and row order.
- The gate against real numbers. On the mock it gates against the code of record's mock output; the embedded constants
  are checked equal to the evidence file.
- Real formats of rows 12 to 14, 16 and 18. For the SBC records, the job now reports their structure.
- Slurm itself: directives, a real TIMEOUT signal sequence (tested here with SIGKILL, the hardest case), `/scratch`,
  and `clip.sh`.
- Pasting into the real terminal. The printed shas catch a damaged paste.
- Cluster numpy and pandas versions. The per-target regression at 1e-9 stops the job on any drift.
- Real suppression patterns. The mock twin is better calibrated than the real one.

## Choices still open to overrule

1. **M-21:** verdicts use the unrounded estimate and bound; twin and LMM are reported on all targets and on
   LOCF-defined targets.
2. **M-31:** the LMM discrete reading uses its 2,000 `score_fold.py` draws. V is shared across forecasters.
3. **M-09:** ESS is NaN for a constant indicator or variable. arviz would return the draw count instead.
4. **M-13:** dose change is |ΔLEDD| >= 100 mg between the visits nearest the anchor and the target, with an "unknown"
   stratum.
5. **M-37, posterior regime:** contraction uses the variance of the truths as the prior variance. That is valid only
   for the prior regime, so the posterior-regime result is labelled only.
