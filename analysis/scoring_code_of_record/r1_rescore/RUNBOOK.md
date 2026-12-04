# R1 rescoring package: runbook

POST HOC, outside the pre-registration. No model fit and no SBC run. One Slurm job re-reads the stored forecast draws,
chains and records and writes aggregates only. Read only on `symphony_holdout/`, `symphony_v2/` and `b_sbc/`. It
writes only to `/mnt/std-pool/homedirs/ahemedan/r1_rescore/` and `/scratch/<jobid>/`, which the cluster wipes at job
end. It never deletes anything and runs no git.

## The pastes

Each paste is its own step. None contains a `$` sign.

| step | file | what it does | expected result |
|---|---|---|---|
| 1 | `PASTE_1_CREATE.sh` (621 lines, 48,212 bytes) | `mkdir -p r1_rescore/logs`; moves an earlier `rescore.py` or `rescore.sbatch` to `STALE_*` (never overwrites); one quoted heredoc of base64(gzip(tar)) piped to `base64 -d \| tar -xzf - -C r1_rescore`; prints `wc -l` and `sha256sum` through `clip.sh` | `2333 rescore.py`, `20 rescore.sbatch`; sha256 `978fc1a298f0445608caac1bf12077479bca4dd3319a5d55f87c87196cc2cba2` (rescore.py), `153f4f2ad7c33c7dac89fd0144212be9ed964a40e6ce7c09fd8de76401258bc5` (rescore.sbatch) |
| 1 (fallback) | `PASTE_1_CREATE_plain.sh` (2,361 lines, 116,232 bytes) | same result with both files as plain quoted heredocs | same line counts and shas |
| 2 | `PASTE_2_SUBMIT.txt` | `sbatch /mnt/std-pool/homedirs/ahemedan/r1_rescore/rescore.sbatch` | `Submitted batch job <id>` |
| 3a (only if the job did not end COMPLETE) | `PASTE_3_IF_STOPPED_FIRST.txt` | `python -B rescore.py --summarise-only`: rebuilds `rescore_out.json` and the summary from the per-item files; reads no data; safe on the frontend | `WROTE rescore_out.json ... status SUMMARISED ...` |
| 3 | `PASTE_3_COLLECT.txt` | tars `out/rescore_out.json` and `out/rescore_summary.txt`, gzip plus base64, one line through `clip.sh` | about 60 to 100 thousand characters (63,205 on the mock) |

Do not submit if the shas from paste 1 differ from the table.

Defaults now built in (no export needed):

- **Whole-cohort chains (M-46):** `symphony_v2/results/03_inference/_real_fits/fold_01/chains`. These are four CmdStan
  CSVs of about 29.2 GB each, 15,033 draws per chain, with no saved warm-up. The job checks each chain's draw count
  against 15,033. `FULLFIT_DIR` overrides the default:
  `sbatch --export=ALL,FULLFIT_DIR=<dir> /mnt/std-pool/homedirs/ahemedan/r1_rescore/rescore.sbatch`.
  If the directory is absent, the job searches the home folder for it. If that finds nothing, M-46 is `UNAVAILABLE`.
- **SBC campaigns (M-07):** the prior regime in `symphony_v2/results/03_inference/_model_validation/` and the posterior
  regime in `/mnt/std-pool/homedirs/ahemedan/b_sbc/`. Both are read only.

## Job

`--partition=cpu --qos=standard --cpus-per-task=4 --mem=64G --time=48:00:00 --no-requeue`, not exclusive. The 48 h
is a wall, not a target.

- The script `cd`s to `symphony_v2` as the code of record does, and runs Python with `-B` so no `__pycache__` is
  written there.
- Logs go to `r1_rescore/logs/rescore-<jobid>.out` and `.err`.
- Without `SLURM_JOB_ID` the job prints `STOP` and writes nothing. `--summarise-only` is the one exception.

## Status, one line each

- Accounting: `sacct --name=r1-rescore --starttime=2026-11-27 --format=JobID,JobName,State,Elapsed,MaxRSS,ExitCode`
- Progress: `tail -n 40 /mnt/std-pool/homedirs/ahemedan/r1_rescore/logs/rescore-*.out`

Log markers:

- `LOAD_STATUS fold_K done <s> s`
- `GATE PASS|FAIL`
- `ITEM_STATUS <item> done|UNAVAILABLE|ERROR <s> s`, one line per item
- `M-07 campaign <name> <status>`
- `M-09 fold <k> done`
- `WROTE rescore_out.json ... | status ...`
- `COMPLETE` or `STOP`

## Order of work and expected run time (estimate, not measured on the cluster)

Line size is taken from the record: 29.2 GB / 15,033 draws is about 1.9 MB per draw line. The fold fits are assumed
to have the same line size, since they are the same model with the same N.

| order | stage | what | estimate |
|---|---|---|---|
| 0 | preflight | every required path checked; missing ones give `STOP missing required inputs: <paths>` | seconds |
| 0 | load | five folds: `gq_ho.csv` (400 draws), data, LOCF bins, LMM refit, per-target loop verbatim from `score_fold.py` | 10 to 30 min |
| 0 | GATE | pooled twin cov95, cov50, CRPS (folds 1, 3, 4) against `pooled_scores.json`; `STOP` and exit 2 on any difference | seconds |
| 1 to 8 | M-42, M-31/35, M-36/06, M-21 with leave-one-fold-out, M-49, M-26/53/13, M-66/17, M-48; primary pool, then five-fold pool | cheap | 5 to 15 min |
| 11 | M-07/37 | list both campaigns, report one record's format, analyse if the fields exist | minutes, set by the file count |
| 9 | M-09 | per fold: thin 8 chains (about 23 GB read), GQ on 2,000 draws in scratch (about 10 GB per fold), read back | 30 to 120 min per fold; GQ time unknown |
| 10 | M-46 | stream the four whole-cohort CSVs (about 117 GB), every 10th draw | 15 to 60 min, set by storage throughput |

Expected total: 2 to 8 hours.

**TIMEOUT safety.** Each item is written to `out/item__<name>.json` the moment it finishes, by an atomic replace after
the privacy check. M-09 also rewrites its own file after each fold. `rescore_out.json` and `rescore_summary.txt` are
rebuilt from the metadata plus whatever item files exist, after every item. A TIMEOUT or kill therefore loses only the
item that was running. After a stop, run paste 3a, then paste 3.

## Output files (`r1_rescore/out/`, aggregates only)

| file | content |
|---|---|
| `item__pool__<pool>__<item>.json`, `item__pool__<pool>__meta.json`, `item__M-07_M-37_sbc.json`, `item__M-09_2000_draws.json`, `item__M-46_posterior_correlations.json` | one finished item each, `{"item": name, "result": ...}` |
| `rescore_out.json` | the merged JSON: `status` (`COMPLETE`, `STOP: <reason>`, `running; last item finished: ...`, or `SUMMARISED ...`), `gate`, `regression`, `code_of_record`, `pools.<pool>.<item>`, `M-07_M-37_sbc`, `M-09_2000_draws`, `M-46_posterior_correlations`, `item_files`, `seeds`, versions, script sha |
| `rescore_summary.txt` | about 60 lines of headline numbers built from the merged JSON; free text has its digits masked |

Further conventions:

- **Intervals.** Every interval is `[estimate, 2.5%, 97.5%]` from the participant-cluster bootstrap (B = 1,000, seed
  20261021, built exactly as in `pool_folds.py`).
- **Suppression.** A cell under 10 participants is `{"n_part": "<10", "suppressed": true}`.
- **Privacy check.** It refuses keys named `patno`, `patient_id`, `i` or `participant`, any integer from 1 to 9, and
  any list longer than 200. An unforeseen offending node is replaced, and `privacy_withheld` records where.
- **Earlier output.** An earlier `out/` is moved to `r1_rescore/stale/STALE_<utc>_*`.
- **M-07 format report.** For each campaign the output lists file counts by extension, example relative paths, and the
  top-level keys and types of one record (names only, never values). This is reported even when the analysis is
  `UNAVAILABLE`.

## If it stops

| message | meaning |
|---|---|
| `STOP missing required inputs: ...` | a path from the code of record is not there; nothing computed |
| `STOP reproduction gate failed` | the recomputed pooled values differ from `pooled_scores.json`; see `gate.rows` |
| `STOP fold_K: recomputed per-target scores differ from target_scores.csv` | the verbatim scoring does not reproduce the stored per-target file (1e-9); see `regression` |
| `STOP fold_K data sha mismatch` | data files differ from the fold-1 constant or `data_record.json` |
| `STOP cluster cv_pooled/pooled_scores.json differs from the embedded evidence values` | the cluster file is not the evidence copy |
| item `UNAVAILABLE: ...` | an optional input is missing; the job continues |
