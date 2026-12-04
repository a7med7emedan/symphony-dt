# R2 job 4 (X3, X4, X5): mock test report, 2026-12-02

Package: `rescore4.py` d9d00a62..., `rescore4.sbatch` 113d8d5b..., `PREREG_X3_X4_X5_2026-12-02.md` d58085d7...,
`run_x345.sh` 215b680f..., `collect_x345.sh` d01a47c4... (MANIFEST.sha256). Paste: `PASTE_X345.txt`, base64 of a
reproducible tar.gz (18,725 bytes), no `$` sign.

Environment: Python 3.13, numpy 2.4.6, pandas 3.0.5 (cluster: Python 3.11.15, numpy 2.4.6, pandas 3.0.5).

Mock: `build_mock.py` (400 synthetic participants, five folds, Stan data layout, 400 stored draws, 8 chains of 1,500
draws, mock GQ with the CmdStan command line, site partition and composition). `make_ref.py` writes the mock
`pooled_scores.json`. The code of record (rescore.py, rescore2.py) was run on the mock to give the reference outputs.

| test | result |
|---|---|
| full run, mock | COMPLETE, rc 0, about 20 s; every Gate 0 row PASS (job 1 gate 0.0; Table 33 84 cells, 420 numbers, 0.0; M-09 pooled 105 numbers 0.0, ESS 192 numbers 0.0) |
| recorder | every recorded plain CRPS equal to the stored column; no unassigned call; twin fair vs crps_vec 2e-14 |
| G0.1 value perturbed by 1e-4 | FAIL row printed, job stops before the 2,000 draws, rc 2, no X item written |
| one chain removed in fold 4 | M-09 fold 4 UNAVAILABLE, G0.3 rows FAIL, job stops, rc 2 |
| no cluster paths (non-mock) | STOP on sha256 of inputs, nothing computed, rc 2 |
| paste simulation | extraction and both sha256 checks OK; run and collect scripts end to end with stubbed sbatch and sacct |
