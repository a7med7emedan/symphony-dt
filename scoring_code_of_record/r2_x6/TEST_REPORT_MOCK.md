# R2 job 5 (X6): mock test report, 2026-12-02

Package: rescore5.py 0738f8ba..., rescore5.sbatch 2937fe4f... (96G, 4 cores, 08:00:00), PREREG_X6_2026-12-02.md
fd874ddf..., run_x6.sh e11351c4..., collect_x6.sh 051d0d6f.... Paste PASTE_X6.txt: base64 of a reproducible tar.gz,
no `$` sign.

Mock (`build_mock2.py`): 160 synthetic participants simulated from model.stan's dynamics; D39 grid on whole days; full
Stan data blocks for fit and targets; 8 chains x 1,500 draws with every parameter column; a mock GQ, a scalar
re-implementation written separately from the simulator, that writes y_rep_c and mu_c; visits.csv with exam state;
raw PPMI-style tables. Jobs 1 and 2 were run on the mock to make the references.

| test | result |
|---|---|
| Gate 0 (job 4's, rerun) | all rows PASS |
| G1 | 95 of 95 participants match the substep rule; 0 targets off a node; anchor difference 0.0; one shared grid |
| G2, location under the posterior path | NumPy simulator vs the separate mock GQ, largest relative difference 5.0e-10 |
| G2, coverage | largest class difference 0.0126 with about 100 targets per class (mock tolerance 0.05; cluster tolerance 0.01) |
| X6a to X6e | all computed; COMPLETE in 44 s |
| G2 failure path | with the mock coverage tolerance at 0.01, X6a was withheld and X6b to X6e still ran |
