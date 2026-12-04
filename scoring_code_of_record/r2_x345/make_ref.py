#!/usr/bin/env python3
"""Mock only: writes HOLD/cv_pooled/pooled_scores.json for the mock tree (cells <score>|all and strata cohort lines),
computed with rescore.py's own loader and Pool, so the rescore.py and rescore4.py gates can pass on the mock."""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, sys.argv[2])
import rescore as R

m = Path(sys.argv[1]).resolve()
cfg = R.make_cfg(argparse.Namespace(mock_root=str(m), gate_ref=None, fullfit_dir=None, items="core"))
ctx = R.load_context(cfg)
folds = {f: R.load_fold(f, cfg, ctx, "score") for f in R.PRIMARY}
pool = R.Pool("p", [folds[f]["df"] for f in R.PRIMARY])
cells, strata = {}, {}
for k, name in R.ENDPOINTS.items():
    sub = pool.df[pool.df["k"] == k]
    com = sub[sub["locf"] == 1.0].copy()
    c = {"n_all": len(sub), "n_common": len(com), "twin": {}, "twin_all": {}}
    for part, fr in (("twin", com), ("twin_all", sub)):
        for mm in ("c95", "c50", "crps"):
            c[part][mm] = pool.boot(fr, "tw_" + mm)
    com["_d"] = com["tw_crps"] - com["lo_crps"]
    c["crps_diff_twin_minus_locf"] = pool.boot(com, "_d")
    cells[name + "|all"] = c
    for coh in (R.PD, R.PRO):
        s = sub[sub["cohort"] == coh]
        strata["%s|cohort=%s" % (name, coh)] = {"n": len(s), "n_part": R.npart(s), "twin_c95": pool.boot(s, "tw_c95")}
out = m / "HOLD" / "cv_pooled"
out.mkdir(parents=True, exist_ok=True)
(out / "pooled_scores.json").write_text(json.dumps({"cells": cells, "strata": strata}))
print("wrote", out / "pooled_scores.json")
