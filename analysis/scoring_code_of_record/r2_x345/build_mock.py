#!/usr/bin/env python3
"""Mock tree for testing rescore4.py: synthetic participants, five folds, fit/target data in the Stan layout read by
rescore.py, 400 stored draws per primary fold, 8 chains of 1,500 draws, a mock GQ executable with the CmdStan command
line, partition of record, site composition. Nothing here is PPMI data."""
import json, os, sys, stat, hashlib
from pathlib import Path
import numpy as np
import pandas as pd

M = Path(sys.argv[1]).resolve()
rng = np.random.default_rng(7)
P = 400
HOLD, REPO = M / "HOLD", M / "REPO"
PRE, SPL = REPO / "results" / "02_preprocessing", REPO / "results" / "01_splits"
for d in (HOLD, PRE, SPL, REPO / "src", M / "bin", M / "scratch", M / "home"):
    d.mkdir(parents=True, exist_ok=True)
(REPO / "src" / "paths.py").write_text('PREPROC_DIR = "%s"\nSPLITS_DIR = "%s"\n' % (PRE, SPL))

patno = np.arange(3001, 3001 + P)
cohort = np.where(rng.random(P) < 0.5, "Parkinson's Disease", "Prodromal")
sex = rng.integers(0, 2, P)
age = rng.normal(64, 8, P)
fold = rng.integers(1, 6, P)
base = pd.DataFrame({"patno": patno, "cohort": cohort, "sex": sex, "age_baseline_years": age})
base.to_csv(PRE / "baseline.csv", index=False)
pd.DataFrame({"patno": patno, "fold": fold, "cohort": cohort}).to_csv(SPL / "fold_assignments.csv", index=False)

# site partition of record: five site groups plus a few without a site
site = np.array(["S%02d" % s for s in rng.integers(1, 21, P)], dtype=object)
unknown = rng.random(P) < 0.04
grpfold = (np.array([int(s[1:]) for s in site]) % 5) + 1
part = pd.DataFrame({"patno": patno, "site": np.where(unknown, "", site), "cohort": cohort,
                     "fold": np.where(unknown, np.nan, grpfold),
                     "role": np.where(unknown, "held_out_unknown_site", "site_fold")})
(M / "r1_rescore3" / "in").mkdir(parents=True, exist_ok=True)
part.to_csv(M / "r1_rescore3" / "in" / "fold_assignments_site.csv", index=False)
rows = []
for g in range(1, 6):
    s = part[(part["role"] == "site_fold") & (part["fold"] == g)]
    sz = s.groupby("site").size()
    rows.append({"fold": g, "n_participants": len(s), "n_pd": int((s["cohort"] != "Prodromal").sum()),
                 "n_prodromal": int((s["cohort"] == "Prodromal").sum()), "n_sites": sz.size,
                 "min_site_size": int(sz.min()), "max_site_size": int(sz.max())})
s = part[part["role"] == "held_out_unknown_site"]
rows.append({"fold": np.nan, "n_participants": len(s), "n_pd": int((s["cohort"] != "Prodromal").sum()),
             "n_prodromal": int((s["cohort"] == "Prodromal").sum()), "n_sites": np.nan, "min_site_size": np.nan,
             "max_site_size": np.nan})
pd.DataFrame(rows).to_csv(SPL / "site_fold_composition.csv", index=False)

# trajectories
L, U = [0.0, 0.0, 0.0], [132.0, 30.0, 69.0]
b0 = {1: rng.normal(np.where(cohort == "Prodromal", 4, 22), 6), 2: rng.normal(27, 2, P), 3: rng.normal(8, 4, P)}
b1 = {1: rng.normal(np.where(cohort == "Prodromal", 0.6, 2.2), 1.0), 2: rng.normal(-0.3, 0.3, P),
      3: rng.normal(0.5, 0.5, P)}
sd = {1: 4.0, 2: 1.4, 3: 3.0}
vis = {}
for j in range(P):
    nv = rng.integers(4, 13)
    tt = np.round(np.cumsum(np.r_[0.0, rng.choice([0.5, 1.0], nv - 1)]), 2)
    vis[j] = tt
Y = {}
for j in range(P):
    for k in (1, 2, 3):
        for t in vis[j]:
            if rng.random() < 0.08 and t > 0:
                continue
            Y[(j, k, float(t))] = float(np.clip(np.round(b0[k][j] + b1[k][j] * t + rng.normal(0, sd[k])), L[k - 1],
                                                U[k - 1]))
dmat = rng.normal(0, 1, (3, P))
zmat = rng.normal(0, 1, (6, P))


def gq_lines(n_draw, mu, s, seed, theta=None):
    r = np.random.default_rng(seed)
    out = []
    for d in range(n_draw):
        sh = 0.0 if theta is None else 0.3 * theta[d]
        x = np.clip(mu + sh + s * r.standard_normal(mu.size), 0, None)
        out.append(",".join("%.6g" % v for v in x))
    return out


for f in (1, 2, 3, 4, 5):
    root = HOLD / ("fold_%02d_ho" % f)
    (root / "score").mkdir(parents=True, exist_ok=True)
    test = fold == f
    step_start, K, h, obs_start, obs_count, obs_k, obs_node, y = [], [], [], [], [], [], [], []
    meta = []
    for j in range(P):
        tt = vis[j]
        step_start.append(len(h))
        K.append(len(tt) - 1)
        h += list(np.diff(tt))
        obs_start.append(len(y))
        c = 0
        anchor = max(t for t in tt if t <= 2.0)
        for n, t in enumerate(tt):
            for k in (1, 2, 3):
                if (j, k, float(t)) not in Y:
                    continue
                if test[j] and t > 2.0:
                    meta.append({"i": j, "k": k, "t": float(t), "y": Y[(j, k, float(t))], "horizon": float(t - anchor),
                                 "cohort": cohort[j], "sex": int(sex[j])})
                    continue
                obs_k.append(k)
                obs_node.append(n + 1)
                y.append(Y[(j, k, float(t))])
                c += 1
        obs_count.append(c)
    fit = {"N": P, "step_start": step_start, "K": K, "h": h, "obs_start": obs_start, "obs_count": obs_count,
           "obs_k": obs_k, "obs_node": obs_node, "y": y, "dmat": dmat.tolist(), "zmat": zmat.tolist()}
    meta = pd.DataFrame(meta)
    tgt = {"n_obs": len(meta), "y": meta["y"].tolist(), "obs_k": meta["k"].tolist(), "Lk": L, "Uk": U}
    (root / "stan_data_fit.json").write_text(json.dumps(fit))
    (root / "stan_data_targets.json").write_text(json.dumps(tgt))
    meta.to_csv(root / "targets_meta.csv", index=False)
    (root / "fit_record_cv.json").write_text(json.dumps({"converged": f in (1, 3, 4)}))
    (root / "data_record.json").write_text(json.dumps({"fit_data_sha256": "x", "target_data_sha256": "y"}))
    # forecast centre per target: participant's own line, slightly biased in the prodromal motor class
    ii, kk = meta["i"].to_numpy(), meta["k"].to_numpy()
    mu = np.array([b0[k][i] + b1[k][i] * t for i, k, t in zip(ii, kk, meta["t"])])
    s_ = np.array([sd[k] * (0.7 if (k == 1 and cohort[i] == "Prodromal") else 1.1) for i, k in zip(ii, kk)])
    if True:
        hdr = ",".join(["lp__"] + ["y_rep_c.%d" % (q + 1) for q in range(len(meta))])
        lines = gq_lines(400, mu, s_, 100 + f)
        (root / "score" / "gq_ho.csv").write_text("# mock\n" + hdr + "\n" + "\n".join("0," + l for l in lines) + "\n")
        np.save(root / "mock_mu.npy", np.vstack([mu, s_]))
    if f in (1, 3, 4):
        ch = root / "chains"
        ch.mkdir(exist_ok=True)
        for c in range(1, 9):
            r = np.random.default_rng(1000 * f + c)
            th = np.cumsum(r.normal(0, 0.05, 1500)) * 0.1 + r.normal(0, 1, 1500)
            body = "\n".join("%.6f,%.6f" % (-10 + 0.01 * v, v) for v in th)
            (ch / ("fold_%d_%d.csv" % (f, c))).write_text("# model=mock\nlp__,theta\n# Adaptation terminated\n" + body +
                                                          "\n# Elapsed\n")

gq = M / "bin" / "symphony_ppc_gq"
gq.write_text("""#!/usr/bin/env python3
import sys, json
import numpy as np
from pathlib import Path
a = sys.argv[1:]
fp = [x.split("=", 1)[1] for x in a if x.startswith("fitted_params=")][0]
fl = [x.split("=", 1)[1] for x in a if x.startswith("file=")]
data, out = Path(fl[0]), Path(fl[1])
seed = int([x.split("=", 1)[1] for x in a if x.startswith("seed=")][0])
mu, s = np.load(data.parent / "mock_mu.npy")
th = [float(l.split(",")[1]) for l in open(fp) if l.strip() and not l.startswith("#") and not l.startswith("lp__")]
r = np.random.default_rng(seed)
with open(out, "w") as f:
    f.write("# gq mock\\n" + ",".join(["lp__"] + ["y_rep_c.%d" % (q + 1) for q in range(mu.size)]) + "\\n")
    for t in th:
        x = np.clip(mu + 0.3 * t + s * r.standard_normal(mu.size), 0, None)
        f.write("0," + ",".join("%.6g" % v for v in x) + "\\n")
""")
gq.chmod(gq.stat().st_mode | stat.S_IEXEC)
print("mock tree", M, "participants", P)
