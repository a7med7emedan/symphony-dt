#!/usr/bin/env python3
"""Mock tree for rescore5.py: synthetic participants simulated from model.stan's own dynamics, the D39 grid on whole
days, full Stan data blocks for fit and targets, 8 chains x 1,500 draws with every parameter column, a mock GQ (written
independently of rescore5's simulator) with the CmdStan command line, visits.csv with exam state, raw PPMI-style
tables, site partition. No PPMI data."""
import json, math, stat, sys
from pathlib import Path
import numpy as np
import pandas as pd

M = Path(sys.argv[1]).resolve()
N = int(sys.argv[2]) if len(sys.argv) > 2 else 160
rng = np.random.default_rng(11)
HOLD, REPO = M / "HOLD", M / "REPO"
PRE, SPL, RAW = REPO / "results" / "02_preprocessing", REPO / "results" / "01_splits", M / "RAWPPMI"
for d in (HOLD, PRE, SPL, REPO / "src", M / "bin", M / "scratch", RAW):
    d.mkdir(parents=True, exist_ok=True)
(REPO / "src" / "paths.py").write_text('PREPROC_DIR = "%s"\nSPLITS_DIR = "%s"\nRAW_DIR = "%s"\n' % (PRE, SPL, RAW))
P = 2
patno = np.arange(5001, 5001 + N)
cohort = np.where(np.arange(N) % 2 == 0, "Parkinson's Disease", "Prodromal")
sex = rng.integers(0, 2, N)
fold = (np.arange(N) // 2 % 5) + 1
pd.DataFrame({"patno": patno, "cohort": cohort, "sex": sex, "age_baseline_years": rng.normal(64, 8, N)}).to_csv(
    PRE / "baseline.csv", index=False)
pd.DataFrame({"patno": patno, "fold": fold, "cohort": cohort}).to_csv(SPL / "fold_assignments.csv", index=False)
# partition
site = np.array(["S%02d" % s for s in rng.integers(1, 21, N)], dtype=object)
unknown = np.zeros(N, bool)
unknown[[3, 77]] = True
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

# truth
L, U = np.array([0.0, 0.0, 0.0]), np.array([132.0, 30.0, 69.0])
T = {"mu_r": np.array([-1.2, -2.0, -1.5]), "Gamma": rng.normal(0, 0.1, (3, 3)), "Amat": rng.normal(0, 0.1, (3, P)),
     "c": np.array([0.1, 0.05, 0.05, 0.02, 0.05, 0.05]), "sigma_r": np.array([0.4, 0.3, 0.3]),
     "sigma_xi": np.array([0.8, 0.4, 0.5]), "a": np.array([-2.0, -2.2, -1.8]), "b": np.array([0.8, 0.6, 0.7]),
     "sigma_obs": np.array([5.0, 1.5, 3.5]), "kappa": np.zeros(3), "lambda_ledd": -0.15}
dmat = np.vstack([rng.normal(0, 1, N), sex, rng.integers(0, 2, N)]).astype(float)
zmat = rng.normal(0, 1, (P, N))
s0 = rng.normal(0, 1, (3, N))
b_raw = rng.normal(0, 1, (3, N))


def Cmat(c):
    C = np.zeros((3, 3))
    C[0, 0], C[1, 0], C[1, 1], C[1, 2], C[2, 0], C[2, 2] = c
    return C


lg = lambda x: 1 / (1 + np.exp(-x))
vis_days = {}
for i in range(N):
    nv = int(rng.integers(5, 9))
    days = np.cumsum(np.r_[0, rng.choice([182, 183, 365, 274, 300, 540], nv - 1)])
    vis_days[i] = days
# grid (D39) and simulation
K, step_start, h, node_of_visit = [], [], [], {}
for i in range(N):
    step_start.append(len(h))
    nodes = [0]
    for a_, b_ in zip(vis_days[i][:-1], vis_days[i][1:]):
        dd = int(b_ - a_)
        n = (8 * dd + 1460) // 1461
        h += [dd / 365.25 / n] * n
        nodes.append(nodes[-1] + n)
    K.append(len(h) - step_start[-1])
    node_of_visit[i] = [x + 1 for x in nodes]
n_steps = len(h)
eps_true = rng.normal(0, 1, (3, n_steps))
C = Cmat(T["c"])
lat = {}
for i in range(N):
    r = T["mu_r"] + T["Gamma"] @ dmat[:, i] + T["Amat"] @ zmat[:, i] + T["sigma_r"] * b_raw[:, i]
    s = [s0[:, i].copy()]
    for kk in range(K[i]):
        n = step_start[i] + kk
        x = lg(s[-1])
        drive = np.logaddexp(0, r + C @ x)
        xi = np.exp(-0.5 * h[n] * T["sigma_xi"] ** 2 + math.sqrt(h[n]) * T["sigma_xi"] * eps_true[:, n])
        s.append(s[-1] + h[n] * drive * xi)
    lat[i] = np.array(s)
ledd = {i: (np.clip(rng.normal(0, 1, len(vis_days[i])), -2, 3) if cohort[i] != "Prodromal" else np.zeros(len(vis_days[i])))
        for i in range(N)}
OBS = []
for i in range(N):
    for vv, nd in enumerate(node_of_visit[i]):
        for k in (1, 2, 3):
            if rng.random() < 0.1 and vv > 0:
                continue
            sk = lat[i][nd - 1, k - 1]
            lin = T["a"][k - 1] + T["b"][k - 1] * sk + (T["lambda_ledd"] * ledd[i][vv] if k == 1 else 0.0)
            hh = lg(lin)
            mu = L[k - 1] + (U[k - 1] - L[k - 1]) * ((1 - hh) if k == 2 else hh)
            yv = float(np.clip(np.round(mu + T["sigma_obs"][k - 1] * rng.normal()), L[k - 1], U[k - 1]))
            OBS.append((i, vv, nd, k, yv, float(ledd[i][vv] if k == 1 else 0.0), vis_days[i][vv] / 365.25))
OBS = pd.DataFrame(OBS, columns=["i", "v", "node", "k", "y", "ledd", "t"])

COMMON = {"N": N, "P": P, "n_steps": n_steps, "K": K, "step_start": step_start, "h": h, "dmat": dmat.tolist(),
          "zmat": zmat.tolist(), "Lk": L.tolist(), "Uk": U.tolist(), "mu_r_prior_mean": -2.6, "mu_r_prior_sd": 0.6,
          "a_prior_mean": [-2.0, -2.2, -1.8], "a_prior_sd": 0.75, "prior_only": 0, "grainsize": 1,
          "censored": [0, 1, 0], "state_dependent_sigma": 0, "sigma_xbar": [0.5, 0.5, 0.5], "ledd_in_mu_U": 1}


def block(sel):
    sel = sel.sort_values(["i", "node", "k"], kind="mergesort")
    os_, oc = [], []
    for i in range(N):
        g = sel[sel["i"] == i]
        os_.append(int((sel["i"] < i).sum()))
        oc.append(len(g))
    d = dict(COMMON)
    d.update(n_obs=len(sel), obs_start=os_, obs_count=oc, obs_node=sel["node"].astype(int).tolist(),
             obs_k=sel["k"].astype(int).tolist(), y=sel["y"].tolist(), obs_ledd=sel["ledd"].tolist())
    return d, sel


names = (["lp__"] + ["mu_r.%d" % j for j in (1, 2, 3)] + ["Gamma.%d.%d" % (j, l) for l in (1, 2, 3) for j in (1, 2, 3)]
         + ["Amat.%d.%d" % (j, p) for p in range(1, P + 1) for j in (1, 2, 3)]
         + ["c_MM", "c_CM", "c_CC", "c_CN", "c_NM", "c_NN"]
         + ["%s.%d" % (v, j) for v in ("sigma_r", "sigma_xi", "a", "b", "sigma_obs", "kappa") for j in (1, 2, 3)]
         + ["lambda_ledd"] + ["s0.%d.%d" % (j, i) for i in range(1, N + 1) for j in (1, 2, 3)]
         + ["b_raw.%d.%d" % (j, i) for i in range(1, N + 1) for j in (1, 2, 3)]
         + ["eps.%d.%d" % (j, n) for n in range(1, n_steps + 1) for j in (1, 2, 3)]
         + ["C.%d.%d" % (j, l) for l in (1, 2, 3) for j in (1, 2, 3)]
         + ["bmat.%d.%d" % (j, i) for i in range(1, N + 1) for j in (1, 2, 3)])

for f in (1, 2, 3, 4, 5):
    root = HOLD / ("fold_%02d_ho" % f)
    (root / "score").mkdir(parents=True, exist_ok=True)
    test = set(np.where(fold == f)[0])
    anchor_v = {}
    for i in test:
        days = vis_days[i]
        anchor_v[i] = int(np.max(np.where(days / 365.25 <= 2.0)[0]))
    istest = OBS["i"].isin(test)
    post = istest & (OBS.apply(lambda r: r["v"] > anchor_v.get(int(r["i"]), 10 ** 6), axis=1))
    fitd, _ = block(OBS[~post])
    # ensure each test participant has an observation at the anchor visit
    tgd, tsel = block(OBS[post])
    meta = tsel.copy()
    anc_t = {i: vis_days[i][anchor_v[i]] / 365.25 for i in test}
    fitobs = OBS[~post & istest].groupby("i")["t"].max()
    meta["horizon"] = [t - fitobs[i] for i, t in zip(meta["i"], meta["t"])]
    meta["cohort"] = cohort[meta["i"].to_numpy()]
    meta["sex"] = sex[meta["i"].to_numpy()]
    meta[["i", "k", "t", "y", "horizon", "cohort", "sex"]].to_csv(root / "targets_meta.csv", index=False)
    (root / "stan_data_fit.json").write_text(json.dumps(fitd))
    (root / "stan_data_targets.json").write_text(json.dumps(tgd))
    (root / "fit_record_cv.json").write_text(json.dumps({"converged": f in (1, 3, 4)}))
    (root / "data_record.json").write_text(json.dumps({"fit_data_sha256": "x", "target_data_sha256": "y"}))
    # chains: draws around the truth; 8 x 1,500 for the primary folds; the stored 400 = every 30th draw per chain
    crng = np.random.default_rng(900 + f)

    def draw_line():
        jit = lambda v, s: v + s * crng.standard_normal(np.shape(v))
        mu_r = jit(T["mu_r"], 0.05); G = jit(T["Gamma"], 0.02); A = jit(T["Amat"], 0.02)
        cc = jit(T["c"], 0.01); sr = np.abs(jit(T["sigma_r"], 0.02)); sx = np.abs(jit(T["sigma_xi"], 0.03))
        a = jit(T["a"], 0.03); b = np.abs(jit(T["b"], 0.02)); so = np.abs(jit(T["sigma_obs"], 0.1))
        ka = jit(T["kappa"], 0.05); lam = jit(T["lambda_ledd"], 0.02)
        ss0 = jit(s0, 0.15); br = jit(b_raw, 0.2); ep = jit(eps_true, 0.5)
        Cm = Cmat(cc); bm = sr[:, None] * br
        v = np.concatenate([[-100.0], mu_r, G.T.ravel(), A.T.ravel(), cc, sr, sx, a, b, so, ka, [lam],
                            ss0.T.ravel(), br.T.ravel(), ep.T.ravel(), Cm.T.ravel(), bm.T.ravel()])
        return ",".join("%.5g" % x for x in v)
    thin = root / "score" / "thin400.csv"
    with open(thin, "w") as tout:
        tout.write(",".join(names) + "\n")
        if f in (1, 3, 4):
            (root / "chains").mkdir(exist_ok=True)
            for c in range(1, 9):
                with open(root / "chains" / ("fit_%d.csv" % c), "w") as ch:
                    ch.write("# model=mock\n" + ",".join(names) + "\n# Adaptation\n")
                    for dd in range(1500):
                        ln = draw_line()
                        ch.write(ln + "\n")
                        if (dd + 1) % 30 == 0:
                            tout.write(ln + "\n")
                    ch.write("# Elapsed\n")
        else:
            for _ in range(400):
                tout.write(draw_line() + "\n")

gq = M / "bin" / "symphony_ppc_gq"
gq.write_text(r'''#!/usr/bin/env python3
# Mock GQ: a scalar re-implementation of model.stan's latent path and forecast_gq's observation draws.
import sys, json, math
from statistics import NormalDist
import numpy as np
a = sys.argv[1:]
fp = [x.split("=", 1)[1] for x in a if x.startswith("fitted_params=")][0]
fl = [x.split("=", 1)[1] for x in a if x.startswith("file=")]
seed = int([x.split("=", 1)[1] for x in a if x.startswith("seed=")][0])
d = json.load(open(fl[0]))
rng = np.random.default_rng(seed)
ND = NormalDist()
lg = lambda x: 1.0 / (1.0 + math.exp(-x))
sp = lambda z: z + math.log1p(math.exp(-z)) if z > 0 else math.log1p(math.exp(z))
N, K, ss, h = d["N"], d["K"], d["step_start"], d["h"]
os_, oc, on, ok, ol = d["obs_start"], d["obs_count"], d["obs_node"], d["obs_k"], d["obs_ledd"]
Lk, Uk, cen = d["Lk"], d["Uk"], d["censored"]
P = d["P"]
parts = [i for i in range(N) if oc[i] > 0]
with open(fp) as f:
    head = None
    rows = []
    for line in f:
        if line.startswith("#"):
            continue
        if head is None:
            head = line.strip().split(","); continue
        rows.append(line)
col = {n: j for j, n in enumerate(head)}
out = open(fl[1], "w")
out.write("# mock gq\n" + ",".join(["lp__"] + ["y_rep_c.%d" % (q + 1) for q in range(d["n_obs"])]
                                   + ["mu_c.%d" % (q + 1) for q in range(d["n_obs"])]) + "\n")
for line in rows:
    v = line.strip().split(",")
    g = lambda n: float(v[col[n]])
    yr, mus = [0.0] * d["n_obs"], [0.0] * d["n_obs"]
    for i in parts:
        r = [g("mu_r.%d" % j) + sum(g("Gamma.%d.%d" % (j, l)) * d["dmat"][l - 1][i] for l in (1, 2, 3))
             + sum(g("Amat.%d.%d" % (j, p)) * d["zmat"][p - 1][i] for p in range(1, P + 1)) + g("bmat.%d.%d" % (j, i + 1))
             for j in (1, 2, 3)]
        s = [g("s0.%d.%d" % (j, i + 1)) for j in (1, 2, 3)]
        path = [list(s)]
        for kk in range(1, K[i] + 1):
            dt = h[ss[i] + kk - 1]
            x = [lg(z) for z in s]
            new = []
            for j in (1, 2, 3):
                z = r[j - 1] + sum(g("C.%d.%d" % (j, l)) * x[l - 1] for l in (1, 2, 3))
                sx = g("sigma_xi.%d" % j)
                xi = math.exp(-0.5 * dt * sx * sx + math.sqrt(dt) * sx * g("eps.%d.%d" % (j, ss[i] + kk)))
                new.append(s[j - 1] + dt * sp(z) * xi)
            s = new
            path.append(list(s))
        for q in range(os_[i], os_[i] + oc[i]):
            k = ok[q]; sk = path[on[q] - 1][k - 1]
            lin = g("a.%d" % k) + g("b.%d" % k) * sk + (g("lambda_ledd") * ol[q] if (d["ledd_in_mu_U"] == 1 and k == 1) else 0.0)
            hh = lg(lin)
            mu = Lk[k - 1] + (Uk[k - 1] - Lk[k - 1]) * ((1 - hh) if k == 2 else hh)
            sig = g("sigma_obs.%d" % k)
            if d["state_dependent_sigma"] == 1:
                sig *= math.exp(g("kappa.%d" % k) * (lg(sk) - d["sigma_xbar"][k - 1]))
            L, U = Lk[k - 1], Uk[k - 1]
            if cen[k - 1] == 0:
                pl, pu = ND.cdf((L - mu) / sig), ND.cdf((U - mu) / sig)
                if pu - pl < 1e-12:
                    yv = U if mu > U else L
                else:
                    u = rng.uniform(pl, pu)
                    u = min(max(u, 1e-15), 1 - 1e-15)
                    yv = min(max(ND.inv_cdf(u) * sig + mu, L), U)
            else:
                yv = min(max(rng.normal(mu, sig), L), U)
            yr[q], mus[q] = yv, mu
    out.write("0," + ",".join("%.6g" % x for x in yr) + "," + ",".join("%.10g" % x for x in mus) + "\n")
out.close()
''')
gq.chmod(gq.stat().st_mode | stat.S_IEXEC)
# visits.csv (exam state), raw PPMI-style tables
vrows = []
for i in range(N):
    for vv, dd in enumerate(vis_days[i]):
        pdst = (rng.choice(["ON", "OFF", ""]) if cohort[i] != "Prodromal" and vv > 0 else "")
        vrows.append({"patno": patno[i], "t_years": dd / 365.25, "ledd": max(0.0, 300 + 100 * ledd[i][vv]) if cohort[i] != "Prodromal" else 0.0,
                      "pdstate": pdst, "ledd_record_active": 1 if (cohort[i] != "Prodromal" and vv > 0) else 0})
pd.DataFrame(vrows).to_csv(PRE / "visits.csv", index=False)
pdi = np.where(cohort != "Prodromal")[0]
pd.DataFrame({"PATNO": patno[pdi], "EVENT_ID": "SC", "PDDXDT": ["%02d/%d" % (rng.integers(1, 13), 2008 + rng.integers(0, 3)) for _ in pdi]}).to_csv(RAW / "PD_Diagnosis_History_01Jan2026.csv", index=False)
pd.DataFrame({"PATNO": patno, "COHORT": 1, "ENROLL_DATE": ["%02d/%d" % (rng.integers(1, 13), 2011) for _ in patno]}).to_csv(RAW / "Participant_Status_01Jan2026.csv", index=False)
p3 = []
for i in pdi:
    p3.append({"PATNO": patno[i], "EVENT_ID": "BL", "NHY": int(rng.choice([1, 2, 2, 2, 3])), "PDSTATE": ""})
    p3.append({"PATNO": patno[i], "EVENT_ID": "V04", "NHY": 2, "PDSTATE": "ON"})
pd.DataFrame(p3).to_csv(RAW / "MDS-UPDRS_Part_III_01Jan2026.csv", index=False)
import subprocess
for f in (1, 2, 3, 4, 5):
    root = HOLD / ("fold_%02d_ho" % f)
    subprocess.run([str(gq), "generate_quantities", "fitted_params=%s" % (root / "score" / "thin400.csv"), "data",
                    "file=%s" % (root / "stan_data_targets.json"), "output", "file=%s" % (root / "score" / "gq_ho.csv"),
                    "random", "seed=%d" % (77 + f)], check=True)
print("mock tree", M, "N", N, "n_steps", n_steps, "columns", len(names))
