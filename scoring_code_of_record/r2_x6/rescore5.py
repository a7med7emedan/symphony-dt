#!/usr/bin/env python3
"""R2 exploratory job 5, SYMPHONY v2, 2026-12-02. EXPLORATORY (dagger): added after the forecasts were scored.
No Stan fit, no refit, no SBC. The GQ executable of record is the only Stan program that runs (job 1's item_2000).
Imports jobs 1 to 4 (rescore.py, rescore2.py, rescore3.py, rescore4.py) for loading, scoring, bootstrap, release,
exam state and Gate 0, and adds, under PREREG_X6_2026-12-02.md:
  G1   grid of record checked against the substep rule; G2 a NumPy forward simulator of model.stan checked
       against the GQ of record on the current grid
  X6a  forecast grid sensitivity (current, h_max 0.25, h_max 1.0, fixed half-year lattice from the origin)
  X6b  mean 95% width by horizon; X6c coverage and width by tertile of substep length
  X6d  class-wise conformal widening, cross-fitted by fold, for PD motor on medication
  X6e  disease duration and Hoehn and Yahr stage at enrolment, diagnosed PD
Writes only to r1_rescore5/ and /scratch/<jobid>/; never deletes; aggregates only; cells under 10 suppressed."""
import argparse, hashlib, json, math, operator, os, sys, time
sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
import pandas as pd

HOME = Path("/mnt/std-pool/homedirs/ahemedan")
DIRS = {"r1": HOME / "r1_rescore", "r2": HOME / "r1_rescore2", "r3": HOME / "r1_rescore3", "r4": HOME / "r1_rescore4"}
OUT_ROOT = HOME / "r1_rescore5"
REC_SHA = {"rescore.py": "978fc1a298f0445608caac1bf12077479bca4dd3319a5d55f87c87196cc2cba2",
           "rescore2.py": "750f3c2d2a184146555040604eb7848749f6216d482054620108c493074ceacf",
           "rescore3.py": "cec48fe19e3780bdf8e7e332091acc66190757559162f0167d2d60d7ce61c50b",
           "rescore4.py": "d9d00a62245a511c5f2dca98ebf647b57775f76410f03990ebf6be3f0ffa4b8c",
           "rescore_out.json": "431af89884a0d16f6c66d534c038203065ce4de677b698317846619700a34a7c",
           "rescore2_out.json": "31136e0d3cff6ab41966b3cd700b785271d2b926441f2872289f2d757dc99cc2",
           "pooled_scores.json": "195ac89ff751d6800b11ae4bd91100d28d3e02b5c7d5d63c5558be39f2a89025"}
PREREG_NAME = "PREREG_X6_2026-12-02.md"
PREREG_SHA = "fd874ddf4ac85d96cb0887cf5283e47594d8eedf53f53f74ca1dd9afdc9c275c"
LAB = ("EXPLORATORY (dagger): added after the forecasts were scored; R2 job 5 (no Stan fit, no refit, no SBC; the GQ"
       " executable of record on stored draws; a NumPy forward simulator of model.stan for the grid variants);"
       " aggregates only")
SEED_SIM = 20261202
GRIDS = {0: "current grid, posterior innovations (check)", 1: "current grid (h_max 0.5, cut at visits)",
         2: "h_max 0.25, cut at visits", 3: "h_max 1.0, cut at visits", 4: "fixed half-year lattice from the origin"}
HMAX_Q = {1: 8, 2: 16, 3: 4}            # h_max in days = 1461 / q
P1461 = 1461
SNAME = {"UPDRS-III": "MDS-UPDRS-III", "MoCA": "MoCA", "SCOPA-AUT": "SCOPA-AUT"}
WNAME = {"all": "all horizons", "2y": "about 2 years"}
WINDOWS = ("all", "2y")
HBINS = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0)

try:
    from scipy.special import ndtr as _Phi, ndtri as _Phiinv
    NORMAL_IMPL = "scipy.special"
except Exception:                                   # pragma: no cover, used only where scipy is absent
    NORMAL_IMPL = "fallback (erfc series, Acklam with one Halley step)"

    def _Phi(x):
        x = np.asarray(x, float)
        z = np.abs(x) / math.sqrt(2.0)
        t = 1.0 / (1.0 + 0.5 * z)
        r = t * np.exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (
            -0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))))
        return np.where(x >= 0, 1.0 - 0.5 * r, 0.5 * r)

    def _Phiinv(p):
        p = np.clip(np.asarray(p, float), 1e-300, 1 - 1e-16)
        a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02,
             -3.066479806614716e+01, 2.506628277459239e+00]
        b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01,
             -1.328068155288572e+01]
        c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00,
             4.374664141464968e+00, 2.938163982698783e+00]
        d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00]
        q = np.where(p < 0.5, p, 1 - p)
        lo = q < 0.02425
        x = np.empty_like(q)
        r = np.sqrt(-2 * np.log(np.where(lo, q, 0.5)))
        xl = (((((c[0] * r + c[1]) * r + c[2]) * r + c[3]) * r + c[4]) * r + c[5]) / \
             ((((d[0] * r + d[1]) * r + d[2]) * r + d[3]) * r + 1)
        qq = q - 0.5
        rr = qq * qq
        xc = (((((a[0] * rr + a[1]) * rr + a[2]) * rr + a[3]) * rr + a[4]) * rr + a[5]) * qq / \
             (((((b[0] * rr + b[1]) * rr + b[2]) * rr + b[3]) * rr + b[4]) * rr + 1)
        x = np.where(lo, -xl, xc)
        x = np.where(p < 0.5, x, -x)
        e = _Phi(x) - p
        u = e * math.sqrt(2 * math.pi) * np.exp(x * x / 2)
        return x - u / (1 + x * u / 2)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def logistic(x):
    return 1.0 / (1.0 + np.exp(-x))


# ================================================================================================ posterior params
def read_params(thin_csv, P, pids, steps):
    """2,000 rows of the thinned fit CSV, only the columns the forward simulator needs. pids are 1-based participant
    indices, steps 1-based step indices (Stan's eps[j, n])."""
    with open(thin_csv) as f:
        for line in f:
            if not line.startswith("#"):
                header = line.rstrip("\n").split(",")
                break
        col = {n: j for j, n in enumerate(header)}
        names = ["mu_r.%d" % j for j in (1, 2, 3)] + ["Gamma.%d.%d" % (j, l) for j in (1, 2, 3) for l in (1, 2, 3)]
        names += ["Amat.%d.%d" % (j, p) for j in (1, 2, 3) for p in range(1, P + 1)]
        names += ["C.%d.%d" % (j, l) for j in (1, 2, 3) for l in (1, 2, 3)]
        for v in ("sigma_r", "sigma_xi", "a", "b", "sigma_obs", "kappa"):
            names += ["%s.%d" % (v, j) for j in (1, 2, 3)]
        names += ["lambda_ledd"]
        names += ["s0.%d.%d" % (j, i) for i in pids for j in (1, 2, 3)]
        names += ["bmat.%d.%d" % (j, i) for i in pids for j in (1, 2, 3)]
        names += ["eps.%d.%d" % (j, n) for n in steps for j in (1, 2, 3)]
        miss = [n for n in names if n not in col]
        if miss:
            raise RuntimeError("thinned fit CSV lacks %d needed columns, e.g. %s" % (len(miss), miss[0].split(".")[0]))
        get = operator.itemgetter(*[col[n] for n in names])
        rows = []
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            rows.append(np.array(get(line.rstrip("\n").split(",")), dtype=float))
    X = np.vstack(rows)
    pos = {n: j for j, n in enumerate(names)}
    g = lambda n: X[:, pos[n]]
    par = {"mu_r": np.stack([g("mu_r.%d" % j) for j in (1, 2, 3)], 1),
           "Gamma": np.stack([np.stack([g("Gamma.%d.%d" % (j, l)) for l in (1, 2, 3)], 1) for j in (1, 2, 3)], 1),
           "Amat": (np.stack([np.stack([g("Amat.%d.%d" % (j, p)) for p in range(1, P + 1)], 1) for j in (1, 2, 3)], 1)
                    if P > 0 else np.zeros((X.shape[0], 3, 0))),
           "C": np.stack([np.stack([g("C.%d.%d" % (j, l)) for l in (1, 2, 3)], 1) for j in (1, 2, 3)], 1),
           "lambda_ledd": g("lambda_ledd")}
    for v in ("sigma_r", "sigma_xi", "a", "b", "sigma_obs", "kappa"):
        par[v] = np.stack([g("%s.%d" % (v, j)) for j in (1, 2, 3)], 1)
    par["s0"] = {i: np.stack([g("s0.%d.%d" % (j, i)) for j in (1, 2, 3)], 1) for i in pids}
    par["bmat"] = {i: np.stack([g("bmat.%d.%d" % (j, i)) for j in (1, 2, 3)], 1) for i in pids}
    par["eps"] = {n: np.stack([g("eps.%d.%d" % (j, n)) for j in (1, 2, 3)], 1) for n in steps}
    par["D"] = X.shape[0]
    return par


# ================================================================================================ forward simulator
def step(s, r, C, sxi, dt, e):
    """One transition of model.stan: s + dt * softplus(r + C x) * exp(-dt sxi^2 / 2 + sqrt(dt) sxi eps)."""
    x = logistic(s)
    z = r + np.einsum("djl,dl->dj", C, x)
    drive = np.logaddexp(0.0, z)
    xi = np.exp(-0.5 * dt * sxi * sxi + math.sqrt(dt) * sxi * e)
    return s + dt * drive * xi


def obs_loc_scale(sk, k, ledd, par, dat):
    lin = par["a"][:, k - 1] + par["b"][:, k - 1] * sk
    if int(dat["ledd_in_mu_U"]) == 1 and k == 1:
        lin = lin + par["lambda_ledd"] * ledd
    h = logistic(lin)
    L, U = float(dat["Lk"][k - 1]), float(dat["Uk"][k - 1])
    mu = L + (U - L) * ((1.0 - h) if k == 2 else h)
    sig = par["sigma_obs"][:, k - 1]
    if int(dat["state_dependent_sigma"]) == 1:
        sig = sig * np.exp(par["kappa"][:, k - 1] * (logistic(sk) - float(dat["sigma_xbar"][k - 1])))
    return mu, sig, L, U


def obs_draw(mu, sig, L, U, censored, rng):
    if int(censored) == 0:
        pl, pu = _Phi((L - mu) / sig), _Phi((U - mu) / sig)
        u = rng.uniform(size=mu.size)
        x = mu + sig * _Phiinv(pl + u * (pu - pl))
        x = np.where(pu - pl < 1e-12, np.where(mu > U, U, L), x)
        return np.clip(x, L, U)
    return np.clip(mu + sig * rng.standard_normal(mu.size), L, U)


def n_sub(interval_years, q):
    days = int(round(interval_years * 365.25))
    return (q * days + P1461 - 1) // P1461 if days > 0 else 0


class Fold:
    """Grid, anchor and targets of one fold, from the data of record (fit and target Stan data)."""

    def __init__(self, R, fo, f):
        root = fo["root"]
        self.fit = json.loads((root / "stan_data_fit.json").read_text())
        self.tgt = json.loads((root / "stan_data_targets.json").read_text())
        self.df = fo["df"]
        self.f = f
        self.anchor = fo["anchor"]
        if not np.array_equal(self.df["q"].to_numpy(int), np.arange(len(self.df))):
            raise RuntimeError("target rows are not in target-data order")
        same = all(np.array_equal(np.asarray(self.fit[k], float), np.asarray(self.tgt[k], float))
                   for k in ("K", "step_start", "h"))
        self.same_grid = bool(same)
        t = self.tgt
        self.P = int(t.get("P", np.asarray(t["zmat"]).shape[0] if len(np.asarray(t["zmat"]).shape) == 2 else 0))
        self.dmat = np.asarray(t["dmat"], float).reshape(3, -1)
        self.zmat = np.asarray(t["zmat"], float).reshape(self.P, -1) if self.P > 0 else np.zeros((0, int(t["N"])))
        self.h = np.asarray(t["h"], float)
        self.K = np.asarray(t["K"], int)
        self.ss = np.asarray(t["step_start"], int)
        self.os_, self.oc = np.asarray(t["obs_start"], int), np.asarray(t["obs_count"], int)
        self.on, self.ok = np.asarray(t["obs_node"], int), np.asarray(t["obs_k"], int)
        self.oledd = np.asarray(t.get("obs_ledd", np.zeros(len(self.on))), float)
        fit = self.fit
        self.fos, self.foc = np.asarray(fit["obs_start"], int), np.asarray(fit["obs_count"], int)
        self.fon = np.asarray(fit["obs_node"], int)
        self.parts = sorted(set(int(i) for i in self.df["i"]))
        if not np.array_equal(self.ok[:len(self.df)], self.df["k"].to_numpy(int)) or len(self.ok) != len(self.df):
            raise RuntimeError("target data and target rows disagree on the score")
        self.targets = {}                      # i -> list of (q, k, node)
        for i in self.parts:
            a, c = self.os_[i], self.oc[i]
            self.targets[i] = [(q, int(self.ok[q]), int(self.on[q])) for q in range(a, a + c)]

    def times(self, i):
        s, k = self.ss[i], self.K[i]
        return np.concatenate([[0.0], np.cumsum(self.h[s:s + k])])

    def anchor_node(self, i):
        a, c = self.fos[i], self.foc[i]
        return int(self.fon[a:a + c].max())

    def steps_needed(self):
        return sorted(set(int(self.ss[i]) + kk for i in self.parts for kk in range(1, int(self.K[i]) + 1)))


def g1_grid(R, F):
    """Grid of record: targets on nodes, and the D39 rule between consecutive target cut points after the origin."""
    off, match, n = 0, 0, 0
    nsub = np.full(len(F.df), np.nan)
    anchor_dev = 0.0
    for i in F.parts:
        tt = F.times(i)
        a = F.anchor_node(i)
        anchor_dev = max(anchor_dev, abs(tt[a - 1] - float(F.anchor.get(i, np.nan))))
        nodes = sorted(set(nd for _, _, nd in F.targets[i]))
        ok = True
        prev = a
        for nd in nodes:
            if nd <= a or nd > len(tt):
                ok = False
                off += 1
                continue
            hh = F.h[F.ss[i] + prev - 1: F.ss[i] + nd - 1]
            L = float(tt[nd - 1] - tt[prev - 1])
            if hh.size != n_sub(L, HMAX_Q[1]) or (hh.size and np.max(np.abs(hh - hh[0])) > 1e-9):
                ok = False
            prev = nd
        for q, k, nd in F.targets[i]:
            if nd > a:
                nsub[q] = nd - a
        match += int(ok)
        n += 1
    for q in range(len(F.df)):
        tq = F.times(int(F.df.at[q, "i"]))[F.on[q] - 1]
        if abs(tq - float(F.df.at[q, "t"])) > 1e-6:
            off += 1
    return {"participants": n, "participants_matching_rule": match, "targets_off_node": off,
            "anchor_max_abs_diff": anchor_dev}, nsub


def simulate(F, par, grid, rng, need_mu=False):
    """Draws (D x n_tgt) for one grid. grid 0 uses the posterior innovations after the origin; 1 to 3 cut at the target
    visits with h_max 0.5, 0.25, 1.0; 4 is the fixed half-year lattice from the origin."""
    D = par["D"]
    Y = np.empty((D, len(F.df)))
    MU = np.empty((D, len(F.df))) if need_mu else None
    C, sxi = par["C"], par["sigma_xi"]
    cens = F.tgt["censored"]
    for i in F.parts:
        pid = i + 1
        r = par["mu_r"] + np.einsum("djl,l->dj", par["Gamma"], F.dmat[:, i]) + \
            (np.einsum("djp,p->dj", par["Amat"], F.zmat[:, i]) if F.P > 0 else 0.0) + par["bmat"][pid]
        s = par["s0"][pid].copy()
        a = F.anchor_node(i)
        base = int(F.ss[i])
        for kk in range(1, a):
            s = step(s, r, C, sxi, float(F.h[base + kk - 1]), par["eps"][base + kk])
        tt = F.times(i)
        t0 = tt[a - 1]
        tg = sorted(F.targets[i], key=lambda z: z[2])
        state = {}
        if grid == 0:
            cur = s
            for kk in range(a, int(F.K[i]) + 1):
                cur = step(cur, r, C, sxi, float(F.h[base + kk - 1]), par["eps"][base + kk])
                state[kk + 1] = cur
        elif grid in (1, 2, 3):
            cur, prev = s, t0
            for nd in sorted(set(z[2] for z in tg)):
                L = float(tt[nd - 1] - prev)
                m = n_sub(L, HMAX_Q[grid])
                for _ in range(m):
                    cur = step(cur, r, C, sxi, L / m, rng.standard_normal((D, 3)))
                state[nd] = cur
                prev = tt[nd - 1]
        else:
            tmax = max(tt[z[2] - 1] for z in tg)
            M = int(math.floor((tmax - t0) / 0.5 + 1e-9))
            lat = [s]
            for _ in range(M):
                lat.append(step(lat[-1], r, C, sxi, 0.5, rng.standard_normal((D, 3))))
            for nd in sorted(set(z[2] for z in tg)):
                T = tt[nd - 1]
                m = int(math.floor((T - t0) / 0.5 + 1e-9))
                rest = T - (t0 + 0.5 * m)
                state[nd] = lat[m] if rest <= 1e-9 else step(lat[m], r, C, sxi, rest, rng.standard_normal((D, 3)))
        for q, k, nd in tg:
            sk = state[nd][:, k - 1]
            mu, sig, L, U = obs_loc_scale(sk, k, float(F.oledd[q]), par, F.tgt)
            Y[:, q] = obs_draw(mu, sig, L, U, cens[k - 1], rng)
            if need_mu:
                MU[:, q] = mu
    return Y, MU


def read_gq_cols(path, prefix, n):
    with open(path) as f:
        for line in f:
            if not line.startswith("#"):
                head = line.rstrip("\n").split(",")
                break
        idx = [j for j, c in enumerate(head) if c.startswith(prefix + ".")]
        if len(idx) != n:
            return None
        get = operator.itemgetter(*idx)
        rows = [np.array(get(l.rstrip("\n").split(",")), float) for l in f if l.strip() and not l.startswith("#")]
    return np.vstack(rows)


def per_target(R, Y, y):
    qs = np.quantile(Y, [0.025, 0.25, 0.75, 0.975], axis=0)
    return {"c95": ((qs[0] <= y) & (y <= qs[3])).astype(float), "c50": ((qs[1] <= y) & (y <= qs[2])).astype(float),
            "w95": qs[3] - qs[0], "fcrps": R.crps_vec(Y, y, True)}


# ================================================================================================ items
def joint(c, lo, d, dhi):
    if lo >= 0.90 and dhi < 0:
        return "released"
    if c >= 0.90 and d < 0:
        return "released with caution"
    return "withheld"


def class_rows(R, pool, pre):
    out = {}
    for k, name in R.ENDPOINTS.items():
        for cname in ("PD", "Prodromal"):
            for w in WINDOWS:
                key = "%s|%s|%s" % (name, cname, w)
                s = R.pick(pool.df, k, R.COHORTS[cname], w).copy()
                sd = R.pick(pool.df, k, R.COHORTS[cname], w, True).copy()
                if R.npart(s) < R.MIN_PART or R.npart(sd) < R.MIN_PART:
                    out[key] = R.SUPP
                    continue
                est, bs = pool.raw(s, pre + "_c95")
                lo, hi = np.nanquantile(bs, [0.025, 0.975])
                sd["_d"] = sd[pre + "_fcrps"] - sd["lo_fcrps"]
                d, dbs = pool.raw(sd, "_d")
                dlo, dhi = np.nanquantile(dbs, [0.025, 0.975])
                out[key] = {"n_targets": len(s), "n_part": R.npart(s), "c95": [R.r4(est), R.r4(lo), R.r4(hi)],
                            "w95": pool.boot(s, pre + "_w95"), "c50": pool.boot(s, pre + "_c50"),
                            "D": [R.r4(d), R.r4(dlo), R.r4(dhi)], "verdict": R.verdict(est, lo),
                            "joint_verdict": joint(est, lo, d, dhi)}
    return out


def item_x6b(R, pool):
    out = {"note": "GQ of record, 2,000 draws, current grid; horizon windows centre +/- 0.25 y; all cohorts", "rows": {}}
    for k, name in R.ENDPOINTS.items():
        for c in HBINS:
            s = pool.df[(pool.df["k"] == k) & (pool.df["h"] >= c - 0.25) & (pool.df["h"] <= c + 0.25)]
            key = "%s|%.1f" % (name, c)
            out["rows"][key] = R.SUPP if R.npart(s) < R.MIN_PART else {
                "n_targets": len(s), "n_part": R.npart(s), "w95": pool.boot(s, "t2_w95"), "c95": pool.boot(s, "t2_c95")}
    return out


def item_x6c(R, pool):
    out = {"note": "mean substep length per target = horizon / number of substeps from the origin, grid of record;"
                   " tertiles within score, cohorts pooled; GQ of record, 2,000 draws", "rows": {}}
    for k, name in R.ENDPOINTS.items():
        s = pool.df[(pool.df["k"] == k) & pool.df["msub"].notna()].copy()
        c1, c2 = np.quantile(s["msub"], [1 / 3, 2 / 3])
        s["tert"] = np.where(s["msub"] <= c1, 1, np.where(s["msub"] <= c2, 2, 3))
        for t in (1, 2, 3):
            ss = s[s["tert"] == t]
            key = "%s|T%d" % (name, t)
            out["rows"][key] = R.SUPP if R.npart(ss) < R.MIN_PART else {
                "n_targets": len(ss), "n_part": R.npart(ss), "msub_range": [R.r4(ss["msub"].min()), R.r4(ss["msub"].max())],
                "c95": pool.boot(ss, "t2_c95"), "w95": pool.boot(ss, "t2_w95")}
        out["rows"]["%s|cuts" % name] = [R.r4(c1), R.r4(c2)]
    return out


def item_x6d(R, R2, cfg, ctx, pool, folds, r2out):
    lab, tcol = R2.exam_state_labels(R, cfg, ctx)
    df = pool.df
    m = (df["k"] == 1) & (df["cohort"] == R.PD)
    st = np.array([None] * len(df), dtype=object)
    st[m.to_numpy()] = [R2.state_at(lab, int(i), float(t)) for i, t in zip(df.loc[m, "i"], df.loc[m, "t"])]
    df["xstate"] = st
    q025, q975 = np.full(len(df), np.nan), np.full(len(df), np.nan)
    for f in R.PRIMARY:
        fo = folds[f]
        qs = np.quantile(fo["draws"], [0.025, 0.975], axis=0)
        idx = np.where(df["fold"].to_numpy() == f)[0]
        qq = df["q"].to_numpy(int)[idx]
        q025[idx], q975[idx] = qs[0][qq], qs[1][qq]
    y = df["y"].to_numpy(float)
    df["w400"] = q975 - q025
    chk = np.where(m, ((q025 <= y) & (y <= q975)).astype(float), np.nan)
    gate_dev = float(np.nanmax(np.abs(chk[m.to_numpy()] - df.loc[m, "tw_c95"].to_numpy(float))))
    on = m & (df["xstate"] == "ON")
    ref = None
    for v in r2out["pools"]["primary_folds_1_3_4"].values():
        if isinstance(v, dict) and isinstance(v.get("cells"), dict) and "PD|ON" in v["cells"]:
            ref = v["cells"]["PD|ON"]
            break
    mine = pool.boot(df[on], "tw_c95")
    gate = {"stored_draw_quantiles_reproduce_tw_c95_max_abs_diff": gate_dev,
            "PD_ON_twin_c95_reproduced": mine, "PD_ON_twin_c95_of_record": (ref or {}).get("twin", {}).get("c95"),
            "pass": bool(ref is not None and gate_dev == 0.0 and mine == ref["twin"]["c95"] and
                         len(df[on]) == ref.get("n_targets"))}
    out = {"note": "stored 400 draws of record; E = max(q025 - y, y - q975); Q = ceil((n + 1) 0.95)-th smallest E of the"
                   " calibration targets in the other two primary folds; interval [q025 - Q, q975 + Q]; A calibrates on"
                   " all PD motor targets, B on PD motor targets on medication only; exam state as job 2", "gate": gate,
           "Q_per_fold": {}, "rows": {}}
    if not gate["pass"]:
        out["stop"] = "gate failed: the on-medication cell of record was not reproduced"
        return out
    E = np.maximum(q025 - y, y - q975)
    for var, calm in (("A", m), ("B", on)):
        cov, wid = np.full(len(df), np.nan), np.full(len(df), np.nan)
        out["Q_per_fold"][var] = {}
        for f in R.PRIMARY:
            cal = calm & (df["fold"] != f)
            e = np.sort(E[cal.to_numpy()])
            n = e.size
            j = int(math.ceil((n + 1) * 0.95))
            Q = float(e[j - 1]) if j <= n else float("inf")
            out["Q_per_fold"][var]["fold_%d" % f] = {"Q": R.r4(Q), "n_cal": int(n)}
            tgt = (calm if var == "B" else m) & (df["fold"] == f)
            ix = tgt.to_numpy()
            cov[ix] = ((q025[ix] - Q <= y[ix]) & (y[ix] <= q975[ix] + Q)).astype(float)
            wid[ix] = (q975[ix] - q025[ix]) + 2 * Q
        df["cf%s_c95" % var], df["cf%s_w95" % var] = cov, wid
    for lab_, sel in (("ON", on), ("OFF", m & (df["xstate"] == "OFF")), ("all PD motor", m)):
        s = df[sel]
        if R.npart(s) < R.MIN_PART:
            out["rows"][lab_] = R.SUPP
            continue
        r = {"n_targets": len(s), "n_part": R.npart(s), "before": {"c95": pool.boot(s, "tw_c95"), "w95": pool.boot(s, "w400")},
             "A": {"c95": pool.boot(s, "cfA_c95"), "w95": pool.boot(s, "cfA_w95")}}
        if lab_ == "ON":
            r["B"] = {"c95": pool.boot(s, "cfB_c95"), "w95": pool.boot(s, "cfB_w95")}
        out["rows"][lab_] = r
    return out


def _walk(root, depth, skip):
    out = []
    try:
        for p in root.iterdir():
            if p.is_dir():
                if p.name in skip or p.name.startswith("."):
                    continue
                if depth > 0:
                    out += _walk(p, depth - 1, skip)
            elif p.suffix.lower() == ".csv":
                out.append(p)
    except (PermissionError, OSError):
        pass
    return out


def _my(v):
    """PPMI month-year dates (MM/YYYY), also YYYY-MM(-DD), to decimal years at mid month."""
    v = str(v).strip()
    try:
        if "/" in v:
            m, y = v.split("/")[:2]
            return int(y) + (int(m) - 0.5) / 12.0
        if "-" in v:
            y, m = v.split("-")[:2]
            return int(y) + (int(m) - 0.5) / 12.0
    except ValueError:
        return np.nan
    return np.nan


def item_x6e(R, cfg, ctx):
    base = pd.read_csv(ctx.pre / "baseline.csv")
    cl = {c.lower(): c for c in base.columns}
    pdp = set(base.loc[base[cl.get("cohort", "cohort")] == R.PD, cl.get("patno", "patno")].astype(int))
    out = {"note": "analysis-set participants of the Parkinson's disease cohort (baseline.csv); duration = enrolment"
                   " minus diagnosis (month-year dates at mid month); Hoehn and Yahr = NHY of MDS-UPDRS Part III at BL"
                   " (SC if BL absent), OFF or untreated preferred, 101 missing", "n_pd": len(pdp)}
    cand = [c for c in base.columns if any(s in c.lower() for s in ("dur", "pddx", "diag", "dx_", "nhy", "hoehn", "enrol"))]
    out["baseline_csv_candidate_columns"] = cand
    roots = set()
    sys.path.insert(0, str(cfg.repo / "src"))
    try:
        import paths as PATHS
        for v in vars(PATHS).values():
            if isinstance(v, (str, Path)):
                p = Path(v)
                p = p if p.is_absolute() else cfg.repo / p
                if p.is_dir():
                    roots.add(p)
    except Exception:
        pass
    for extra in (cfg.repo / "data", HOME / "ppmi", HOME / "PPMI", HOME / "data"):
        if extra.is_dir():
            roots.add(extra)
    files = []
    for r in sorted(roots):
        files += _walk(r, 4, {"03_inference", "_real_fits", "chains", "chains_ext", ".git", "_model_validation",
                              "b_sbc", "scratch"})
    files = sorted(set(files))

    def find(*keys):
        hits = [p for p in files if all(k.lower() in p.name.lower() for k in keys)]
        return max(hits, key=lambda p: p.stat().st_mtime) if hits else None
    fdx = find("diagnosis", "history") or find("pd_diagnosis")
    fst = find("participant_status")
    fp3 = find("part_iii") or find("part iii") or find("updrs3")
    out["files_found"] = {"diagnosis_history": fdx.name if fdx else None, "participant_status": fst.name if fst else None,
                          "updrs_part_iii": fp3.name if fp3 else None}
    out["search_roots"] = sorted(p.name for p in roots)
    if fdx and fst:
        dx = pd.read_csv(fdx, dtype=str)
        stt = pd.read_csv(fst, dtype=str)
        dcol = next((c for c in dx.columns if c.upper() in ("PDDXDT", "PDDXDT_DATE")), None)
        ecol = next((c for c in stt.columns if c.upper() in ("ENROLL_DATE", "ENROLLDT", "ENROLL_DT")), None)
        out["diagnosis_columns_used"], out["enrolment_column_used"] = dcol, ecol
        if dcol and ecol:
            dx["dxy"] = dx[dcol].map(_my)
            stt["eny"] = stt[ecol].map(_my)
            dxy = dx.dropna(subset=["dxy"]).assign(P=lambda z: z["PATNO"].astype(int)).groupby("P")["dxy"].min()
            eny = stt.dropna(subset=["eny"]).assign(P=lambda z: z["PATNO"].astype(int)).groupby("P")["eny"].min()
            dur = (eny - dxy).dropna()
            dur = dur[dur.index.isin(pdp)]
            out["duration_years"] = {"n_with_both_dates": int(dur.size), "median": round(float(dur.median()), 2),
                                     "q1": round(float(dur.quantile(0.25)), 2), "q3": round(float(dur.quantile(0.75)), 2),
                                     "n_negative": R.cnt(int((dur < 0).sum()))} if dur.size >= R.MIN_PART else R.SUPP
    if fp3:
        p3 = pd.read_csv(fp3, dtype=str)
        need = {"PATNO", "EVENT_ID", "NHY"}
        if need <= set(c.upper() for c in p3.columns):
            p3.columns = [c.upper() for c in p3.columns]
            p3 = p3[p3["PATNO"].astype(str).str.isdigit()]
            p3["P"] = p3["PATNO"].astype(int)
            p3 = p3[p3["P"].isin(pdp)]
            p3["nhy"] = pd.to_numeric(p3["NHY"], errors="coerce")
            p3.loc[p3["nhy"] >= 100, "nhy"] = np.nan
            p3["pref"] = 1
            if "PDSTATE" in p3.columns:
                p3["pref"] = np.where(p3["PDSTATE"].fillna("").str.upper().isin(["OFF", ""]), 0, 1)
            rows = {}
            for ev in ("BL", "SC"):
                g = p3[(p3["EVENT_ID"] == ev) & p3["nhy"].notna()].sort_values(["P", "pref"], kind="mergesort")
                for p, gg in g.groupby("P"):
                    rows.setdefault(p, float(gg["nhy"].iloc[0]))
            ser = pd.Series(rows)
            counts = {str(int(st)) if float(st).is_integer() else str(st): int((ser == st).sum())
                      for st in sorted(ser.unique())}
            out["hoehn_yahr"] = {"n_with_stage": R.cnt(int(ser.size)),
                                 "n_missing": R.cnt(len(pdp) - int(ser.size)),
                                 "counts": {k: (v if v >= R.MIN_PART else "<10") for k, v in counts.items()}}
        else:
            out["hoehn_yahr"] = "UNAVAILABLE: Part III file lacks PATNO, EVENT_ID or NHY"
    if "duration_years" not in out and "hoehn_yahr" not in out:
        out["unavailable"] = "no raw table found; see files_found and baseline_csv_candidate_columns"
    return out


# ================================================================================================ report
def F(v, nd=4):
    return ("%%.%df" % nd) % v if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v)


def ci(c, nd=4):
    if not isinstance(c, list):
        return str(c)
    return "%s [%s, %s]" % (F(c[0], nd), F(c[1], nd), F(c[2], nd))


def report(doc, mg, sha5):
    L = ["# X6: grid sensitivity, widths, conformal widening, PD baseline (R2 exploratory job 5)", "",
         "Label: %s." % LAB, "", "Job id: %s. Status: %s. Seconds: %s. Mock: %s." % (doc["job_id"], doc["status"],
                                                                                    doc.get("seconds"), doc["mock"]),
         "Script rescore5.py sha256 `%s`. Bootstrap seed 20261021 (B = 1,000); GQ seed 20261021; simulator seed %d"
         " + grid + 100 x fold. Normal functions: %s." % (sha5, SEED_SIM, NORMAL_IMPL),
         "Python %s, numpy %s, pandas %s." % (doc["python"], doc["numpy"], doc["pandas"]), "", "## Inputs (sha256)", "",
         "| input | sha256 |", "|---|---|"]
    L += ["| `%s` | `%s` |" % kv for kv in doc["input_sha256"].items()]
    g0 = mg.get("G0_reproduction") or {"rows": [], "pass": False}
    L += ["", "## Gate 0 (job 4's Gate 0, rerun)", "", "| | check | value of record | reproduced |", "|---|---|---|---|"]
    L += ["| %s | %s | %s | %s |" % ("PASS" if r["pass"] else "FAIL", r["check"], r["value_of_record"], r["reproduced"])
          for r in g0["rows"]]
    L += ["", "Gate 0: **%s**." % ("PASS" if g0["pass"] else "FAIL"), ""]
    g12 = mg.get("G1_G2_grid_and_simulator")
    if g12:
        L += ["## G1 grid of record and G2 simulator (questions 1 and 6)", "", "```", json.dumps(g12, indent=1), "```", ""]
    x6a = mg.get("X6a_grid_sensitivity")
    if x6a:
        L += ["## X6a. Forecast grid sensitivity (questions 3, 4, 5; question 6 in the reference rows)", "",
              "| grid | score | cohort | window | targets | participants | C95 [lo, hi] | mean 95% width | C50 |"
              " D fair vs LOCF [lo, hi] | coverage verdict | joint verdict |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for g in ("ref", "1", "2", "3", "4", "0"):
            rows = x6a["grids"].get(g)
            if not rows:
                continue
            gname = "GQ of record, 2,000 draws" if g == "ref" else GRIDS[int(g)]
            for key in ["%s|%s|%s" % (s, c, w) for s in ("UPDRS-III", "MoCA", "SCOPA-AUT") for c in ("PD", "Prodromal")
                        for w in WINDOWS]:
                r = rows.get(key, {"suppressed": True})
                sc, coh, w = key.split("|")
                if r.get("suppressed"):
                    L.append("| %s | %s | %s | %s | suppressed | | | | | | | |" % (gname, SNAME[sc], coh, WNAME[w]))
                    continue
                L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                    gname, SNAME[sc], coh, WNAME[w], r["n_targets"], r["n_part"], ci(r["c95"]), F(r["w95"][0], 2),
                    F(r["c50"][0]), ci(r["D"]), r["verdict"], r["joint_verdict"]))
        L.append("")
    for nm, title in (("X6b_width_by_horizon", "X6b. Mean 95% width by horizon (question 7)"),
                      ("X6c_substep_tertiles", "X6c. Coverage and width by tertile of substep length (question 8)")):
        x = mg.get(nm)
        if not x:
            continue
        L += ["## " + title, "", x["note"] + ".", "", "| row | targets | participants | extra | C95 [lo, hi] | mean 95% width [lo, hi] |",
              "|---|---|---|---|---|---|"]
        for key, r in x["rows"].items():
            if isinstance(r, list):
                L.append("| %s | | | tertile cut points %s | | |" % (key, r))
            elif r.get("suppressed"):
                L.append("| %s | suppressed | | | | |" % key)
            else:
                L.append("| %s | %s | %s | %s | %s | %s |" % (key, r["n_targets"], r["n_part"],
                                                         ("substep %s to %s y" % tuple(r["msub_range"])) if "msub_range" in r else "",
                                                         ci(r["c95"]), ci(r["w95"], 2)))
        L.append("")
    x = mg.get("X6d_conformal_pd_motor")
    if x:
        L += ["## X6d. Conformal widening, PD motor on medication (question 14)", "", x["note"] + ".", "",
              "Gate: %s." % json.dumps(x["gate"]), "", "Q per held-out fold: %s." % json.dumps(x["Q_per_fold"]), ""]
        if "stop" in x:
            L.append("STOPPED: %s." % x["stop"])
        else:
            L += ["| targets | n | participants | before C95 [lo, hi] | before width | A C95 [lo, hi] | A width |"
                  " B C95 [lo, hi] | B width |", "|---|---|---|---|---|---|---|---|---|"]
            for k, r in x["rows"].items():
                if r.get("suppressed"):
                    L.append("| %s | suppressed | | | | | | | |" % k)
                    continue
                b = r.get("B", {"c95": "-", "w95": "-"})
                L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                    k, r["n_targets"], r["n_part"], ci(r["before"]["c95"]), ci(r["before"]["w95"], 2), ci(r["A"]["c95"]),
                    ci(r["A"]["w95"], 2), ci(b["c95"]), ci(b["w95"], 2)))
        L.append("")
    x = mg.get("X6e_pd_baseline")
    if x:
        L += ["## X6e. Diagnosed Parkinson's disease at enrolment (question 9)", "", "```", json.dumps(x, indent=1), "```", ""]
    return "\n".join(L) + "\n"


DEV = """# Deviations (R2 exploratory job 5)

1. The mock run was done in the manuscript chat's workspace, on a synthetic tree with no PPMI data. Jobs 1 and 2 were
   run on the same mock to make the reference outputs, and a mock GQ written independently of the simulator was used.
   The mock was not rerun on the cluster.
2. The grid variants need a program other than the GQ of record, because the GQ's data block fixes the grid. They use
   a NumPy forward simulator of model.stan. Before any grid number is reported, G2 checks it against the GQ of record
   on the current grid.
3. After the origin, the grid variants draw fresh innovations. The fitted history keeps the grid of record and its
   posterior innovations. Each variant therefore changes the forecast steps only.
4. X6a is computed at 2,000 draws, so its twin CRPS is not the 400-draw value of Table 3. LOCF's fair CRPS is job 4's.
"""


# ================================================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock-root", default=None)
    for k, v in DIRS.items():
        ap.add_argument("--%s-dir" % k, default=str(v))
    ap.add_argument("--mock-continue", action="store_true")
    args = ap.parse_args()
    mock = bool(args.mock_root)
    d = {k: Path(getattr(args, "%s_dir" % k)) for k in DIRS}
    m = Path(args.mock_root).resolve() if mock else None
    out_root = (m / "r1_rescore5") if mock else OUT_ROOT
    r1out_p = (m / "r1_rescore" if mock else d["r1"]) / "out" / "rescore_out.json"
    r2out_p = (m / "r1_rescore2" if mock else d["r2"]) / "out" / "rescore2_out.json"
    hold = (m / "HOLD") if mock else (HOME / "symphony_holdout")
    paths = {"rescore.py": d["r1"] / "rescore.py", "rescore2.py": d["r2"] / "rescore2.py",
             "rescore3.py": d["r3"] / "rescore3.py", "rescore4.py": d["r4"] / "rescore4.py",
             "rescore_out.json": r1out_p, "rescore2_out.json": r2out_p,
             "pooled_scores.json": hold / "cv_pooled" / "pooled_scores.json", PREREG_NAME: out_root / PREREG_NAME}
    shas = {k: sha(p) if Path(p).exists() else "MISSING" for k, p in paths.items()}
    bad = [k for k, v in REC_SHA.items() if shas[k] != v] + ([PREREG_NAME] if shas[PREREG_NAME] != PREREG_SHA else [])
    print("INPUT_SHA256", json.dumps(shas), flush=True)
    if bad and not mock:
        print("STOP sha256 differs from the record for: %s; nothing computed" % ", ".join(bad), flush=True)
        return 2
    sys.path.insert(0, str(d["r4"]))
    import rescore4 as R4
    R, R2, R3 = R4.load_modules(d["r1"], d["r2"], d["r3"])
    cfg = R.make_cfg(argparse.Namespace(mock_root=args.mock_root, gate_ref=None, fullfit_dir=None, items="core"))
    if not mock and not cfg.job:
        print("STOP run through sbatch (no SLURM_JOB_ID)", flush=True)
        return 2
    if mock:
        R3.PART_FILE = m / "r1_rescore3" / "in" / "fold_assignments_site.csv"
        R3.PART_SHA = sha(R3.PART_FILE)
        R4.GQ_SHA = sha(cfg.gq)
    sha5 = sha(Path(__file__).resolve())
    t0 = time.time()
    wr = R.Writer(out_root)
    doc = wr.doc
    doc.update(label=LAB, status="running", job_id=cfg.job or "none", mock=mock, script_sha256=sha5, input_sha256=shas,
               python=sys.version.split()[0], numpy=np.__version__, pandas=pd.__version__, normal=NORMAL_IMPL)

    def finish(status):
        doc["status"] = status
        doc["seconds"] = round(time.time() - t0, 1)
        mg = wr.merged()
        wr._atomic("rescore5_out.json", json.dumps(mg, sort_keys=True, separators=(",", ":")) + "\n")
        wr._atomic("X6_REPORT.md", report(doc, mg, sha5))
        wr._atomic("DEVIATIONS.md", DEV + "".join("\n%d. %s\n" % (5 + j, t) for j, t in enumerate(doc.get("_dev", []))))
        hs = [(sha(p), str(p)) for p in sorted(doc.get("_inputs", [])) if Path(p).exists()]
        hs += [(sha(p), p.name) for p in sorted(wr.dir.glob("*")) if p.is_file() and p.name != "HASHES.sha256"
               and not p.name.startswith(".tmp_")]
        wr._atomic("HASHES.sha256", "".join("%s  %s\n" % h for h in hs))
        print("STATUS", status, "seconds", doc["seconds"], flush=True)
        for nm in ("X6_REPORT.md", "DEVIATIONS.md", "rescore5_out.json"):
            if (wr.dir / nm).exists():
                print("OUTPUT %s sha256 %s" % (nm, sha(wr.dir / nm)), flush=True)

    try:
        R.preflight(cfg)
        ctx = R.load_context(cfg)
        R.FORECASTERS = R.FORECASTERS + (("lmm_cov", "lc", False), ("popref", "pr", False))
        rec = R4.Recorder(R)
        notes, folds, rec_sum, rec_ok = {}, {}, {}, True
        inputs = [paths[k] for k in paths] + [cfg.gq]
        for f in R.PRIMARY:
            rec.start()
            fo = R.load_fold(f, cfg, ctx, "score")
            buf = rec.stop()
            if not fo["converged"] or fo["reg"].get("target_scores_match") is False:
                finish("STOP fold_%d not converged or per-target scores differ" % f)
                return 2
            a1, w1, left = R4.assign_load(fo["df"], buf)
            rec.start()
            fo = R2.extend_fold(R, f, fo, cfg, ctx, notes)
            buf2 = rec.stop()
            a2, w2, mis = R4.assign_extend(fo["df"], buf2, a1["lm_f"])
            if a2 is None:
                finish("STOP fold_%d: recorder count differs" % f)
                return 2
            mx = max(list(w1.values()) + [v for v in w2.values() if isinstance(v, float)])
            rec_ok &= (left == 0 and mis == 0 and mx <= 1e-9)
            rec_sum["fold_%d" % f] = {"unassigned_calls": int(left + mis), "max_abs_diff": float("%.3g" % mx)}
            df = fo["df"]
            df["lo_fcrps"], df["lm_fcrps"], df["lc_fcrps"], df["pr_fcrps"] = a1["lo_f"], a1["lm_f"], a2["lc_f"], a2["pr_f"]
            folds[f] = fo
            root = cfg.hold / ("fold_%02d_ho" % f)
            inputs += [root / "stan_data_fit.json", root / "stan_data_targets.json", root / "score" / "gq_ho.csv"]
            print("LOAD_STATUS fold_%d done" % f, flush=True)
        doc["_inputs"] = [str(p) for p in inputs]
        primary = R.Pool("primary", [folds[f]["df"] for f in R.PRIMARY])
        ps = json.loads(paths["pooled_scores.json"].read_text())
        r1out, r2out = json.loads(r1out_p.read_text()), json.loads(r2out_p.read_text())
        rows = R4.g0_cheap(R, R3, cfg, primary, ps, r2out, notes, {"summary": rec_sum, "pass": bool(rec_ok)})
        g0 = {"rows": rows, "pass": all(r["pass"] for r in rows)}
        wr.write_item("G0_reproduction", g0)
        if not g0["pass"] and not (mock and args.mock_continue):
            finish("FAIL: Gate 0 (before the 2,000 draws)")
            return 2
        out2000 = R.item_2000(cfg, folds)
        rows += R4.g0_2000(R, R3, cfg, out2000, r1out)
        g0 = {"rows": rows, "pass": all(r["pass"] for r in rows)}
        wr.write_item("G0_reproduction", g0)
        for r in rows:
            print("G0_ROW", "PASS" if r["pass"] else "FAIL", "|", r["check"], "|", r["reproduced"], flush=True)
        if not g0["pass"] and not (mock and args.mock_continue):
            finish("FAIL: Gate 0 (2,000 draws)")
            return 2
        scr = cfg.scratch_root / str(cfg.job or "nojob")
        # ---------------- G1, G2 and the grid variants, fold by fold
        g12 = {"G1": {}, "G2": {}, "gq_writes_mu_c": None}
        x6a_ok = True
        for f in R.PRIMARY:
            fo = folds[f]
            df = fo["df"]
            Fd = Fold(R, fo, f)
            g1, nsub = g1_grid(R, Fd)
            g1["fit_and_target_data_share_one_grid"] = Fd.same_grid
            g12["G1"]["fold_%d" % f] = g1
            df["nsub"] = nsub
            df["msub"] = df["h"].to_numpy(float) / nsub
            gq_csv = scr / ("r1_rescore_fold_%02d" % f) / "gq2000.csv"
            Dq = R.read_gq(gq_csv, fo["n_tgt"])
            y = df["y"].to_numpy(float)
            pt = per_target(R, Dq, y)
            df["t2_w95"] = pt["w95"]
            mu_c = read_gq_cols(gq_csv, "mu_c", fo["n_tgt"])
            g12["gq_writes_mu_c"] = mu_c is not None
            del Dq
            if (g1["targets_off_node"] > 0 or g1["participants_matching_rule"] < 0.99 * g1["participants"]
                    or g1["anchor_max_abs_diff"] > 1e-6 or not Fd.same_grid):
                x6a_ok = False
                continue
            try:
                tp = time.time()
                par = read_params(scr / ("r1_rescore_fold_%02d" % f) / "thin2000.csv", Fd.P, [i + 1 for i in Fd.parts],
                                  Fd.steps_needed())
                print("PARAMS fold_%d read %.1f s" % (f, time.time() - tp), flush=True)
                for g in (0, 1, 2, 3, 4):
                    tg = time.time()
                    rng = np.random.default_rng(SEED_SIM + g + 100 * f)
                    Y, MU = simulate(Fd, par, g, rng, need_mu=(g == 0 and mu_c is not None))
                    pt = per_target(R, Y, y)
                    for kq, v in pt.items():
                        df["g%d_%s" % (g, kq)] = v
                    if g == 0:
                        g2 = {}
                        if MU is not None:
                            g2["mu_max_rel_diff_vs_gq"] = float(np.max(np.abs(MU - mu_c) / np.maximum(np.abs(mu_c), 1e-8)))
                        g12["G2"]["fold_%d" % f] = g2
                    del Y, MU
                    print("GRID %d fold_%d %.1f s" % (g, f, time.time() - tg), flush=True)
                del par
            except Exception as e:
                g12["G2"]["fold_%d" % f] = {"failed": "%s: %s" % (type(e).__name__, R.sanitize(e))}
                print("GRID_FAILED fold_%d %s" % (f, type(e).__name__), flush=True)
                x6a_ok = False
        pool = R.Pool("x6", [folds[f]["df"] for f in R.PRIMARY])
        if x6a_ok:
            cov_dev = {}
            for k, name in R.ENDPOINTS.items():
                for cname in ("PD", "Prodromal"):
                    s = R.pick(pool.df, k, R.COHORTS[cname], "all")
                    cov_dev["%s|%s" % (name, cname)] = {"gq_2000": R.r4(s["t2_c95"].mean()),
                                                        "simulator_posterior_eps": R.r4(s["g0_c95"].mean()),
                                                        "simulator_fresh_eps": R.r4(s["g1_c95"].mean())}
            g12["G2"]["class_c95_all_horizons"] = cov_dev
            dev = max(abs(v["gq_2000"] - v["simulator_posterior_eps"]) for v in cov_dev.values())
            mudev = max([v.get("mu_max_rel_diff_vs_gq", 0.0) for k2, v in g12["G2"].items() if k2.startswith("fold_")] + [0.0])
            g12["G2"]["max_class_c95_diff"] = R.r4(dev)
            g12["G2"]["coverage_tolerance"] = 0.05 if mock else 0.01      # mock: about 100 targets per class
            g12["G2"]["pass"] = bool(dev <= g12["G2"]["coverage_tolerance"] and mudev < 1e-6)
            x6a_ok = g12["G2"]["pass"]
        g12["X6a_runs"] = bool(x6a_ok)
        if not x6a_ok and "max_class_c95_diff" not in g12["G2"]:
            g12["G2"]["pass"] = False
        wr.write_item("G1_G2_grid_and_simulator", g12)
        print("G1_G2", json.dumps(g12)[:2000], flush=True)
        if x6a_ok:
            grids = {"ref": class_rows(R, pool, "t2")}
            for g in (1, 2, 3, 4, 0):
                for kq in ("c95", "c50", "w95", "fcrps"):
                    pool.df["s%d_%s" % (g, kq)] = pool.df["g%d_%s" % (g, kq)]
                grids[str(g)] = class_rows(R, pool, "s%d" % g)
            wr.write_item("X6a_grid_sensitivity", {"note": "per grid, class and window; D = fair CRPS of the twin at"
                                                           " 2,000 draws minus LOCF's on the comparison set", "grids": grids})
            print("ITEM_STATUS X6a done", flush=True)
        else:
            doc.setdefault("_dev", []).append("X6a not computed: G1 or G2 failed (see G1_G2 item).")
        wr.write_item("X6b_width_by_horizon", item_x6b(R, pool))
        wr.write_item("X6c_substep_tertiles", item_x6c(R, pool))
        print("ITEM_STATUS X6b X6c done", flush=True)
        try:
            wr.write_item("X6d_conformal_pd_motor", item_x6d(R, R2, cfg, ctx, pool, folds, r2out))
        except Exception as e:
            wr.write_item("X6d_conformal_pd_motor", {"note": "failed", "gate": {}, "Q_per_fold": {}, "rows": {},
                                                     "stop": "%s: %s" % (type(e).__name__, R.sanitize(e))})
        print("ITEM_STATUS X6d done", flush=True)
        try:
            wr.write_item("X6e_pd_baseline", item_x6e(R, cfg, ctx))
        except Exception as e:
            wr.write_item("X6e_pd_baseline", {"unavailable": "%s: %s" % (type(e).__name__, R.sanitize(e))})
        print("ITEM_STATUS X6e done", flush=True)
        finish("COMPLETE")
        return 0
    except R.Stop as e:
        finish("STOP " + R.sanitize(e))
        return 2
    except Exception as e:
        finish("ERROR %s: %s" % (type(e).__name__, R.sanitize(e)))
        raise


if __name__ == "__main__":
    raise SystemExit(main())
