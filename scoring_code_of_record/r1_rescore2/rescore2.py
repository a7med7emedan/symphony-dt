#!/usr/bin/env python3
"""R1 rescoring, job 2, SYMPHONY v2 revision, 2026-11-28. POST HOC, outside the pre-registration (labelled).
No Stan fit, no SBC run. Imports job 1 (rescore.py, sha 978fc1a2...) for every loading and scoring line, and adds:
  C1  LMM-cov: per score, ML random intercept and slope; fixed effects time, cohort, cohort x time, the twin's own
      three demographic and six marker covariates (stan data dmat, zmat, same coding) and each x time; training
      participants only, per fold; checked by reproducing job 1's plain LMM with the same EM code
  C2  population reference: training scores in cohort x sex x age band x time bin (spec bins), merged when < 30
  C3  coverage at 80% and 90% for twin, LMM, LMM-cov (several nominal levels)
  C4  widths, interval scores, discrete readings, release rule (with leave-one-fold-out), participant weighting for
      the new forecasters, through job 1's own item functions
  C5  paired CRPS differences twin - LMM-cov, LMM-cov - LMM, twin - population reference
  C6  single-visit score-change events (addendum s. 3, Table 3): AUC, Brier, BSS, paired AUC differences with CIs
  C7  MoCA crossing below 26 and below 21; reversal share of single-visit events at the next held-out visit
  C8  UPDRS-III coverage by examination state of the target (OFF, ON incl. DBS on, treated state unrecorded, untreated)
  C9  inverse-probability-of-follow-up weighted coverage (logistic model for having any target)
  C10 prodromal converters: targets before and after the conversion time
  C11 zeros: share of targets at the scale floor, coverage at and away from the floor
  C12 energy score across the three scores at shared target visits: twin joint draws, LMM-cov independent, LMM-cov
      with a Gaussian copula on training residuals, plain LMM independent
Writes only to r1_rescore2/ and never deletes; aggregates only, job 1's privacy check on every item."""
import argparse, hashlib, json, math, os, sys, time
sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
import pandas as pd

HERE_R1 = Path(os.environ.get("R1_DIR", "/mnt/std-pool/homedirs/ahemedan/r1_rescore"))
R1_SHA = "978fc1a298f0445608caac1bf12077479bca4dd3319a5d55f87c87196cc2cba2"
SEED_CMP = 20261134
LAB2 = "POST HOC; outside the pre-registration; R1 rescoring job 2 (no fit of the twin, no SBC run); aggregates only"
AGE_BANDS = ((-np.inf, 60.0, "<60"), (60.0, 70.0, "60-69"), (70.0, np.inf, ">=70"))
MIN_CELL = 30
EV_WIN = {"1y": (0.75, 1.25), "2y": (1.75, 2.25), "all": (-np.inf, np.inf)}
Z = {0.025: -1.959963984540054, 0.05: -1.6448536269514722, 0.10: -1.2815515655446004, 0.25: -0.6744897501960817,
     0.75: 0.6744897501960817, 0.90: 1.2815515655446004, 0.95: 1.6448536269514722, 0.975: 1.959963984540054}


def load_r1(path):
    src = Path(path) / "rescore.py"
    sha = hashlib.sha256(src.read_bytes()).hexdigest()
    sys.path.insert(0, str(Path(path)))
    import rescore as R
    return R, sha


# ================================================================================================ general LMM (EM)
def lmm_em_x(groups, max_iter=20000, tol=1e-12):
    """ML for y = X beta + Z u + e, Z = [1, t], u ~ N(0, G), e ~ N(0, s2). groups: list of (X, t, y).
    Same EM, start and stopping rule as score_fold.py lmm_em; with X = [1, t] it is that function."""
    ZtZ = np.array([[[len(t), t.sum()], [t.sum(), (t * t).sum()]] for X, t, y in groups])
    ZtX = np.array([np.vstack([X.sum(0), (t[:, None] * X).sum(0)]) for X, t, y in groups])
    XtX = np.array([X.T @ X for X, t, y in groups])
    Zty = np.array([[y.sum(), (t * y).sum()] for X, t, y in groups])
    Xty = np.array([X.T @ y for X, t, y in groups])
    yty = np.array([(y * y).sum() for X, t, y in groups])
    n = np.array([len(t) for X, t, y in groups], float)
    beta = np.linalg.solve(XtX.sum(0), Xty.sum(0))
    r2 = yty - 2 * Xty @ beta + np.einsum("i,nij,j->n", beta, XtX, beta)
    s2 = max(r2.sum() / n.sum() / 2, 1e-6)
    G = np.diag([max(r2.sum() / n.sum() / 2, 1e-6), 0.1])
    ll_old = -np.inf
    for it in range(max_iter):
        Gi = np.linalg.inv(G)
        Vb = np.linalg.inv(ZtZ / s2 + Gi)
        Zr = Zty - ZtX @ beta
        bh = np.einsum("nij,nj->ni", Vb, Zr) / s2
        M = np.linalg.inv(s2 * Gi + ZtZ)
        rr = yty - 2 * Xty @ beta + np.einsum("i,nij,j->n", beta, XtX, beta)
        quad = (rr - np.einsum("ni,nij,nj->n", Zr, M, Zr)) / s2
        ld = n * np.log(s2) + np.log(np.linalg.det(np.eye(2) + G @ ZtZ / s2))
        ll = -0.5 * np.sum(ld + quad + n * np.log(2 * np.pi))
        if abs(ll - ll_old) < tol * (1 + abs(ll)):
            break
        ll_old = ll
        beta = np.linalg.solve(XtX.sum(0), (Xty - np.einsum("nji,nj->ni", ZtX, bh)).sum(0))
        G = (np.einsum("ni,nj->nij", bh, bh) + Vb).mean(0)
        rss = (yty - 2 * Xty @ beta - 2 * np.einsum("ni,ni->n", bh, Zty) + np.einsum("i,nij,j->n", beta, XtX, beta)
               + 2 * np.einsum("ni,nij,j->n", bh, ZtX, beta) + np.einsum("ni,nij,nj->n", bh, ZtZ, bh))
        s2 = (rss + np.einsum("nij,nji->n", ZtZ, Vb)).sum() / n.sum()
    return {"beta": beta, "G": G, "s2": s2, "iters": it + 1, "loglik": ll, "bh": bh}


def condition_x(th, X, t, y):
    Gi = np.linalg.inv(th["G"])
    if len(t) == 0:
        return np.zeros(2), th["G"]
    Zm = np.column_stack([np.ones_like(t), t])
    Vb = np.linalg.inv(Zm.T @ Zm / th["s2"] + Gi)
    bh = Vb @ Zm.T @ (y - X @ th["beta"]) / th["s2"]
    return bh, Vb


def keep_columns(X, names, tol=1e-9):
    """Drop columns that are linear combinations of earlier ones (pivoted QR), keep order."""
    keep, dropped = [], []
    for j in range(X.shape[1]):
        cand = keep + [j]
        if np.linalg.matrix_rank(X[:, cand], tol=tol * max(1.0, np.abs(X[:, cand]).max())) == len(cand):
            keep.append(j)
        else:
            dropped.append(names[j])
    return keep, dropped


# ================================================================================================ per fold
def participant_covariates(R, ctx, fit):
    part = ctx.participants
    b = ctx.baseline.drop_duplicates("patno").set_index("patno").reindex(part)
    coh = (b["cohort"].astype(str) == R.PRO).to_numpy(float)
    cov = [coh[None, :]]
    names = ["cohort_prodromal"]
    notes = {}
    for key, lab in (("dmat", "d"), ("zmat", "z")):
        if key in fit:
            m = np.asarray(fit[key], float)
            if m.ndim == 2 and m.shape[1] == len(part):
                cov.append(m)
                names += ["%s%d" % (lab, j + 1) for j in range(m.shape[0])]
            else:
                notes[key] = "shape %s does not match N" % (list(m.shape),)
        else:
            notes[key] = "absent from stan_data_fit.json"
    V = np.vstack(cov)
    V = np.where(np.isfinite(V), V, 0.0)
    sex = pd.to_numeric(b["sex"], errors="coerce").to_numpy(float) if "sex" in b.columns else np.full(len(part), np.nan)
    return V, names, notes, sex


def design(V, i, t):
    v = V[:, i]
    return np.concatenate([[1.0, t], v, v * t])


def popref_cells(R, train, ctx, sex, coh_lab):
    age = ctx.age
    band = np.full(len(age), "60-69", dtype=object)
    for lo, hi, nm in AGE_BANDS:
        band[(age >= lo) & (age < hi)] = nm
    tr = train.copy()
    tr["coh"] = coh_lab[tr["i"].to_numpy(int)]
    tr["sex"] = sex[tr["i"].to_numpy(int)]
    tr["band"] = band[tr["i"].to_numpy(int)]
    tr["bin"] = np.digitize(tr["t"], R.BINS) - 1
    return tr, band


def popref_sample(tr, k, coh, sx, bd, b, rng, cache):
    key = (k, coh, sx, bd, b)
    if key in cache:
        return cache[key]
    base = tr[(tr["k"] == k) & (tr["coh"] == coh) & (tr["bin"] == b)]
    s = base[(base["sex"] == sx) & (base["band"] == bd)]
    level = "cell"
    if len(s) < MIN_CELL:
        s, level = base[(base["sex"] == sx) & (base["band"] == "60-69")], "age merged"
    if len(s) < MIN_CELL:
        s, level = base[base["band"] == bd], "sex merged"
    if len(s) < MIN_CELL:
        s, level = base, "cohort x bin"
    if len(s) < MIN_CELL:
        s, level = tr[(tr["k"] == k) & (tr["coh"] == coh)], "cohort"
    y = s["y"].to_numpy(float)
    if y.size > 2000:
        y = rng.choice(y, 2000, replace=False)
    cache[key] = (y, level)
    return cache[key]


def extend_fold(R, f, fo, cfg, ctx, notes):
    """Adds LMM-cov (lc_), population reference (pr_), 80/90% coverage, regenerated LMM draws, copula inputs."""
    root = cfg.hold / ("fold_%02d_ho" % f)
    fit = json.loads((root / "stan_data_fit.json").read_text())
    V, vnames, vnotes, sex = participant_covariates(R, ctx, fit)
    notes["fold_%d_covariates" % f] = {"columns": vnames, **vnotes}
    obs = R.obs_table(fit)
    test_patno = set(int(p) for p in ctx.assign.loc[ctx.assign["fold"] == f, "patno"])
    test_index = {i for i, p in enumerate(ctx.participants) if int(p) in test_patno}
    obs["test"] = obs["i"].isin(test_index)
    train = obs[~obs["test"]]
    test_kept = obs[obs["test"]]
    L, U, df, draws = fo["L"], fo["U"], fo["df"], fo["draws"]
    full = ["1", "t"] + vnames + [nm + "*t" for nm in vnames]
    lc, chk = {}, {}
    for k in R.ENDPOINTS:
        tk = train[train["k"] == k]
        # regression: the general EM with X = [1, t] reproduces job 1's LMM
        g0 = [(np.column_stack([np.ones(len(g)), g["t"].to_numpy()]), g["t"].to_numpy(), g["y"].to_numpy())
              for _, g in tk.groupby("i")]
        th0 = lmm_em_x(g0)
        ref = fo["lmm"][k]
        chk[R.ENDPOINTS[k]] = float(max(float(np.max(np.abs(th0["beta"] - ref["beta"]))),
                                       float(np.max(np.abs(th0["G"] - ref["G"]))), abs(th0["s2"] - ref["s2"])))
        Xall = np.vstack([np.vstack([design(V, int(i), tt) for tt in g["t"].to_numpy()]) for i, g in tk.groupby("i")])
        keep, dropped = keep_columns(Xall, full)
        groups = [(np.vstack([design(V, int(i), tt) for tt in g["t"].to_numpy()])[:, keep], g["t"].to_numpy(),
                   g["y"].to_numpy()) for i, g in tk.groupby("i")]
        th = lmm_em_x(groups)
        # conditional residual correlation inputs (training participants, posterior mean random effects)
        res = []
        for (i, g), bh in zip(tk.groupby("i"), th["bh"]):
            tt = g["t"].to_numpy()
            X = np.vstack([design(V, int(i), x) for x in tt])[:, keep]
            e = (g["y"].to_numpy() - X @ th["beta"] - (bh[0] + bh[1] * tt)) / math.sqrt(th["s2"])
            res.append(pd.DataFrame({"i": int(i), "t": np.round(tt, 6), "k": k, "e": e}))
        th["keep"], th["dropped"], th["res"] = keep, dropped, pd.concat(res, ignore_index=True)
        lc[k] = th
    notes["fold_%d_lmm_reproduction_max_abs" % f] = chk
    notes["fold_%d_lmmcov" % f] = {R.ENDPOINTS[k]: {"n_fixed": len(th["keep"]), "dropped_collinear": th["dropped"],
                                                     "iters": th["iters"], "s2": R.r4(th["s2"])} for k, th in lc.items()}
    tkg = {key: g for key, g in test_kept.groupby(["i", "k"])}
    rng_lm = np.random.default_rng(R.SEED_LMM)       # same stream as score_fold.py, regenerates its LMM draws
    rng_lc = np.random.default_rng(SEED_CMP + f)
    rng_pr = np.random.default_rng(SEED_CMP + 100 + f)
    coh_lab = np.where((ctx.baseline.drop_duplicates("patno").set_index("patno").reindex(ctx.participants)["cohort"]
                        .astype(str) == R.PRO).to_numpy(), R.PRO, R.PD)
    tr, band = popref_cells(R, train, ctx, sex, coh_lab)
    cache, levels = {}, {}
    m_tw = draws.shape[0]
    rows, lmd, lcd, lcmu = [], {}, {}, {}
    lm_dev = 0.0
    for q in range(len(df)):
        i, k, t, y = int(df.at[q, "i"]), int(df.at[q, "k"]), float(df.at[q, "t"]), float(df.at[q, "y"])
        lo_, hi_ = L[k - 1], U[k - 1]
        r = {}
        # LMM draws regenerated in score_fold.py order; check against the stored LMM CRPS
        th = fo["lmm"][k]
        bh, Vb = fo["cond"][(i, k)]
        xv = np.array([1.0, t])
        mu, sd = float(xv @ (th["beta"] + bh)), float(np.sqrt(xv @ Vb @ xv + th["s2"]))
        xs = np.clip(mu + sd * rng_lm.standard_normal(R.M_LMM), lo_, hi_)
        lm_dev = max(lm_dev, abs(R.crps_samples(xs, y) - float(df.at[q, "lm_crps"])))
        lmd[q] = xs
        for a, (pl, ph) in (("80", (0.10, 0.90)), ("90", (0.05, 0.95))):
            r["lm_c" + a] = float(min(max(mu + Z[pl] * sd, lo_), hi_) <= y <= min(max(mu + Z[ph] * sd, lo_), hi_))
        qs = np.quantile(draws[:, q], [0.05, 0.10, 0.90, 0.95])
        r["tw_c80"], r["tw_c90"] = float(qs[1] <= y <= qs[2]), float(qs[0] <= y <= qs[3])
        # LMM-cov
        thc = lc[k]
        g = tkg.get((i, k))
        if g is not None and len(g):
            tt, yy = g["t"].to_numpy(), g["y"].to_numpy()
            Xk = np.vstack([design(V, i, x) for x in tt])[:, thc["keep"]]
        else:
            tt, yy, Xk = np.array([]), np.array([]), np.zeros((0, len(thc["keep"])))
        bh2, Vb2 = condition_x(thc, Xk, tt, yy)
        x = design(V, i, t)[thc["keep"]]
        mu2 = float(x @ thc["beta"] + bh2[0] + bh2[1] * t)
        sd2 = float(np.sqrt(np.array([1.0, t]) @ Vb2 @ np.array([1.0, t]) + thc["s2"]))
        ivl = {p: min(max(mu2 + z * sd2, lo_), hi_) for p, z in Z.items()}
        xs2 = np.clip(mu2 + sd2 * rng_lc.standard_normal(R.M_LMM), lo_, hi_)
        lcd[q], lcmu[q] = xs2, (mu2, sd2)
        d95, d50, F, Fm = R.discrete_1d(xs2, y, lo_, hi_)
        r.update(lc_c95=float(ivl[0.025] <= y <= ivl[0.975]), lc_c50=float(ivl[0.25] <= y <= ivl[0.75]),
                 lc_c80=float(ivl[0.10] <= y <= ivl[0.90]), lc_c90=float(ivl[0.05] <= y <= ivl[0.95]),
                 lc_crps=R.crps_samples(xs2, y), lc_ae=abs(min(max(mu2, lo_), hi_) - y),
                 lc_w95=ivl[0.975] - ivl[0.025], lc_w50=ivl[0.75] - ivl[0.25],
                 lc_is05=float(R.interval_score(ivl[0.025], ivl[0.975], y, 0.05)),
                 lc_is50=float(R.interval_score(ivl[0.25], ivl[0.75], y, 0.5)),
                 lc_dc95=d95, lc_dc50=d50, lc_F=F, lc_Fm1=Fm)
        lv = df.at[q, "lv"]
        if k in R.EVENT and np.isfinite(lv):
            r["p_lc"] = R.event_p(xs2, float(lv), k)
        # population reference
        b = int(np.digitize([t], R.BINS)[0] - 1)
        ys, level = popref_sample(tr, k, coh_lab[i], sex[i], band[i], b, rng_pr, cache)
        levels[level] = levels.get(level, 0) + 1
        qp = np.quantile(ys, [0.025, 0.25, 0.5, 0.75, 0.975])
        d95, d50, F, Fm = R.discrete_1d(ys, y, lo_, hi_)
        r.update(pr_c95=float(qp[0] <= y <= qp[4]), pr_c50=float(qp[1] <= y <= qp[3]), pr_crps=R.crps_samples(ys, y),
                 pr_ae=abs(qp[2] - y), pr_w95=qp[4] - qp[0], pr_w50=qp[3] - qp[1],
                 pr_is05=float(R.interval_score(qp[0], qp[4], y, 0.05)),
                 pr_is50=float(R.interval_score(qp[1], qp[3], y, 0.5)), pr_dc95=d95, pr_dc50=d50, pr_F=F, pr_Fm1=Fm)
        if k in R.EVENT and np.isfinite(lv):
            r["p_pr"] = R.event_p(ys, float(lv), k)
        rows.append(r)
    ext = pd.DataFrame(rows, index=df.index)
    for c in ext.columns:
        df[c] = ext[c]
    for c in ("p_lc", "p_pr"):
        if c not in df:
            df[c] = np.nan
    notes["fold_%d_lmm_draws_regenerated_crps_max_abs" % f] = float(lm_dev)
    notes["fold_%d_popref_levels" % f] = {k2: R.cnt(v) for k2, v in levels.items()}
    fo["lmd"], fo["lcd"], fo["lcmu"], fo["lc"], fo["test_index"], fo["obs"] = lmd, lcd, lcmu, lc, test_index, obs
    fo["tw_m"] = m_tw
    return fo


def add_pit_new(df):
    for pre in ("lc", "pr"):
        F, Fm = df[pre + "_F"].to_numpy(float), df[pre + "_Fm1"].to_numpy(float)
        pit = Fm + df["V"].to_numpy(float) * (F - Fm)
        df[pre + "_pit"] = pit
        with np.errstate(invalid="ignore"):
            df[pre + "_pit95"] = np.where(np.isnan(pit), np.nan, ((pit >= 0.025) & (pit <= 0.975)).astype(float))
            df[pre + "_pit50"] = np.where(np.isnan(pit), np.nan, ((pit >= 0.25) & (pit <= 0.75)).astype(float))


# ================================================================================================ items
def item_levels(R, pool):
    def fn(pool, k, coh, w):
        s = R.pick(pool.df, k, coh, w)
        if R.npart(s) < R.MIN_PART:
            return R.SUPP
        out = {"n_targets": len(s), "n_part": R.npart(s)}
        for fc, pre in (("twin", "tw"), ("lmm", "lm"), ("lmm_cov", "lc")):
            out[fc] = {lv: pool.boot(s, "%s_c%s" % (pre, lv)) for lv in ("50", "80", "90", "95")}
        return out
    return {"note": "central-interval coverage at 50, 80, 90 and 95%; twin from its 400 draws, LMM and LMM-cov from"
                    " their clipped normal bounds", "cells": R.cells(pool, fn)}


def item_crps_diff(R, pool):
    pairs = (("twin_minus_lmmcov", "tw_crps", "lc_crps"), ("lmmcov_minus_lmm", "lc_crps", "lm_crps"),
             ("twin_minus_lmm", "tw_crps", "lm_crps"), ("twin_minus_popref", "tw_crps", "pr_crps"))

    def fn(pool, k, coh, w):
        s = R.pick(pool.df, k, coh, w).copy()
        if R.npart(s) < R.MIN_PART:
            return R.SUPP
        out = {"n_targets": len(s), "n_part": R.npart(s)}
        for fc, pre in (("twin", "tw"), ("lmm", "lm"), ("lmm_cov", "lc"), ("popref", "pr")):
            out["crps_" + fc] = pool.boot(s, pre + "_crps")
            out["mae_" + fc] = pool.boot(s, pre + "_ae")
        for nm, a, b in pairs:
            s["_d"] = s[a] - s[b]
            out[nm] = pool.boot(s, "_d")
        return out
    return {"note": "paired CRPS differences on the same targets; negative favours the first forecaster; participant-"
                    "cluster bootstrap, B = 1,000, seed 20261021", "cells": R.cells(pool, fn)}


def auc_point_boot(R, p, e, W):
    pt = R.auc_w(p, e, np.ones((1, p.size)))[0]
    bs = R.auc_w(p, e, W)
    return pt, bs


def ci3(pt, bs):
    lo, hi = np.nanquantile(bs, [0.025, 0.975])
    return [R_.r4(pt), R_.r4(lo), R_.r4(hi)]


def item_events_single(R, pool):
    out = {"note": "addendum s. 3 single-visit events (UPDRS-III +5 or more, MoCA -2 or more over the last kept value),"
                   " unit = target in the window (1y 0.75 to 1.25, 2y 1.75 to 2.25); twin p from its 400 draws, LMM"
                   " from its 2,000, LMM-cov from its 2,000, LOCF from training residuals, population reference from"
                   " its cell; AUC and Brier with the participant-cluster bootstrap; differences paired", "cells": {}}
    df = pool.df
    for k in R.EVENT:
        for w in ("1y", "2y"):
            for cname, coh in R.COHORTS.items():
                lo, hi = EV_WIN[w]
                s = df[(df["k"] == k) & df["ev"].notna() & (df["h"] >= lo) & (df["h"] <= hi)]
                if coh is not None:
                    s = s[s["cohort"] == coh]
                key = "%s|%s|%s" % (R.ENDPOINTS[k], w, cname)
                if R.npart(s) < R.MIN_PART or s["ev"].sum() < R.MIN_PART or (1 - s["ev"]).sum() < R.MIN_PART:
                    out["cells"][key] = R.SUPP
                    continue
                e = s["ev"].to_numpy(float)
                W = pool.W[:, s["pp"].to_numpy()]
                cell = {"n_targets": len(s), "n_part": R.npart(s), "prevalence": R.r4(e.mean())}
                aucs = {}
                for fc, col in (("twin", "p_tw"), ("lmm", "p_lm"), ("lmm_cov", "p_lc"), ("locf", "p_lo"),
                                ("popref", "p_pr")):
                    p = s[col].to_numpy(float)
                    if np.isnan(p).any():
                        continue
                    pt, bs = auc_point_boot(R, p, e, W)
                    aucs[fc] = (pt, bs)
                    br = np.mean((p - e) ** 2)
                    brb = (W * (p - e) ** 2).sum(1) / W.sum(1)
                    cell[fc] = {"auc": ci3(pt, bs), "brier": ci3(br, brb)}
                for a, b in (("twin", "lmm"), ("twin", "lmm_cov"), ("lmm_cov", "lmm")):
                    if a in aucs and b in aucs:
                        cell["auc_diff_%s_minus_%s" % (a, b)] = ci3(aucs[a][0] - aucs[b][0], aucs[a][1] - aucs[b][1])
                        pa, pb = s["p_" + {"twin": "tw", "lmm": "lm", "lmm_cov": "lc"}[a]].to_numpy(float), \
                            s["p_" + {"twin": "tw", "lmm": "lm", "lmm_cov": "lc"}[b]].to_numpy(float)
                        ba, bb = (W * (pa - e) ** 2).sum(1) / W.sum(1), (W * (pb - e) ** 2).sum(1) / W.sum(1)
                        cell["bss_%s_vs_%s" % (a, b)] = ci3(1 - np.mean((pa - e) ** 2) / np.mean((pb - e) ** 2),
                                                            1 - ba / bb)
                out["cells"][key] = cell
    return out


def item_moca_cross(R, pool, folds, order):
    out = {"note": "among MoCA targets whose last kept MoCA was at or above the threshold: event = target below it;"
                   " p = share of draws (rounded, clipped) below it; reversal = among single-visit events with a later"
                   " held-out visit of the same score, share where that next visit no longer meets the event",
           "crossing": {}, "reversal": {}}
    recs = []
    for f in order:
        fo = folds[f]
        df = fo["df"]
        for q in np.where(df["k"].to_numpy() == 2)[0]:
            lv = df.at[q, "lv"]
            if not np.isfinite(lv):
                continue
            tw = np.round(fo["draws"][:, q])
            recs.append({"fold": f, "i": int(df.at[q, "i"]), "h": float(df.at[q, "h"]), "y": float(df.at[q, "y"]),
                         "lv": float(lv), "cohort": df.at[q, "cohort"],
                         "tw": tw, "lm": np.round(fo["lmd"][q]), "lc": np.round(fo["lcd"][q])})
    rd = pd.DataFrame(recs)
    pos = {p: n for n, p in enumerate(pool.parts)}
    for thr in (26, 21):
        for w in ("2y", "1y", "all"):
            for cname, coh in R.COHORTS.items():
                lo, hi = EV_WIN[w]
                s = rd[(rd["lv"] >= thr) & (rd["h"] >= lo) & (rd["h"] <= hi)]
                if coh is not None:
                    s = s[s["cohort"] == coh]
                key = "below_%d|%s|%s" % (thr, w, cname)
                e = (s["y"] < thr).to_numpy(float)
                if s["i"].nunique() < R.MIN_PART or e.sum() < R.MIN_PART or (1 - e).sum() < R.MIN_PART:
                    out["crossing"][key] = R.SUPP
                    continue
                W = pool.W[:, s["i"].map(pos).to_numpy()]
                cell = {"n_targets": len(s), "n_part": int(s["i"].nunique()), "prevalence": R.r4(e.mean())}
                ab = {}
                for fc in ("tw", "lm", "lc"):
                    p = np.array([np.mean(x < thr) for x in s[fc]])
                    pt, bs = auc_point_boot(R, p, e, W)
                    ab[fc] = (pt, bs)
                    cell[{"tw": "twin", "lm": "lmm", "lc": "lmm_cov"}[fc]] = {
                        "auc": ci3(pt, bs), "brier": ci3(np.mean((p - e) ** 2), (W * (p - e) ** 2).sum(1) / W.sum(1)),
                        "mean_p": R.r4(p.mean())}
                cell["auc_diff_twin_minus_lmm"] = ci3(ab["tw"][0] - ab["lm"][0], ab["tw"][1] - ab["lm"][1])
                cell["auc_diff_twin_minus_lmm_cov"] = ci3(ab["tw"][0] - ab["lc"][0], ab["tw"][1] - ab["lc"][1])
                out["crossing"][key] = cell
    df = pool.df
    for k in R.EVENT:
        s = df[(df["k"] == k) & df["ev"].notna()].sort_values(["fold", "i", "t"])
        nxt = s.groupby(["fold", "i"])["y"].shift(-1)
        lvv = s["lv"]
        ev = s["ev"] == 1.0
        has = nxt.notna() & ev
        direction, thr = R.EVENT[k]
        still = ((nxt - lvv) >= thr) if direction == "up" else ((lvv - nxt) >= thr)
        nsel = int(has.sum())
        out["reversal"][R.ENDPOINTS[k]] = ({"events_with_next_visit": R.cnt(nsel),
                                           "share_not_met_at_next_visit": R.r4((~still[has]).mean())}
                                          if nsel >= R.MIN_PART else R.SUPP)
    return out


def exam_state_labels(R, cfg, ctx):
    vp = ctx.pre / "visits.csv"
    head = pd.read_csv(vp, nrows=0).columns.tolist()
    tcol = next((c for c in ("t_years",) + R.TIME_CANDIDATES if c in head), None)
    need = ["patno", tcol, "pdstate", "ledd_record_active"]
    if tcol is None or any(c not in head for c in need):
        raise R.Unavail("visits.csv lacks one of " + ",".join(str(c) for c in need))
    cols = need + (["dbs_on_at_exam"] if "dbs_on_at_exam" in head else [])
    v = pd.read_csv(vp, usecols=cols)
    pos = {p: j for j, p in enumerate(ctx.participants)}
    v["ix"] = v["patno"].map(pos)
    v = v.dropna(subset=["ix", tcol])
    st = []
    for ps, la, db in zip(v["pdstate"], v["ledd_record_active"],
                          v["dbs_on_at_exam"] if "dbs_on_at_exam" in v else [None] * len(v)):
        p = str(ps).strip().upper() if isinstance(ps, str) else ""
        if R.truthy3(db) is True or p == "ON":
            st.append("ON")
        elif p == "OFF":
            st.append("OFF")
        elif R.truthy3(la) is True:
            st.append("treated, state unrecorded")
        else:
            st.append("untreated")
    v["state"] = st
    out = {}
    for j, g in v.groupby("ix"):
        o = np.argsort(g[tcol].to_numpy(float), kind="mergesort")
        out[int(j)] = (g[tcol].to_numpy(float)[o], g["state"].to_numpy()[o])
    return out, tcol


def state_at(lab, i, t, tol=0.125):
    v = lab.get(i)
    if v is None:
        return "no visit match"
    tt, ss = v
    a = np.searchsorted(tt, t)
    best, bd = "no visit match", tol + 1e-12
    for c in (a - 1, a):
        if 0 <= c < tt.size and abs(tt[c] - t) <= bd:
            best, bd = ss[c], abs(tt[c] - t)
    return best


def item_exam_state(R, pool, lab):
    df = pool.df
    s = df[df["k"] == 1].copy()
    s["state"] = [state_at(lab, int(i), float(t)) for i, t in zip(s["i"], s["t"])]
    out = {"note": "UPDRS-III targets; state of the examination at the target visit (nearest visit within 0.125 y): ON"
                   " = PDSTATE ON or DBS on at the exam; OFF = PDSTATE OFF; treated, state unrecorded = no PDSTATE and"
                   " an active LEDD record; untreated = neither (rule of plan R1 s. 3.2)", "cells": {}}
    for cname, coh in R.COHORTS.items():
        sc = s if coh is None else s[s["cohort"] == coh]
        for state in sorted(sc["state"].unique()):
            ss = sc[sc["state"] == state]
            key = "%s|%s" % (cname, state)
            if R.npart(ss) < R.MIN_PART:
                out["cells"][key] = R.SUPP
                continue
            cell = {"n_targets": len(ss), "n_part": R.npart(ss)}
            for fc, pre in (("twin", "tw"), ("lmm", "lm"), ("lmm_cov", "lc")):
                cell[fc] = {"c95": pool.boot(ss, pre + "_c95"), "c50": pool.boot(ss, pre + "_c50"),
                            "crps": pool.boot(ss, pre + "_crps")}
            out["cells"][key] = cell
    return out


def logit_fit(X, y):
    b = np.zeros(X.shape[1])
    for _ in range(100):
        mu = 1 / (1 + np.exp(-(X @ b)))
        H = X.T @ (X * (mu * (1 - mu))[:, None]) + 1e-8 * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (y - mu))
        b += step
        if np.max(np.abs(step)) < 1e-10:
            break
    return b


def item_ipcw(R, pool, folds, order, ctx):
    rows = []
    for f in order:
        fo = folds[f]
        obs = fo["obs"]
        kept = obs[obs["test"]]
        has = set(fo["df"]["i"].unique())
        meta = fo["df"].drop_duplicates("i").set_index("i")
        b = ctx.baseline.drop_duplicates("patno").set_index("patno").reindex(ctx.participants)
        for i in sorted(fo["test_index"]):
            g = kept[kept["i"] == i]
            r = {"fold": f, "i": i, "has": float(i in has), "age": float(ctx.age[i]),
                 "sex": float(pd.to_numeric(b["sex"].iat[i], errors="coerce")) if "sex" in b.columns else np.nan,
                 "pro": float(str(b["cohort"].iat[i]) == R.PRO), "visits": int(g["t"].nunique())}
            for k in R.ENDPOINTS:
                gk = g[g["k"] == k].sort_values("t")
                r["first_%d" % k] = float(gk["y"].iloc[0]) if len(gk) else np.nan
            rows.append(r)
    d = pd.DataFrame(rows)
    X = [np.ones(len(d)), d["age"].fillna(d["age"].mean()), d["sex"].fillna(d["sex"].mean()), d["pro"],
         (d["visits"].between(3, 4)).astype(float), (d["visits"] >= 5).astype(float)]
    for k in R.ENDPOINTS:
        c = d["first_%d" % k]
        X += [c.fillna(c.mean()), c.isna().astype(float)]
    X = np.column_stack(X)
    sd = X[:, 1:].std(0)
    sd[sd == 0] = 1.0
    Xs = np.column_stack([X[:, 0], (X[:, 1:] - X[:, 1:].mean(0)) / sd])
    bcoef = logit_fit(Xs, d["has"].to_numpy(float))
    p = 1 / (1 + np.exp(-(Xs @ bcoef)))
    d["sw"] = d["has"].mean() / np.clip(p, 1e-6, 1)
    sel = d["has"] == 1.0
    lo, hi = np.quantile(d.loc[sel, "sw"], [0.01, 0.99])
    d["sw"] = d["sw"].clip(lo, hi)
    wmap = {(int(a), int(b2)): w for a, b2, w in zip(d["fold"], d["i"], d["sw"])}
    df = pool.df
    df["ipw"] = [wmap.get((int(a), int(b2)), np.nan) for a, b2 in zip(df["fold"], df["i"])]

    def fn(pool, k, coh, w):
        s = R.pick(pool.df, k, coh, w)
        if R.npart(s) < R.MIN_PART:
            return R.SUPP
        cell = {"n_targets": len(s), "n_part": R.npart(s)}
        for fc, pre in (("twin", "tw"), ("lmm", "lm"), ("lmm_cov", "lc")):
            cell[fc] = {"c95_unweighted": pool.boot(s, pre + "_c95"), "c95_ipcw": pool.boot(s, pre + "_c95", "ipw")}
        return cell
    return {"note": "logistic model for having any held-out target among test participants: age, sex, cohort, visits"
                    " before the anchor (0-2, 3-4, >=5), first observed score of each scale (mean-filled, with a"
                    " missing indicator); stabilised weights truncated at the 1st and 99th percentiles",
            "share_with_targets": R.r4(d["has"].mean()), "test_participants": R.cnt(len(d)),
            "weight_range": [R.r4(lo), R.r4(hi)], "cells": R.cells(pool, fn)}


def item_converters(R, pool, ctx):
    b = ctx.baseline.drop_duplicates("patno").set_index("patno").reindex(ctx.participants)
    if "months_to_conversion" not in b.columns:
        raise R.Unavail("baseline.csv has no months_to_conversion")
    ct = pd.to_numeric(b["months_to_conversion"], errors="coerce").to_numpy(float) / 12.0
    conv = np.array([R.truthy3(v) is True for v in b["converted_to_pd"]]) if "converted_to_pd" in b.columns else \
        np.isfinite(ct)
    df = pool.df
    s = df[(df["cohort"] == R.PRO)].copy()
    ii = s["i"].to_numpy(int)
    s = s[conv[ii] & np.isfinite(ct[ii])]
    s["phase"] = np.where(s["t"].to_numpy(float) < ct[s["i"].to_numpy(int)], "before conversion", "after conversion")
    out = {"note": "prodromal converters; conversion time = months_to_conversion / 12 from baseline (baseline.csv);"
                   " target time from the same origin", "cells": {}}
    for k, name in R.ENDPOINTS.items():
        for ph in ("before conversion", "after conversion"):
            ss = s[(s["k"] == k) & (s["phase"] == ph)]
            key = "%s|%s" % (name, ph)
            if R.npart(ss) < R.MIN_PART:
                out["cells"][key] = R.SUPP
                continue
            out["cells"][key] = {"n_targets": len(ss), "n_part": R.npart(ss),
                                 **{fc: {"c95": pool.boot(ss, pre + "_c95"), "crps": pool.boot(ss, pre + "_crps")}
                                    for fc, pre in (("twin", "tw"), ("lmm", "lm"), ("lmm_cov", "lc"))}}
    return out


def item_zeros(R, pool, L):
    df = pool.df
    out = {"note": "targets at the scale floor (score = lower limit); coverage of floor targets and of the rest",
           "cells": {}}
    for k, name in R.ENDPOINTS.items():
        for cname, coh in R.COHORTS.items():
            s = R.pick(df, k, coh)
            if R.npart(s) < R.MIN_PART:
                out["cells"]["%s|%s" % (name, cname)] = R.SUPP
                continue
            at = s[np.isclose(s["y"], L[k - 1])]
            rest = s[~np.isclose(s["y"], L[k - 1])]
            cell = {"n_targets": len(s), "share_at_floor": R.r4(len(at) / len(s))}
            for lab, ss in (("at_floor", at), ("above_floor", rest)):
                if R.npart(ss) < R.MIN_PART:
                    cell[lab] = R.SUPP
                    continue
                cell[lab] = {fc: pool.boot(ss, pre + "_c95") for fc, pre in (("twin", "tw"), ("lmm", "lm"),
                                                                              ("lmm_cov", "lc"))}
                cell[lab]["n_targets"] = len(ss)
            out["cells"]["%s|%s" % (name, cname)] = cell
    return out


def energy(X, y):
    """Energy score of an ensemble X (m x d) for observation y (d)."""
    m = X.shape[0]
    t1 = np.mean(np.sqrt(((X - y) ** 2).sum(1)))
    if m > 400:
        idx = np.random.default_rng(7).permutation(m)
        A, B = X[idx[: m // 2]], X[idx[m // 2: 2 * (m // 2)]]
        t2 = np.mean(np.sqrt(((A - B) ** 2).sum(1)))
    else:
        D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(2))
        t2 = D.sum() / (m * m)
    return t1 - 0.5 * t2


def item_energy(R, pool, folds, order):
    df = pool.df
    rows = []
    corr_store = []
    for f in order:
        fo = folds[f]
        # residual correlation between scores at the same visit, training participants
        rs = pd.concat([fo["lc"][k]["res"] for k in R.ENDPOINTS], ignore_index=True)
        wide = rs.pivot_table(index=["i", "t"], columns="k", values="e")
        C = np.eye(3)
        for a in range(3):
            for b in range(a + 1, 3):
                sub = wide[[a + 1, b + 1]].dropna()
                C[a, b] = C[b, a] = np.corrcoef(sub[a + 1], sub[b + 1])[0, 1] if len(sub) > 30 else 0.0
        ev_, evec = np.linalg.eigh(C)
        C = evec @ np.diag(np.clip(ev_, 1e-6, None)) @ evec.T
        corr_store.append([R.r4(C[0, 1]), R.r4(C[0, 2]), R.r4(C[1, 2])])
        Lc = np.linalg.cholesky(C)
        rng = np.random.default_rng(SEED_CMP + 200 + f)
        d = fo["df"]
        span = fo["U"] - fo["L"]
        for (i, t), g in d.groupby(["i", "t"]):
            if len(g) != 3 or sorted(g["k"]) != [1, 2, 3]:
                continue
            g = g.sort_values("k")
            qs = g.index.to_numpy()
            y = g["y"].to_numpy(float) / span
            tw = fo["draws"][:, qs] / span
            lm = np.column_stack([fo["lmd"][q] for q in qs]) / span
            lc = np.column_stack([fo["lcd"][q] for q in qs]) / span
            mus = np.array([fo["lcmu"][q] for q in qs])
            zc = rng.standard_normal((R.M_LMM, 3)) @ Lc.T
            lcc = np.clip(mus[:, 0] + mus[:, 1] * zc, fo["L"], fo["U"]) / span
            rows.append({"fold": f, "i": int(i), "cohort": g["cohort"].iloc[0], "h": float(g["h"].iloc[0]),
                         "es_tw": energy(tw, y), "es_lm": energy(lm, y), "es_lc": energy(lc, y),
                         "es_lcc": energy(lcc, y)})
    e = pd.DataFrame(rows)
    pos = {p: n for n, p in enumerate(pool.parts)}
    e["pp"] = e["i"].map(pos)
    out = {"note": "energy score over UPDRS-III, MoCA and SCOPA-AUT at target visits where all three were observed;"
                   " each score divided by its range; twin = its 400 joint draws; LMM and LMM-cov = independent"
                   " draws; LMM-cov copula = Gaussian copula with the correlation of conditional residuals between"
                   " scores at the same visit in training participants (per fold); lower is better",
           "residual_correlation_per_fold_UM_US_MS": corr_store, "cells": {}}
    for cname, coh in R.COHORTS.items():
        for w in ("all", "2y"):
            s = e if coh is None else e[e["cohort"] == coh]
            if w != "all":
                lo, hi = R.WIN[w]
                s = s[(s["h"] >= lo) & (s["h"] <= hi)]
            key = "%s|%s" % (cname, w)
            if s["i"].nunique() < R.MIN_PART:
                out["cells"][key] = R.SUPP
                continue
            s = s.copy()
            cell = {"n_visits": len(s), "n_part": int(s["i"].nunique())}
            for nm in ("tw", "lm", "lc", "lcc"):
                cell["es_" + nm] = pool.boot(s, "es_" + nm)
            for a, b in (("tw", "lcc"), ("tw", "lc"), ("tw", "lm")):
                s["_d"] = s["es_" + a] - s["es_" + b]
                cell["diff_%s_minus_%s" % (a, b)] = pool.boot(s, "_d")
            out["cells"][key] = cell
    return out


# ================================================================================================ main
R_ = None


def summary(R, doc):
    L = [LAB2, "status: %s" % doc.get("status"), "job: %s | seconds %s" % (doc.get("job_id"), doc.get("seconds"))]
    g = doc.get("gate", {})
    L.append("GATE %s (max abs diff %s)" % ("PASS" if g.get("pass") else "FAIL", g.get("max_abs_diff")))
    for k, v in doc.get("checks", {}).items():
        L.append("CHECK %s %s" % (k, json.dumps(v)[:300]))
    for pname, items in doc.get("pools", {}).items():
        L.append("POOL " + pname)
        cd = items.get("C5_crps_diff", {})
        for sc in ("UPDRS-III", "MoCA", "SCOPA-AUT"):
            c = cd.get("cells", {}).get("%s|all|all" % sc, {}) if isinstance(cd, dict) else {}
            if isinstance(c, dict) and "crps_twin" in c:
                L.append("  C5 %-9s CRPS twin %s lmm %s lmm_cov %s popref %s | twin-lmmcov %s" % (
                    sc, c["crps_twin"][0], c["crps_lmm"][0], c["crps_lmm_cov"][0], c["crps_popref"][0],
                    c["twin_minus_lmmcov"]))
        lv = items.get("C3_levels", {})
        for sc in ("UPDRS-III", "MoCA", "SCOPA-AUT"):
            c = lv.get("cells", {}).get("%s|all|all" % sc, {}) if isinstance(lv, dict) else {}
            if isinstance(c, dict) and "lmm_cov" in c:
                L.append("  C3 %-9s cov95 twin %s lmm %s lmm_cov %s" % (sc, c["twin"]["95"][0], c["lmm"]["95"][0],
                                                                        c["lmm_cov"]["95"][0]))
        ev = items.get("C6_events_single", {})
        for key in ("UPDRS-III|2y|all", "MoCA|2y|all", "UPDRS-III|1y|all", "MoCA|1y|all"):
            c = ev.get("cells", {}).get(key, {}) if isinstance(ev, dict) else {}
            if isinstance(c, dict) and "twin" in c:
                L.append("  C6 %-17s AUC twin %s lmm %s lmm_cov %s | diff twin-lmm %s" % (
                    key, c["twin"]["auc"][0], c["lmm"]["auc"][0], c.get("lmm_cov", {}).get("auc", ["-"])[0],
                    c.get("auc_diff_twin_minus_lmm")))
        es = items.get("C8_exam_state", {})
        for key, c in (es.get("cells", {}).items() if isinstance(es, dict) else []):
            if key.startswith("PD|") and isinstance(c, dict) and "twin" in c:
                L.append("  C8 %-32s twin cov95 %s lmm %s" % (key, c["twin"]["c95"][0], c["lmm"]["c95"][0]))
        en = items.get("C12_energy", {})
        c = en.get("cells", {}).get("all|all", {}) if isinstance(en, dict) else {}
        if isinstance(c, dict) and "es_tw" in c:
            L.append("  C12 ES twin %s lmm_cov %s lmm_cov_copula %s | twin - copula %s" % (
                c["es_tw"][0], c["es_lc"][0], c["es_lcc"][0], c["diff_tw_minus_lcc"]))
        for nm in sorted(items):
            if isinstance(items[nm], str):
                L.append("  %s %s" % (nm, items[nm][:200]))
    return "\n".join(L) + "\n"


def main():
    global R_
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock-root", default=None)
    ap.add_argument("--gate-ref", default=None)
    ap.add_argument("--r1-dir", default=str(HERE_R1))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    R, r1sha = load_r1(args.r1_dir)
    R_ = R
    if r1sha != R1_SHA and not args.mock_root:
        print("STOP rescore.py sha %s is not job 1's %s" % (r1sha, R1_SHA), flush=True)
        return 2
    ns = argparse.Namespace(mock_root=args.mock_root, gate_ref=args.gate_ref, fullfit_dir=None, items="core")
    cfg = R.make_cfg(ns)
    out_root = Path(args.out) if args.out else (Path(args.mock_root) / "r1_rescore2" if args.mock_root else
                                                R.HOME / "r1_rescore2")
    if not cfg.mock and not cfg.job:
        print("STOP run through sbatch (no SLURM_JOB_ID); nothing written", flush=True)
        return 2
    t0 = time.time()
    wr = R.Writer(out_root)
    doc = wr.doc
    doc.update(label=LAB2, status="running", job_id=cfg.job or "none", mock=cfg.mock, r1_sha256=r1sha,
               script_sha256=hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest(),
               started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), python=sys.version.split()[0],
               numpy=np.__version__, pandas=pd.__version__,
               seeds={"bootstrap": R.SEED_BOOT, "lmm_regenerated": R.SEED_LMM, "comparators": SEED_CMP,
                      "pit": R.SEED_PIT})

    def write_summary():
        m = wr.merged() if hasattr(wr, "merged") else doc
        wr._atomic("rescore2_out.json", json.dumps(m, sort_keys=True, separators=(",", ":")) + "\n")
        wr._atomic("rescore2_summary.txt", summary(R, m))

    def fail(msg):
        doc["status"] = "STOP: " + msg
        doc["seconds"] = round(time.time() - t0, 1)
        write_summary()
        print("STOP", msg, flush=True)
        return 2

    def run_item(name, fn):
        ti = time.time()
        try:
            res = fn()
        except (R.Stop, SystemExit) as e:
            res = "UNAVAILABLE: " + R.sanitize(e)
        except Exception as e:
            res = "ERROR: %s: %s" % (type(e).__name__, R.sanitize(e))
        try:
            wr.write_item(name, res)
        except R.Stop as e:
            wr.write_item(name, "WITHHELD: " + R.sanitize(e))
        doc["status"] = "running; last item finished: " + name
        write_summary()
        print("ITEM_STATUS %s %s %.1f s" % (name, R.item_state(res), time.time() - ti), flush=True)

    try:
        R.preflight(cfg)
        ctx = R.load_context(cfg)
        notes = {}
        folds = {}
        for f in R.PRIMARY + R.EXPLORATORY:
            tl = time.time()
            root = cfg.hold / ("fold_%02d_ho" % f)
            sd = "score" if f in R.PRIMARY else ("score_sens" if (root / "score_sens").exists() else "score")
            try:
                fo = R.load_fold(f, cfg, ctx, sd)
            except (R.Stop, SystemExit) as e:
                if f in R.PRIMARY:
                    return fail("fold_%d: %s" % (f, R.sanitize(e)))
                notes["fold_%d" % f] = "UNAVAILABLE: " + R.sanitize(e)
                continue
            if f in R.PRIMARY and fo["reg"].get("target_scores_match") is False:
                return fail("fold_%d per-target scores differ from target_scores.csv" % f)
            folds[f] = extend_fold(R, f, fo, cfg, ctx, notes)
            print("LOAD_STATUS fold_%d done %.1f s" % (f, time.time() - tl), flush=True)
        rng = np.random.default_rng(R.SEED_PIT)
        for f in R.PRIMARY + R.EXPLORATORY:
            if f in folds:
                folds[f]["df"]["V"] = rng.uniform(size=len(folds[f]["df"]))
                R.add_pit(folds[f]["df"])
                add_pit_new(folds[f]["df"])
        primary = R.Pool("primary", [folds[f]["df"] for f in R.PRIMARY])
        gate = R.item_gate(cfg, primary, cfg.gate_ref)
        doc["gate"] = gate
        print("GATE", "PASS" if gate["pass"] else "FAIL", gate["max_abs_diff"], flush=True)
        if not gate["pass"]:
            return fail("reproduction gate failed")
        chk = {"lmm_reproduction_max_abs": max(max(v.values()) for k2, v in notes.items()
                                               if k2.endswith("_lmm_reproduction_max_abs")),
               "lmm_draws_regenerated_crps_max_abs": max(v for k2, v in notes.items()
                                                         if k2.endswith("_regenerated_crps_max_abs"))}
        chk["pass"] = bool(chk["lmm_reproduction_max_abs"] < 1e-6 and chk["lmm_draws_regenerated_crps_max_abs"] < 1e-9)
        doc["checks"] = chk
        doc["notes"] = notes
        print("CHECKS", json.dumps(chk), flush=True)
        if not chk["pass"]:
            return fail("job 1 LMM not reproduced by the general EM or its draws not regenerated")
        write_summary()
        pools = {"primary_folds_1_3_4": (primary, R.PRIMARY)}
        if all(f in folds for f in R.EXPLORATORY):
            pools["exploratory_five_fold"] = (R.Pool("five", [folds[f]["df"] for f in R.PRIMARY + R.EXPLORATORY]),
                                              R.PRIMARY + R.EXPLORATORY)
        R.FORECASTERS = R.FORECASTERS + (("lmm_cov", "lc", False), ("popref", "pr", False))
        try:
            lab, tcol = exam_state_labels(R, cfg, ctx)
            lab_err = None
        except (R.Stop, Exception) as e:
            lab, lab_err = None, "UNAVAILABLE: " + R.sanitize(e)
        Lk = folds[R.PRIMARY[0]]["L"]
        for pname, (pool, order) in pools.items():
            wr.write_item("pool__%s__meta" % pname, {"folds": ",".join("fold_%d" % f for f in order),
                                                     "n_targets": len(pool.df), "n_participants": pool.P})
            items = (("C3_levels", lambda: item_levels(R, pool)),
                     ("C4_widths", lambda: R.item_widths(pool)),
                     ("C4_discrete", lambda: R.item_discrete(pool)),
                     ("C4_release", lambda: R.item_release(pool, {f: folds[f]["df"] for f in R.PRIMARY}
                                                           if pname.startswith("primary") else None)),
                     ("C4_participant_weighted", lambda: R.item_pweight(pool)),
                     ("C5_crps_diff", lambda: item_crps_diff(R, pool)),
                     ("C6_events_single", lambda: item_events_single(R, pool)),
                     ("C7_moca_crossing_reversal", lambda: item_moca_cross(R, pool, folds, order)),
                     ("C8_exam_state", (lambda: item_exam_state(R, pool, lab)) if lab is not None else
                      (lambda: lab_err)),
                     ("C9_ipcw", lambda: item_ipcw(R, pool, folds, order, ctx)),
                     ("C10_converters", lambda: item_converters(R, pool, ctx)),
                     ("C11_floor", lambda: item_zeros(R, pool, Lk)),
                     ("C12_energy", lambda: item_energy(R, pool, folds, order)))
            for item, fn in items:
                run_item("pool__%s__%s" % (pname, item), fn)
        doc["status"] = "COMPLETE"
        doc["seconds"] = round(time.time() - t0, 1)
        write_summary()
        print("COMPLETE seconds", doc["seconds"], flush=True)
        return 0
    except R.Stop as e:
        return fail(str(e))


if __name__ == "__main__":
    raise SystemExit(main())
