#!/usr/bin/env python3
"""R2 exploratory job 7 (X7), SYMPHONY v2, 2026-12-03. EXPLORATORY (dagger): added after the forecasts were scored,
in answer to the npj Digital Medicine review (QUESTIONS_X7_npj_review_2026-12-03.md, readings fixed in
ADDENDUM_X7_2026-12-03.md before any number). No refit of the twin, no SBC. The GQ executable of record is the only
Stan program that runs. Imports jobs 1 to 5 (rescore.py ... rescore5.py) for every loading, scoring, bootstrap,
release, partition and simulator line, and adds:
  G0  job 4's Gate 0 (primary pool) and the twin class coverage and fair-CRPS difference of job 197802 (tolerance
      0.0001); the five-fold pool against job 2's C4_release (for Q7)
  Q2  each target forecast on its own grid from the origin (NumPy forward simulator of model.stan, checked by G2)
  Q3  coverage by steps between origin and target on the grid of record
  Q4  divergent transitions among the 400 thinned draws of record; class coverage without them
  Q6  test participants with and without a target after the origin
  Q7  joint rule over the five-fold pool (job 4's item_x3 on all five folds)
  Q8  twin against the LMM with covariates by observed history before the origin
  Q9  a multivariate mixed model of the three scores (correlated random intercepts and slopes), scored like the rest
Q1, Q5 and Q10 are answered from the records of jobs 1, 2 and 4 (part 1, computed before this job).
Writes only to r1_rescore7/ and /scratch/<jobid>/; never deletes; aggregates only; job 1's privacy check on every
item; cells with fewer than 10 participants suppressed."""
import argparse, hashlib, json, math, os, subprocess, sys, time
sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
import pandas as pd

HOME = Path("/mnt/std-pool/homedirs/ahemedan")
DIRS = {"r1": HOME / "r1_rescore", "r2": HOME / "r1_rescore2", "r3": HOME / "r1_rescore3", "r4": HOME / "r1_rescore4",
        "r5": HOME / "r1_rescore5"}
OUT_ROOT = HOME / "r1_rescore7"
REC_SHA = {"rescore.py": "978fc1a298f0445608caac1bf12077479bca4dd3319a5d55f87c87196cc2cba2",
           "rescore2.py": "750f3c2d2a184146555040604eb7848749f6216d482054620108c493074ceacf",
           "rescore3.py": "cec48fe19e3780bdf8e7e332091acc66190757559162f0167d2d60d7ce61c50b",
           "rescore4.py": "d9d00a62245a511c5f2dca98ebf647b57775f76410f03990ebf6be3f0ffa4b8c",
           "rescore5.py": "0738f8ba2dd69b70631e868f671f5ed73c8fd733d00f38224b5ecb6be6cf799f",
           "rescore_out.json": "431af89884a0d16f6c66d534c038203065ce4de677b698317846619700a34a7c",
           "rescore2_out.json": "31136e0d3cff6ab41966b3cd700b785271d2b926441f2872289f2d757dc99cc2",
           "rescore4_out.json": "0682cea4ba06b0cc5b787d54368cb77c254869ea7c71a841d9f0fed8b18fffc2",
           "pooled_scores.json": "195ac89ff751d6800b11ae4bd91100d28d3e02b5c7d5d63c5558be39f2a89025"}
SPEC = {"QUESTIONS_X7_npj_review_2026-12-03.md": "a3720d8b177519eae090fc07e50741c4f4e8dccca8c32d59fd008f966a0f555a",
        "ADDENDUM_X7_2026-12-03.md": "00dc19f0b267a225f31fcbda05aa7ba9b2ef9740c9b76db7c72425ba62b9a9e7"}
LAB = ("EXPLORATORY (dagger): added after the forecasts were scored; R2 job 7 (X7, npj review); no refit of the twin,"
       " no SBC; the GQ executable of record on stored draws; aggregates only")
SEED_SIM7, SEED_MV = 20261203, 20261204
G0_TOL, G2_TOL = 1e-4, 0.01
CANDIDATES = (("draw 30, 60, ..., 1500 of each chain", lambda n: (n + 1) % 30 == 0),
              ("draw 1, 31, ..., 1471 of each chain", lambda n: n % 30 == 0),
              ("last 50 draws of each chain", lambda n: n >= 1450))
QPAR = (("a.1", "MDS-UPDRS-III link offset a[1]"), ("b.1", "MDS-UPDRS-III link slope b[1]"),
        ("sigma_xi.1", "motor process noise sigma_xi[1]"), ("sigma_obs.1", "motor measurement scale sigma_obs[1]"))
SNAME = {"UPDRS-III": "MDS-UPDRS-III", "MoCA": "MoCA", "SCOPA-AUT": "SCOPA-AUT"}
WNAME = {"all": "all horizons", "2y": "about 2 years"}
WINDOWS = ("all", "2y")
FNAME = {"twin": "twin", "lmm": "LMM", "lmm_cov": "LMM with covariates", "popref": "population reference",
         "locf": "LOCF"}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def joint(c, lo, d, dhi):
    if lo >= 0.90 and dhi < 0:
        return "released"
    if c >= 0.90 and d < 0:
        return "released with caution"
    return "withheld"


def set_col(pool, f, name, values):
    """Copy a per-target array of fold f (indexed by q) into the pooled frame."""
    m = (pool.df["fold"] == f).to_numpy()
    if name not in pool.df:
        pool.df[name] = np.nan
    qq = pool.df.loc[m, "q"].to_numpy(int)
    pool.df.loc[m, name] = np.asarray(values, float)[qq]


def ci_diff(R, pool, sa, sb, col_a, col_b=None):
    """Difference of two subset means (different targets), same bootstrap resamples."""
    ea, ba = pool.raw(sa, col_a)
    eb, bb = pool.raw(sb, col_b or col_a)
    d = bb * 0 + ba - bb
    lo, hi = np.nanquantile(d, [0.025, 0.975])
    return [R.r4(ea - eb), R.r4(lo), R.r4(hi)]


def class_rows(R, pool, pre, extra=()):
    """Per class and window: coverage [C_lo, hi], 50% coverage, mean 95% width, D (fair CRPS minus LOCF, comparison
    set) and both verdicts. extra: further per-target columns reported as means."""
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
                r = {"n_targets": len(s), "n_part": R.npart(s), "c95": [R.r4(est), R.r4(lo), R.r4(hi)],
                     "c50": pool.boot(s, pre + "_c50"), "w95": pool.boot(s, pre + "_w95"),
                     "D": [R.r4(d), R.r4(dlo), R.r4(dhi)], "verdict": R.verdict(est, lo),
                     "joint_verdict": joint(est, lo, d, dhi)}
                for c in extra:
                    r[c.replace(pre + "_", "")] = pool.boot(s, c)
                out[key] = r
    return out


def verdict_changes(base, alt):
    ch = []
    for key, b in base.items():
        a = alt.get(key)
        if not isinstance(b, dict) or not isinstance(a, dict) or "verdict" not in b or "verdict" not in a:
            continue
        if a["verdict"] != b["verdict"]:
            ch.append("%s coverage rule: %s -> %s" % (key, b["verdict"], a["verdict"]))
        if a["joint_verdict"] != b["joint_verdict"]:
            ch.append("%s joint rule: %s -> %s" % (key, b["joint_verdict"], a["joint_verdict"]))
    return ch


# ================================================================================================ G0
def g0_x7(R, R4, primary, r4out):
    """Twin C and D (fair) per class and window against job 197802; twin mean fair CRPS per class reported."""
    mine = R4.item_x3(R, primary, {})["rows"]
    ref = r4out["X3_coverage_and_skill"]["rows"]
    worst, n, rows = 0.0, 0, []
    for key, r in sorted(ref.items()):
        if not key.startswith("twin|"):
            continue
        m = mine.get(key)
        if not isinstance(r, dict) or "C" not in r:
            continue
        for fld in ("C", "D_fair"):
            for a, b in zip(m[fld], r[fld]):
                worst = max(worst, abs(float(a) - float(b)))
                n += 1
    fc = {}
    for k, name in R.ENDPOINTS.items():
        for cname in ("PD", "Prodromal"):
            s = R.pick(primary.df, k, R.COHORTS[cname], "all")
            fc["%s|%s|all" % (name, cname)] = primary.boot(s, "tw_fcrps")
    return {"check": "twin 95% coverage and fair-CRPS difference from LOCF, 12 cells, against job 197802"
                     " (rescore4_out.json); tolerance 0.0001", "numbers_compared": n, "max_abs_diff": worst,
            "pass": bool(n > 0 and worst <= G0_TOL), "twin_mean_fair_crps_all_horizons": fc}


# ================================================================================================ 400 draws of record
def thin_select(R, root, out_csv, keep):
    """rescore.thin2000's loop with another keep rule (same header, adaptation block and draw count checks)."""
    files = R.chain_files(root)
    if len(files) != 8:
        raise R.Stop("fold has a chain count other than 8")
    header0, first, kept = None, True, []
    with open(out_csv, "w") as out:
        for p in files:
            c = R.chain_id(p)
            header, n = None, 0
            with open(p) as f:
                for line in f:
                    if header is None:
                        if line.startswith("#"):
                            if first:
                                out.write(line)
                            continue
                        header = line
                        if first:
                            header0 = header
                            out.write(line)
                        elif header != header0:
                            raise R.Stop("header differs between chains")
                        continue
                    if line.startswith("#") or not line.strip():
                        if first and n == 0:
                            out.write(line)
                        continue
                    if keep(n):
                        out.write(line)
                        kept.append((c, n))
                    n += 1
            if n != 1500:
                raise R.Stop("a chain has a draw count other than 1500")
            first = False
    return kept, header0.rstrip("\n").split(",")


def identify_400(R, cfg, fo, scr):
    """Find the thinning that reproduces the stored 400 forecast draws exactly with the GQ of record."""
    d = scr / ("x7_fold_%02d" % fo["fold"])
    d.mkdir(parents=True, exist_ok=True)
    tried = []
    for j, (label, keep) in enumerate(CANDIDATES):
        thin = d / ("thin400_c%d.csv" % j)
        gq = d / ("gq400_c%d.csv" % j)
        kept, header = thin_select(R, fo["root"], thin, keep)
        if len(kept) != 400:
            tried.append({"rule": label, "draws": len(kept), "match": False})
            continue
        cmd = [str(cfg.gq), "generate_quantities", "fitted_params=%s" % thin, "data",
               "file=%s" % (fo["root"] / "stan_data_targets.json"), "output", "file=%s" % gq, "random",
               "seed=%d" % R.SEED_GQ]
        with open(d / ("gq_console_c%d.txt" % j), "w") as con:
            rc = subprocess.run(cmd, stdout=con, stderr=subprocess.STDOUT, cwd=str(d)).returncode
        if rc != 0:
            tried.append({"rule": label, "gq_exit": "non-zero", "match": False})
            continue
        D = R.read_gq(gq, fo["n_tgt"])
        dev = float(np.max(np.abs(D - fo["draws"]))) if D.shape == fo["draws"].shape else float("inf")
        tried.append({"rule": label, "max_abs_diff_vs_gq_ho": dev, "match": dev == 0.0})
        print("ID400 fold_%d rule %d max_abs_diff %s" % (fo["fold"], j, dev), flush=True)
        if dev == 0.0:
            return {"thin": thin, "header": header, "kept": kept, "rule": label, "tried": tried, "how": "exact"}
    return {"thin": None, "tried": tried}


def identify_stat(R, R5, fo, Fd, scr, ident):
    """Fallback when no thinning reproduces the stored draws exactly: for each candidate, the location of every
    target under each candidate draw (posterior innovations, grid of record) is correlated, draw by draw across
    targets, with the stored forecast draws (both standardised per target). The stored rows are those of the
    candidate whose mean correlation is at least 0.05 and at least five times that of every other candidate."""
    d = scr / ("x7_fold_%02d" % fo["fold"])
    Y = fo["draws"]
    A = (Y - Y.mean(0)) / np.maximum(Y.std(0), 1e-12)
    scores = []
    for j, (label, keep) in enumerate(CANDIDATES):
        thin = d / ("thin400_c%d.csv" % j)
        if not thin.exists():
            scores.append(None)
            continue
        par = R5.read_params(thin, Fd.P, [i + 1 for i in Fd.parts], Fd.steps_needed())
        if par["D"] != Y.shape[0]:
            scores.append(None)
            continue
        _, MU = R5.simulate(Fd, par, 0, np.random.default_rng(1), need_mu=True)
        B = (MU - MU.mean(0)) / np.maximum(MU.std(0), 1e-12)
        r = float(np.mean(np.sum(A * B, 1) / np.sqrt(np.sum(A * A, 1) * np.sum(B * B, 1))))
        scores.append(r)
        print("ID400STAT fold_%d rule %d mean_row_correlation %.4f" % (fo["fold"], j, r), flush=True)
        del par, MU
    ident["row_correlation"] = [None if v is None else round(v, 4) for v in scores]
    good = [(v, j) for j, v in enumerate(scores) if v is not None]
    good.sort(reverse=True)
    if good and good[0][0] >= 0.05 and all(abs(v) <= good[0][0] / 5 for v, _ in good[1:]):
        j = good[0][1]
        thin = d / ("thin400_c%d.csv" % j)
        with open(thin) as f:
            header = next(l for l in f if not l.startswith("#")).rstrip("\n").split(",")
        ident.update(thin=thin, header=header, rule=CANDIDATES[j][0], how="statistical (row correlation)")
    return ident


def read_cols(thin, header, names):
    col = {n: j for j, n in enumerate(header)}
    idx = [col.get(n) for n in names]
    rows = []
    with open(thin) as f:
        seen = False
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            if not seen:
                seen = True
                continue
            v = line.rstrip("\n").split(",")
            rows.append([float(v[j]) if j is not None else np.nan for j in idx])
    return np.array(rows, float), [n for n, j in zip(names, idx) if j is None]


# ================================================================================================ simulator (Q2)
def sim7(R5, F, par, mode, rng):
    """mode post: grid of record, posterior innovations (the G2 check); fresh: grid of record, fresh innovations after
    the origin; own: each target on its own grid from the origin, n = ceil(8 days / 1461) equal steps, fresh
    innovations, branching from the origin state (other targets ignored)."""
    D = par["D"]
    Y = np.empty((D, len(F.df)))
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
            s = R5.step(s, r, C, sxi, float(F.h[base + kk - 1]), par["eps"][base + kk])
        tt = F.times(i)
        t0 = tt[a - 1]
        tg = F.targets[i]
        if mode in ("post", "fresh"):
            state, cur = {}, s
            last = max(z[2] for z in tg)
            for kk in range(a, last):
                e = par["eps"][base + kk] if mode == "post" else rng.standard_normal((D, 3))
                cur = R5.step(cur, r, C, sxi, float(F.h[base + kk - 1]), e)
                state[kk + 1] = cur
            for q, k, nd in tg:
                mu, sig, L, U = R5.obs_loc_scale(state[nd][:, k - 1], k, float(F.oledd[q]), par, F.tgt)
                Y[:, q] = R5.obs_draw(mu, sig, L, U, cens[k - 1], rng)
        else:
            for q, k, nd in tg:
                Lh = float(tt[nd - 1] - t0)
                m = max(R5.n_sub(Lh, 8), 1)
                cur = s
                for _ in range(m):
                    cur = R5.step(cur, r, C, sxi, Lh / m, rng.standard_normal((D, 3)))
                mu, sig, L, U = R5.obs_loc_scale(cur[:, k - 1], k, float(F.oledd[q]), par, F.tgt)
                Y[:, q] = R5.obs_draw(mu, sig, L, U, cens[k - 1], rng)
    return Y


# ================================================================================================ Q3, Q8, Q6
def item_q3(R, pool):
    out = {"note": "steps from the origin node to the target node on the grid of record (target node counted, origin"
                   " not); groups 1, 2 to 3, 4 or more; per score, cohorts pooled, all horizons; difference = group"
                   " 4 or more minus group 1, participant-cluster bootstrap B = 1,000, seed 20261021", "rows": {}}
    df = pool.df
    g = np.where(df["nsteps"] <= 1, "1", np.where(df["nsteps"] <= 3, "2 to 3", "4 or more"))
    df["_grp3"] = g
    for k, name in R.ENDPOINTS.items():
        sub = {gg: df[(df["k"] == k) & (df["_grp3"] == gg)] for gg in ("1", "2 to 3", "4 or more")}
        for gg, s in sub.items():
            out["rows"]["%s|%s" % (name, gg)] = R.SUPP if R.npart(s) < R.MIN_PART else {
                "n_targets": len(s), "n_part": R.npart(s), "c95": pool.boot(s, "tw_c95")}
        a, b = sub["4 or more"], sub["1"]
        out["rows"]["%s|difference 4 or more minus 1" % name] = (
            R.SUPP if min(R.npart(a), R.npart(b)) < R.MIN_PART else {"c95_diff": ci_diff(R, pool, a, b, "tw_c95")})
    return out


def item_q8(R, pool):
    out = {"note": "history = fitted observations of the same score before the origin, per participant; groups 0 (if"
                   " present), 1, 2 to 3, 4 or more; second comparison: targets whose score was missing at the last"
                   " fitted node while another score was observed there; twin minus LMM with covariates, 95% coverage"
                   " and fair CRPS, paired per target, participant-cluster bootstrap B = 1,000, seed 20261021; rule"
                   " of the specification: the shared state helps where history is sparse only if the upper bound of"
                   " the twin's fair-CRPS difference is below zero in group 1", "rows": {}, "rule_group_1": {}}
    df = pool.df
    df["_dc95"] = df["tw_c95"] - df["lc_c95"]
    df["_dcrps"] = df["tw_fcrps"] - df["lc_fcrps"]
    df["_grp8"] = np.where(df["nhist"] == 0, "0", np.where(df["nhist"] == 1, "1",
                                                           np.where(df["nhist"] <= 3, "2 to 3", "4 or more")))
    for k, name in R.ENDPOINTS.items():
        sets = [(gg, df[(df["k"] == k) & (df["_grp8"] == gg)]) for gg in ("0", "1", "2 to 3", "4 or more")]
        sets.append(("missing at the last fitted node, another score observed",
                     df[(df["k"] == k) & (df["miss_last"] == 1.0)]))
        for gg, s in sets:
            key = "%s|%s" % (name, gg)
            if R.npart(s) < R.MIN_PART:
                out["rows"][key] = R.SUPP if len(s) else {"n_targets": 0}
                continue
            r = {"n_targets": len(s), "n_part": R.npart(s), "c95_twin": pool.boot(s, "tw_c95"),
                 "c95_lmm_cov": pool.boot(s, "lc_c95"), "c95_diff": pool.boot(s, "_dc95"),
                 "fair_crps_twin": pool.boot(s, "tw_fcrps"), "fair_crps_lmm_cov": pool.boot(s, "lc_fcrps"),
                 "fair_crps_diff": pool.boot(s, "_dcrps")}
            out["rows"][key] = r
            if gg == "1":
                out["rule_group_1"][name] = {"upper_bound": r["fair_crps_diff"][2],
                                             "upper_bound_below_zero": bool(r["fair_crps_diff"][2] < 0)}
    return out


def smd_cont(a, b):
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if a.size < 2 or b.size < 2:
        return None
    sp = math.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    return None if sp == 0 else (a.mean() - b.mean()) / sp


def smd_bin(p1, p0):
    v = (p1 * (1 - p1) + p0 * (1 - p0)) / 2
    return None if v <= 0 else (p1 - p0) / math.sqrt(v)


def item_q6(R, R3, ctx, folds, mock):
    grp, gsum = R3.read_partition_of_record(R, ctx)
    b = ctx.baseline.drop_duplicates("patno").set_index("patno").reindex(ctx.participants)
    coh = np.where((b["cohort"].astype(str) == R.PRO).to_numpy(), R.PRO, R.PD)
    sex = pd.to_numeric(b["sex"], errors="coerce").to_numpy(float) if "sex" in b.columns else np.full(len(coh), np.nan)
    rows = []
    for f in R.PRIMARY:
        fo = folds[f]
        obs = fo["obs"]
        kept = obs[obs["test"]]
        withtg = set(int(i) for i in fo["df"]["i"])
        last_t = kept.groupby("i")["t"].max()
        nvis = kept.groupby("i")["t"].nunique()
        first = kept.sort_values("t").groupby(["i", "k"])["y"].first()
        for i in sorted(fo["test_index"]):
            rows.append({"i": i, "with": int(i) in withtg, "cohort": coh[i], "age": float(ctx.age[i]),
                         "male": float(sex[i] == 1) if np.isfinite(sex[i]) else np.nan,
                         "fu": float(last_t.get(i, np.nan)), "nvis": float(nvis.get(i, 0)),
                         "y1": float(first.get((i, 1), np.nan)), "y2": float(first.get((i, 2), np.nan)),
                         "y3": float(first.get((i, 3), np.nan)), "site": grp[i]})
    P = pd.DataFrame(rows)
    out = {"note": "test participants of folds 1, 3 and 4; with a target = at least one target after the origin in"
                   " any score; age at the first visit (age_baseline_years); follow-up before the origin = time of"
                   " the last fitted visit; visits before the origin = fitted visits with at least one score; first"
                   " score = first fitted value; site group from the partition of record; median [quartiles] or"
                   " share; standardised difference with target minus without (pooled SD; proportion formula for"
                   " shares; each site group against the rest)", "partition": {"matches_expected": gsum.get(
                       "matches_expected")}, "cohorts": {}}
    labels = (("age", "age at first visit, years"), ("fu", "years of follow-up before the origin"),
              ("nvis", "visits before the origin"), ("y1", "first MDS-UPDRS-III"), ("y2", "first MoCA"),
              ("y3", "first SCOPA-AUT"))
    for cname, cl in (("PD", R.PD), ("Prodromal", R.PRO)):
        sub = P[P["cohort"] == cl]
        A, B = sub[sub["with"]], sub[~sub["with"]]
        cell = {"n_with": R.cnt(len(A)), "n_without": R.cnt(len(B)), "rows": {}}
        if len(A) < R.MIN_PART or len(B) < R.MIN_PART:
            cell["suppressed"] = True
            out["cohorts"][cname] = cell
            continue
        for c, lab in labels:
            a, bb = A[c].to_numpy(float), B[c].to_numpy(float)
            fa, fb = a[np.isfinite(a)], bb[np.isfinite(bb)]
            q = lambda x: [R.r4(v) for v in np.quantile(x, [0.5, 0.25, 0.75])] if x.size >= R.MIN_PART else "<10"
            sm = smd_cont(a, bb)
            cell["rows"][lab] = {"with_median_q1_q3": q(fa), "with_n": R.cnt(fa.size), "without_median_q1_q3": q(fb),
                                 "without_n": R.cnt(fb.size), "smd": R.r4(sm) if sm is not None else None}
        a, bb = A["male"].to_numpy(float), B["male"].to_numpy(float)
        fa, fb = a[np.isfinite(a)], bb[np.isfinite(bb)]
        if fa.size >= R.MIN_PART and fb.size >= R.MIN_PART:
            sm = smd_bin(fa.mean(), fb.mean())
            cell["rows"]["male, share"] = {"with": R.r4(fa.mean()), "without": R.r4(fb.mean()),
                                           "smd": R.r4(sm) if sm is not None else None}
        for g in sorted(set(P["site"])):
            na, nb = int((A["site"] == g).sum()), int((B["site"] == g).sum())
            lab = "site group %s, share" % g
            if na < R.MIN_PART or nb < R.MIN_PART:
                cell["rows"][lab] = {"suppressed": True, "with_n": R.cnt(na), "without_n": R.cnt(nb)}
                continue
            p1, p0 = na / len(A), nb / len(B)
            sm = smd_bin(p1, p0)
            cell["rows"][lab] = {"with": R.r4(p1), "without": R.r4(p0), "smd": R.r4(sm) if sm is not None else None}
        out["cohorts"][cname] = cell
    return out


# ================================================================================================ Q9 multivariate LMM
def mv_stats(R2, V, rows, keeps, ids):
    """Per participant and score, sufficient statistics of y = X b_k + Z u_k + e, Z = [1, t]."""
    pos = {p: j for j, p in enumerate(ids)}
    n_i = len(ids)
    st = {}
    for k in (1, 2, 3):
        sub = rows[rows["k"] == k]
        pid = sub["i"].map(pos).to_numpy(int)
        t, y = sub["t"].to_numpy(float), sub["y"].to_numpy(float)
        p = len(keeps[k])
        X = (np.vstack([R2.design(V, int(i), tt) for i, tt in zip(sub["i"], t)])[:, keeps[k]] if len(sub)
             else np.zeros((0, p)))
        Z = np.column_stack([np.ones_like(t), t])
        s = {"ZZ": np.zeros((n_i, 2, 2)), "ZX": np.zeros((n_i, 2, p)), "XX": np.zeros((n_i, p, p)),
             "Zy": np.zeros((n_i, 2)), "Xy": np.zeros((n_i, p))}
        np.add.at(s["ZZ"], pid, Z[:, :, None] * Z[:, None, :])
        np.add.at(s["ZX"], pid, Z[:, :, None] * X[:, None, :])
        np.add.at(s["XX"], pid, X[:, :, None] * X[:, None, :])
        np.add.at(s["Zy"], pid, Z * y[:, None])
        np.add.at(s["Xy"], pid, X * y[:, None])
        s["yy"] = np.bincount(pid, weights=y * y, minlength=n_i)
        s["n"] = np.bincount(pid, minlength=n_i).astype(float)
        st[k] = s
    return st


def mv_estep(st, th):
    n_i = st[1]["n"].shape[0]
    A, c = np.zeros((n_i, 6, 6)), np.zeros((n_i, 6))
    rr, logR = np.zeros(n_i), np.zeros(n_i)
    for j, k in enumerate((1, 2, 3)):
        s, b, s2 = st[k], th["beta"][k], th["s2"][k]
        sl = slice(2 * j, 2 * j + 2)
        A[:, sl, sl] = s["ZZ"] / s2
        c[:, sl] = (s["Zy"] - s["ZX"] @ b) / s2
        rr += (s["yy"] - 2 * s["Xy"] @ b + np.einsum("i,nij,j->n", b, s["XX"], b)) / s2
        logR += s["n"] * math.log(s2)
    M = A + np.linalg.inv(th["G"])[None]
    Vb = np.linalg.inv(M)
    bh = np.einsum("nij,nj->ni", Vb, c)
    ld = np.linalg.slogdet(M)[1] + np.linalg.slogdet(th["G"])[1]
    ntot = sum(st[k]["n"] for k in (1, 2, 3))
    ll = -0.5 * float(np.sum(logR + ld + rr - np.einsum("ni,ni->n", c, bh) + ntot * math.log(2 * math.pi)))
    return bh, Vb, ll


def mv_em(st, th0, max_iter=20000, tol=1e-12):
    th = {"beta": {k: v.copy() for k, v in th0["beta"].items()}, "s2": dict(th0["s2"]), "G": th0["G"].copy()}
    ll_old, ll0, drops = -np.inf, None, 0
    for it in range(max_iter):
        bh, Vb, ll = mv_estep(st, th)
        if ll0 is None:
            ll0 = ll
        if ll < ll_old - 1e-8 * (1 + abs(ll_old)):
            drops += 1
        if abs(ll - ll_old) < tol * (1 + abs(ll)):
            break
        ll_old = ll
        for j, k in enumerate((1, 2, 3)):
            s = st[k]
            b = bh[:, 2 * j:2 * j + 2]
            Vkk = Vb[:, 2 * j:2 * j + 2, 2 * j:2 * j + 2]
            beta = np.linalg.solve(s["XX"].sum(0), (s["Xy"] - np.einsum("nji,nj->ni", s["ZX"], b)).sum(0))
            rss = (s["yy"] - 2 * s["Xy"] @ beta - 2 * np.einsum("ni,ni->n", b, s["Zy"])
                   + np.einsum("i,nij,j->n", beta, s["XX"], beta) + 2 * np.einsum("ni,nij,j->n", b, s["ZX"], beta)
                   + np.einsum("ni,nij,nj->n", b, s["ZZ"], b))
            th["beta"][k] = beta
            th["s2"][k] = float((rss + np.einsum("nij,nji->n", s["ZZ"], Vkk)).sum() / s["n"].sum())
        th["G"] = (np.einsum("ni,nj->nij", bh, bh) + Vb).mean(0)
    th.update(iters=it + 1, loglik=ll, loglik_start=ll0, loglik_decreases=drops, converged=bool(it + 1 < max_iter))
    return th


def mv_fold(R, R2, ctx, fo, f, cfg):
    """Fit on the fold's training participants, predict its test targets; returns per-target columns, draws and
    checks."""
    t0 = time.time()
    fit = json.loads((cfg.hold / ("fold_%02d_ho" % f) / "stan_data_fit.json").read_text())
    V = R2.participant_covariates(R, ctx, fit)[0]
    obs, lc = fo["obs"], fo["lc"]
    keeps = {k: lc[k]["keep"] for k in (1, 2, 3)}
    train = obs[~obs["test"]]
    tr_ids = np.array(sorted(train["i"].unique()))
    st = mv_stats(R2, V, train, keeps, tr_ids)
    G0 = np.zeros((6, 6))
    for j, k in enumerate((1, 2, 3)):
        G0[2 * j:2 * j + 2, 2 * j:2 * j + 2] = lc[k]["G"]
    th0 = {"beta": {k: lc[k]["beta"] for k in (1, 2, 3)}, "s2": {k: lc[k]["s2"] for k in (1, 2, 3)}, "G": G0}
    ll_uni = float(sum(lc[k]["loglik"] for k in (1, 2, 3)))
    th = mv_em(st, th0)
    fit_s = time.time() - t0
    # prediction for the test participants with targets
    df = fo["df"]
    kept = obs[obs["test"]]
    te_ids = np.array(sorted(df["i"].unique()))
    st_te = mv_stats(R2, V, kept[kept["i"].isin(set(te_ids))], keeps, te_ids)
    pos = {p: j for j, p in enumerate(te_ids)}
    L, U = fo["L"], fo["U"]
    n = len(df)
    M = R.M_LMM
    out = {k: np.full(n, np.nan) for k in ("mu", "sd", "mu0", "sd0")}
    Dm = np.empty((M, n))
    rng = np.random.default_rng(SEED_MV + f)
    for tag, par in (("0", th0), ("", th)):
        bh, Vb, _ = mv_estep(st_te, par)
        for q in range(n):
            i, k, t = int(df.at[q, "i"]), int(df.at[q, "k"]), float(df.at[q, "t"])
            j = pos[i]
            x = R2.design(V, i, t)[keeps[k]]
            z = np.array([1.0, t])
            sl = slice(2 * (k - 1), 2 * k)
            out["mu" + tag][q] = float(x @ par["beta"][k] + z @ bh[j, sl])
            out["sd" + tag][q] = float(math.sqrt(z @ Vb[j, sl, sl] @ z + par["s2"][k]))
        if tag == "":
            for i in te_ids:
                j = pos[i]
                qs = np.where(df["i"].to_numpy() == i)[0]
                Lc = np.linalg.cholesky(Vb[j] + 1e-12 * np.eye(6))
                B = bh[j][None, :] + rng.standard_normal((M, 6)) @ Lc.T
                for q in qs:
                    k, t = int(df.at[q, "k"]), float(df.at[q, "t"])
                    x = R2.design(V, int(i), t)[keeps[k]]
                    mean = float(x @ par["beta"][k]) + B[:, 2 * (k - 1)] + B[:, 2 * (k - 1) + 1] * t
                    Dm[:, q] = np.clip(mean + math.sqrt(par["s2"][k]) * rng.standard_normal(M), L[k - 1], U[k - 1])
    # check: with the start values (block-diagonal G) the joint predictor is the LMM with covariates
    lcmu = np.array([fo["lcmu"][q][0] for q in range(n)])
    lcsd = np.array([fo["lcmu"][q][1] for q in range(n)])
    chk = {"start_loglik_minus_sum_of_univariate": abs(th["loglik_start"] - ll_uni),
           "start_predictor_vs_lmm_cov_mean_max_abs": float(np.max(np.abs(out["mu0"] - lcmu))),
           "start_predictor_vs_lmm_cov_sd_max_abs": float(np.max(np.abs(out["sd0"] - lcsd)))}
    y = df["y"].to_numpy(float)
    kk = df["k"].to_numpy(int)
    lo_, hi_ = L[kk - 1], U[kk - 1]
    Zq = R2.Z
    ivl = {p: np.clip(out["mu"] + z * out["sd"], lo_, hi_) for p, z in Zq.items()}
    cols = {"mv_c95": ((ivl[0.025] <= y) & (y <= ivl[0.975])).astype(float),
            "mv_c50": ((ivl[0.25] <= y) & (y <= ivl[0.75])).astype(float),
            "mv_w95": ivl[0.975] - ivl[0.025], "mv_crps": R.crps_vec(Dm, y, False), "mv_fcrps": R.crps_vec(Dm, y, True),
            "mv_ae": np.abs(np.clip(out["mu"], lo_, hi_) - y)}
    corr = th["G"] / np.sqrt(np.outer(np.diag(th["G"]), np.diag(th["G"])))
    info = {"fit_seconds": round(fit_s, 1), "training_participants": int(len(tr_ids)), "iterations": th["iters"], "converged": th["converged"],
            "loglik_start": round(th["loglik_start"], 3), "loglik_end": round(th["loglik"], 3),
            "loglik_decreases": th["loglik_decreases"],
            "random_effect_correlation_intercepts_UM_US_MS": [R.r4(corr[0, 2]), R.r4(corr[0, 4]), R.r4(corr[2, 4])],
            "random_effect_correlation_slopes_UM_US_MS": [R.r4(corr[1, 3]), R.r4(corr[1, 5]), R.r4(corr[3, 5])],
            "checks": {k2: float("%.3g" % v) for k2, v in chk.items()}}
    return cols, Dm, info, chk


def energy_rows(R2, fo, f, Dm):
    rows = []
    d = fo["df"]
    span = fo["U"] - fo["L"]
    for (i, t), g in d.groupby(["i", "t"]):
        if len(g) != 3 or sorted(g["k"]) != [1, 2, 3]:
            continue
        g = g.sort_values("k")
        qs = g.index.to_numpy()
        y = g["y"].to_numpy(float) / span
        rows.append({"fold": f, "i": int(i), "cohort": g["cohort"].iloc[0], "h": float(g["h"].iloc[0]),
                     "es_tw": R2.energy(fo["draws"][:, qs] / span, y), "es_mv": R2.energy(Dm[:, qs] / span, y),
                     "es_lc": R2.energy(np.column_stack([fo["lcd"][q] for q in qs]) / span, y)})
    return rows


def event_recs(R, fo, Dm, f):
    """Confirmed worsening within about 2 years (bridge_gate.py block B rules, as job 3): twin from its 400 joint
    draws, multivariate model from its 2,000 joint draws (random effects shared across scores within a draw)."""
    hmax = R.EV_WINDOWS["2y"]
    recs = []
    dfo = fo["df"]
    for i, gi in dfo.groupby("i", sort=True):
        per = {}
        for k in (1, 2):
            gk = gi[gi["k"] == k].sort_values("t")
            if len(gk) < 2 or not np.isfinite(gk["lv"].iloc[0]):
                continue
            lv = float(gk["lv"].iloc[0])
            qidx = gk["q"].to_numpy()
            hh = gk["h"].to_numpy(float)
            co = R.ev_cond(gk["y"].to_numpy(float), lv, k)
            ct = R.ev_cond(np.round(fo["draws"][:, qidx]), lv, k)
            cm = R.ev_cond(np.round(Dm[:, qidx]), lv, k)
            a = np.where(hh[:-1] <= hmax)[0]
            if a.size == 0:
                continue
            per[k] = {"obs": bool(np.any(co[a] & co[a + 1])), "tw": np.any(ct[:, a] & ct[:, a + 1], axis=1),
                      "mv": np.any(cm[:, a] & cm[:, a + 1], axis=1)}
        if not per:
            continue
        r = {"i": i, "cohort": str(gi["cohort"].iloc[0]), "fold": f}
        for k, tag in ((1, "m"), (2, "c")):
            if k in per:
                r["ev_" + tag] = float(per[k]["obs"])
                r["ptw_" + tag] = float(per[k]["tw"].mean())
                r["pmv_" + tag] = float(per[k]["mv"].mean())
        ks = sorted(per)
        r["ev_x"] = float(any(per[k]["obs"] for k in ks))
        r["ptw_x"] = float(np.mean(np.any(np.vstack([per[k]["tw"] for k in ks]), axis=0)))
        r["pmv_x"] = float(np.mean(np.any(np.vstack([per[k]["mv"] for k in ks]), axis=0)))
        recs.append(r)
    return recs


def item_q9(R, R2, R3, pool, folds, infos, erows, recs, mock):
    out = {"note": "multivariate mixed model per primary fold: the three scores jointly, random intercept and slope per"
                   " score with an unstructured 6 x 6 covariance, score-specific residual variance, the fixed effects"
                   " of the LMM with covariates (its covariates and cohort term, its kept columns), maximum likelihood"
                   " by EM started at the LMM with covariates; prediction conditional on all scores observed before"
                   " the origin; 2,000 joint draws per participant (random effects shared across a participant's"
                   " targets within a draw, one residual per target), clipped to each scale's range; 95% and 50%"
                   " intervals from the normal predictive clipped to the range, as the LMM with covariates; CRPS from"
                   " the draws; energy score over the three scores at visits where all three were observed (each score"
                   " divided by its range); confirmed worsening within about 2 years by job 3's rules", "folds": infos,
           "classes": {}, "energy": {}, "events": {}}
    for pre in ("tw", "lc", "mv"):
        extra = ("%s_crps" % pre, "%s_fcrps" % pre, "%s_ae" % pre)
        out["classes"][{"tw": "twin", "lc": "lmm_cov", "mv": "multivariate"}[pre]] = class_rows(R, pool, pre, extra)
    e = pd.DataFrame(erows)
    if len(e):
        e["pp"] = e["i"].map({p: n for n, p in enumerate(pool.parts)})
        for cname, coh in R.COHORTS.items():
            for w in WINDOWS:
                s = e if coh is None else e[e["cohort"] == coh]
                if w != "all":
                    lo, hi = R.WIN[w]
                    s = s[(s["h"] >= lo) & (s["h"] <= hi)]
                key = "%s|%s" % (cname, w)
                if s["i"].nunique() < R.MIN_PART:
                    out["energy"][key] = R.SUPP
                    continue
                s = s.copy()
                s["_d"] = s["es_tw"] - s["es_mv"]
                s["_d2"] = s["es_mv"] - s["es_lc"]
                out["energy"][key] = {"n_visits": len(s), "n_part": int(s["i"].nunique()),
                                      "es_twin": pool.boot(s, "es_tw"), "es_multivariate": pool.boot(s, "es_mv"),
                                      "es_lmm_cov_independent": pool.boot(s, "es_lc"),
                                      "diff_twin_minus_multivariate": pool.boot(s, "_d"),
                                      "diff_multivariate_minus_lmm_cov_independent": pool.boot(s, "_d2")}
    er = pd.DataFrame(recs)
    pos = {p: n for n, p in enumerate(pool.parts)}
    for tag, ename in R3.EV_TAGS:
        for cname in ("all", "PD", "Prodromal"):
            s = R3.subset(er, tag, cname, R)
            c = R3.cell_vs(R, s, pool, pos, tag, "pmv_" + tag)
            out["events"]["%s|2y|%s" % (ename, cname)] = {k.replace("lmm_cov", "multivariate"): v for k, v in c.items()}
    ref = R3.REC_EVENT.get("composite|2y|all")
    got = out["events"].get("composite|2y|all", {})
    out["event_check"] = {"twin composite 2y all, n and events and AUC (3 decimals) equal job 3's record": (
        bool(isinstance(got.get("auc_twin"), list) and got.get("n") == ref[0] and got.get("events") == ref[1]
             and round(got["auc_twin"][0], 3) == ref[2]) if not mock else "mock: not compared")}
    return out


# ================================================================================================ report
def F(v):
    return "%.4f" % v if isinstance(v, (int, float)) and v is not None else ("-" if v is None else str(v))


def C(c):
    if not isinstance(c, list):
        return str(c)
    return "%s [%s, %s]" % (F(c[0]), F(c[1]), F(c[2]))


def cls_name(key):
    p = key.split("|")
    return "%s, %s, %s" % (SNAME.get(p[0], p[0]), p[1], WNAME.get(p[2], p[2])) if len(p) == 3 else key


def report(doc, mg, sha7):
    L = ["# X7: answers to the npj review questions, part 2 (R2 exploratory job 7)", "",
         "Label: %s." % LAB, "",
         "Job id: %s. Status: %s. Seconds: %s. Mock: %s." % (doc.get("job_id"), doc.get("status"), doc.get("seconds"),
                                                             doc.get("mock")),
         "Script rescore7.py sha256 `%s`. Specification and addendum sha256: %s. Python %s, numpy %s, pandas %s."
         % (sha7, ", ".join("`%s` %s" % (k, v[:12]) for k, v in SPEC.items()), doc.get("python"), doc.get("numpy"),
            doc.get("pandas")),
         "Code commit: none; the pipeline of record is the cluster working copy (HEAD and status printed above this"
         " report) plus the scripts hashed here (addendum G-a).", "",
         "Q1, Q5 and Q10 were answered from the records before this job: `X7_ANSWERS_PART1_Q1_Q5_Q10.md`.", ""]
    g0 = mg.get("G0_reproduction") or {}
    L += ["## Gate 0", "", "| | check | value of record | reproduced |", "|---|---|---|---|"]
    for r in g0.get("rows", []):
        L.append("| %s | %s | %s | %s |" % ("PASS" if r["pass"] else "FAIL", r["check"], r["value_of_record"],
                                            r["reproduced"]))
    x = g0.get("x7")
    if x:
        L += ["", "%s: %s numbers, largest absolute difference %s: **%s**." % (x["check"], x["numbers_compared"],
                                                                              x["max_abs_diff"],
                                                                              "PASS" if x["pass"] else "FAIL")]
    five = g0.get("five_fold")
    if five:
        L += ["", "Five-fold pool against job 2 (C4_release, every cell): %s." % json.dumps(five)]
    L.append("")
    # Q2
    q2 = mg.get("Q2_own_grid")
    L += ["## Q2. Each target on its own grid", ""]
    if not q2 or "G2" not in q2 or "unavailable" in q2:
        L += [json.dumps(q2) if q2 else "(not computed)", ""]
    else:
        L += [q2["note"], "", "Draws: %s. G2 (simulator on the grid of record with the posterior innovations against"
              " the GQ of record, 95%% coverage per class): largest difference %s, tolerance %s: **%s**." % (
                  json.dumps(q2.get("draws")), q2["G2"]["max_abs_diff"], G2_TOL, "PASS" if q2["G2"]["pass"] else "FAIL"),
              "", "| class | grid | C95 [lo, hi] | mean 95% width | C50 | D fair [lo, hi] | coverage rule | joint rule |",
              "|---|---|---|---|---|---|---|---|"]
        for key in q2["classes"]["record"]:
            for g, lab in (("record", "grid of record (GQ)"), ("record_fresh", "grid of record, simulator"),
                           ("own", "own grid, simulator")):
                r = q2["classes"].get(g, {}).get(key)
                if not isinstance(r, dict) or "c95" not in r:
                    L.append("| %s | %s | suppressed | | | | | |" % (cls_name(key), lab))
                    continue
                L.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (cls_name(key), lab, C(r["c95"]), C(r["w95"]),
                                                                        C(r["c50"]), C(r["D"]), r["verdict"],
                                                                        r["joint_verdict"]))
        L += ["", "Difference own grid minus grid of record (paired per target):", "",
              "| class | C95 difference [lo, hi] | width difference [lo, hi] |", "|---|---|---|"]
        for key, r in q2["differences"].items():
            L.append("| %s | %s | %s |" % (cls_name(key), C(r.get("c95_diff")), C(r.get("w95_diff"))))
        L += ["", "Verdict changes, own grid against the grid of record: %s." % (
            "; ".join(q2["verdict_changes"]) if q2["verdict_changes"] else "none"),
              "Rule of the specification (the paper may say the grid does not drive the verdicts only if no verdict"
              " changes): %s." % ("met" if not q2["verdict_changes"] else "not met"),
              "Verdict changes, own grid against the grid of record with the same simulator (fresh innovations after"
              " the origin): %s." % ("; ".join(q2["verdict_changes_own_vs_record_grid_same_simulator"])
                                     if q2["verdict_changes_own_vs_record_grid_same_simulator"] else "none"), ""]
    # Q3
    q3 = mg.get("Q3_steps")
    L += ["## Q3. Coverage by steps between origin and target", ""]
    if q3:
        L += [q3["note"], "", "| score | steps | targets | participants | C95 [lo, hi] |", "|---|---|---|---|---|"]
        for key, r in q3["rows"].items():
            s, g = key.split("|")
            if isinstance(r, dict) and "c95_diff" in r:
                L.append("| %s | %s | | | %s |" % (SNAME[s], g, C(r["c95_diff"])))
            elif isinstance(r, dict) and "c95" in r:
                L.append("| %s | %s | %s | %s | %s |" % (SNAME[s], g, r["n_targets"], r["n_part"], C(r["c95"])))
            else:
                L.append("| %s | %s | suppressed | | |" % (SNAME[s], g))
        L.append("")
    # Q4
    q4 = mg.get("Q4_divergences")
    L += ["## Q4. Divergent transitions among the draws of record", ""]
    if q4:
        L += [q4["note"], "", "| fold | draws | divergent | " + " | ".join("mean %s: divergent / non-divergent" % lab
                                                                        for _, lab in QPAR) + " |",
              "|---|---|---|" + "---|" * len(QPAR)]
        for f, r in q4["folds"].items():
            if not isinstance(r, dict) or "divergent" not in r:
                L.append("| %s | %s | | |" % (f, json.dumps(r)[:200]))
                continue
            L.append("| %s | %s | %s | %s |" % (f, r["draws"], r["divergent"], " | ".join(
                "%s / %s" % (F(r["means"][n]["divergent"]), F(r["means"][n]["non_divergent"])) for n, _ in QPAR)))
        if "identification" in q4:
            L += ["", "Identification of the draws of record: %s." % json.dumps(q4["identification"])]
        if "unavailable" in q4:
            L += ["", "Not computed: %s." % q4["unavailable"]]
        if "classes" in q4:
            L += ["", "| class | C95 without divergent draws [lo, hi] | D fair [lo, hi] | coverage rule | joint rule |"
                  " record: coverage rule / joint rule |", "|---|---|---|---|---|---|"]
            for key, r in q4["classes"].items():
                b = q4["record"].get(key, {})
                if not isinstance(r, dict) or "c95" not in r:
                    L.append("| %s | suppressed | | | | |" % cls_name(key))
                    continue
                L.append("| %s | %s | %s | %s | %s | %s / %s |" % (cls_name(key), C(r["c95"]), C(r["D"]), r["verdict"],
                                                                   r["joint_verdict"], b.get("verdict"),
                                                                   b.get("joint_verdict")))
            L += ["", "Verdict changes: %s." % ("; ".join(q4["verdict_changes"]) if q4["verdict_changes"] else "none")]
        L.append("")
    # Q6
    q6 = mg.get("Q6_who_had_a_target")
    L += ["## Q6. Test participants with and without a target after the origin", ""]
    if q6:
        L += [q6["note"], ""]
        for cname, cell in q6["cohorts"].items():
            L += ["**%s**: with a target %s, without %s." % (cname, cell["n_with"], cell["n_without"]), ""]
            if cell.get("suppressed"):
                L += ["Suppressed (fewer than 10 in a group).", ""]
                continue
            L += ["| variable | with a target | without | standardised difference |", "|---|---|---|---|"]
            for lab, r in cell["rows"].items():
                if r.get("suppressed"):
                    L.append("| %s | suppressed | suppressed | |" % lab)
                elif "with_median_q1_q3" in r:
                    fmt = lambda v, n: ("%s [%s, %s] (n %s)" % (F(v[0]), F(v[1]), F(v[2]), n) if isinstance(v, list)
                                        else str(v))
                    L.append("| %s | %s | %s | %s |" % (lab, fmt(r["with_median_q1_q3"], r["with_n"]),
                                                        fmt(r["without_median_q1_q3"], r["without_n"]), F(r["smd"])))
                else:
                    L.append("| %s | %s | %s | %s |" % (lab, F(r["with"]), F(r["without"]), F(r["smd"])))
            L.append("")
    # Q7
    q7 = mg.get("Q7_five_fold_joint")
    L += ["## Q7. Joint rule over the five-fold pool", ""]
    if q7 and "rows" in q7:
        L += ["Five-fold pool (folds 2 and 5 did not meet the convergence rule; exploratory). " + q7["note"], "",
              "| forecaster | class | C [C_lo, hi] | D fair [lo, hi] | coverage rule | joint rule |",
              "|---|---|---|---|---|---|"]
        for key, r in q7["rows"].items():
            fc, rest = key.split("|", 1)
            if not isinstance(r, dict) or "C" not in r:
                L.append("| %s | %s | suppressed | | | |" % (FNAME[fc], cls_name(rest)))
                continue
            L.append("| %s | %s | %s | %s | %s | %s |" % (FNAME[fc], cls_name(rest), C(r["C"]), C(r["D_fair"]),
                                                          r["coverage_only_verdict"], r["joint_verdict"]))
        L.append("")
    elif q7:
        L += [json.dumps(q7), ""]
    # Q8
    q8 = mg.get("Q8_sparse_history")
    L += ["## Q8. Twin against the LMM with covariates by history before the origin", ""]
    if q8:
        L += [q8["note"], "", "| score | group | targets | participants | C95 twin | C95 LMM-cov | C95 difference |"
              " fair CRPS twin | fair CRPS LMM-cov | fair CRPS difference |", "|---|---|---|---|---|---|---|---|---|---|"]
        for key, r in q8["rows"].items():
            s, g = key.split("|", 1)
            if not isinstance(r, dict) or "c95_twin" not in r:
                L.append("| %s | %s | %s | | | | | | | |" % (SNAME[s], g, "suppressed" if r.get("suppressed")
                                                              else r.get("n_targets", "")))
                continue
            L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                SNAME[s], g, r["n_targets"], r["n_part"], C(r["c95_twin"]), C(r["c95_lmm_cov"]), C(r["c95_diff"]),
                C(r["fair_crps_twin"]), C(r["fair_crps_lmm_cov"]), C(r["fair_crps_diff"])))
        L += ["", "Rule (group 1, upper bound of the twin's fair-CRPS difference below zero): %s." % json.dumps(
            q8["rule_group_1"]), ""]
    # Q9
    q9 = mg.get("Q9_multivariate_mixed_model")
    L += ["## Q9. Multivariate mixed model", ""]
    if q9 and "classes" in q9:
        L += [q9["note"], "", "| fold | fit seconds | training participants | iterations (converged) | log-likelihood start / end |"
              " decreases | checks |", "|---|---|---|---|---|---|---|"]
        for f, r in q9["folds"].items():
            L.append("| %s | %s | %s | %s (%s) | %s / %s | %s | %s |" % (f, r["fit_seconds"], r["training_participants"],
                                                                   r["iterations"], r["converged"], r["loglik_start"],
                                                                   r["loglik_end"],
                                                                   r["loglik_decreases"], json.dumps(r["checks"])))
        L += ["", "| class | forecaster | C95 [lo, hi] | C50 | CRPS | fair CRPS | MAE | mean 95% width | D fair |"
              " coverage rule | joint rule |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for key in q9["classes"]["twin"]:
            for fc in ("twin", "lmm_cov", "multivariate"):
                r = q9["classes"][fc].get(key)
                lab = {"twin": "twin", "lmm_cov": "LMM with covariates", "multivariate": "multivariate model"}[fc]
                if not isinstance(r, dict) or "c95" not in r:
                    L.append("| %s | %s | suppressed | | | | | | | | |" % (cls_name(key), lab))
                    continue
                L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                    cls_name(key), lab, C(r["c95"]), C(r["c50"]), C(r["crps"]), C(r["fcrps"]), C(r["ae"]),
                    C(r["w95"]), C(r["D"]), r["verdict"], r["joint_verdict"]))
        L += ["", "Energy score (lower is better):", "", "| cohort, window | visits | participants | twin |"
              " multivariate | LMM-cov independent | twin minus multivariate |", "|---|---|---|---|---|---|---|"]
        for key, r in q9["energy"].items():
            if not isinstance(r, dict) or "es_twin" not in r:
                L.append("| %s | suppressed | | | | | |" % key)
                continue
            L.append("| %s | %s | %s | %s | %s | %s | %s |" % (key, r["n_visits"], r["n_part"], C(r["es_twin"]),
                                                               C(r["es_multivariate"]), C(r["es_lmm_cov_independent"]),
                                                               C(r["diff_twin_minus_multivariate"])))
        L += ["", "Confirmed worsening within about 2 years:", "", "| event, cohort | n | events | AUC twin |"
              " AUC multivariate | AUC difference twin minus multivariate |", "|---|---|---|---|---|---|"]
        for key, r in q9["events"].items():
            if r.get("suppressed"):
                L.append("| %s | %s | %s | suppressed | | |" % (key, r.get("n"), r.get("events")))
                continue
            L.append("| %s | %s | %s | %s | %s | %s |" % (key, r["n"], r["events"], C(r["auc_twin"]),
                                                          C(r["auc_multivariate"]),
                                                          C(r["auc_diff_twin_minus_multivariate"])))
        L += ["", "Event check: %s." % json.dumps(q9.get("event_check")), ""]
    elif q9:
        L += [json.dumps(q9), ""]
    return "\n".join(L) + "\n"


# ================================================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock-root", default=None)
    for k in DIRS:
        ap.add_argument("--%s-dir" % k, default=str(DIRS[k]))
    ap.add_argument("--mock-continue", action="store_true")
    args = ap.parse_args()
    mock = bool(args.mock_root)
    d = {k: Path(getattr(args, "%s_dir" % k)) for k in DIRS}
    m = Path(args.mock_root).resolve() if mock else None
    out_root = (m / "r1_rescore7") if mock else OUT_ROOT
    r1out_p = (m / "r1_rescore" if mock else d["r1"]) / "out" / "rescore_out.json"
    r2out_p = (m / "r1_rescore2" if mock else d["r2"]) / "out" / "rescore2_out.json"
    r4out_p = (m / "r1_rescore4" if mock else d["r4"]) / "out" / "rescore4_out.json"
    hold = (m / "HOLD") if mock else (HOME / "symphony_holdout")
    paths = {"rescore.py": d["r1"] / "rescore.py", "rescore2.py": d["r2"] / "rescore2.py",
             "rescore3.py": d["r3"] / "rescore3.py", "rescore4.py": d["r4"] / "rescore4.py",
             "rescore5.py": d["r5"] / "rescore5.py", "rescore_out.json": r1out_p, "rescore2_out.json": r2out_p,
             "rescore4_out.json": r4out_p, "pooled_scores.json": hold / "cv_pooled" / "pooled_scores.json"}
    for nm in SPEC:
        paths[nm] = out_root / nm
    shas = {k: sha(p) if Path(p).exists() else "MISSING" for k, p in paths.items()}
    bad = [k for k, v in list(REC_SHA.items()) + list(SPEC.items()) if shas[k] != v]
    print("INPUT_SHA256", json.dumps(shas), flush=True)
    if bad and not mock:
        print("STOP sha256 differs from the record for: %s; nothing computed" % ", ".join(bad), flush=True)
        return 2
    sys.path.insert(0, str(d["r4"]))
    sys.path.insert(0, str(d["r5"]))
    import rescore4 as R4
    import rescore5 as R5
    R, R2, R3 = R4.load_modules(d["r1"], d["r2"], d["r3"])
    cfg = R.make_cfg(argparse.Namespace(mock_root=args.mock_root, gate_ref=None, fullfit_dir=None, items="core"))
    if not mock and not cfg.job:
        print("STOP run through sbatch (no SLURM_JOB_ID)", flush=True)
        return 2
    if mock:
        R3.PART_FILE = m / "r1_rescore3" / "in" / "fold_assignments_site.csv"
        R3.PART_SHA = sha(R3.PART_FILE)
    sha7 = sha(Path(__file__).resolve())
    t0 = time.time()
    wr = R.Writer(out_root)
    doc = wr.doc
    doc.update(label=LAB, status="running", job_id=cfg.job or "none", mock=mock, script_sha256=sha7,
               input_sha256=shas, python=sys.version.split()[0], numpy=np.__version__, pandas=pd.__version__,
               seeds={"bootstrap": R.SEED_BOOT, "gq": R.SEED_GQ, "simulator": SEED_SIM7, "multivariate": SEED_MV})

    def finish(status):
        doc["status"] = status
        doc["seconds"] = round(time.time() - t0, 1)
        mg = wr.merged()
        wr._atomic("rescore7_out.json", json.dumps(mg, sort_keys=True, separators=(",", ":")) + "\n")
        wr._atomic("X7_REPORT.md", report(doc, mg, sha7))
        hs = [(sha(p), str(p)) for p in sorted(doc.get("_inputs", [])) if Path(p).exists()]
        hs += [(sha(p), p.name) for p in sorted(wr.dir.glob("*")) if p.is_file() and p.name != "HASHES.sha256"
               and not p.name.startswith(".tmp_")]
        wr._atomic("HASHES.sha256", "".join("%s  %s\n" % h for h in hs))
        print("STATUS", status, "seconds", doc["seconds"], flush=True)
        for nm in ("X7_REPORT.md", "rescore7_out.json"):
            if (wr.dir / nm).exists():
                print("OUTPUT %s sha256 %s" % (nm, sha(wr.dir / nm)), flush=True)

    def run(name, fn):
        ti = time.time()
        try:
            res = fn()
        except (R.Stop, SystemExit, Exception) as e:
            res = {"unavailable": "%s: %s" % (type(e).__name__, R.sanitize(e))}
        wr.write_item(name, res)
        print("ITEM_STATUS %s %s %.1f s" % (name, "UNAVAILABLE" if "unavailable" in res else "done", time.time() - ti),
              flush=True)
        return res

    try:
        R.preflight(cfg)
        ctx = R.load_context(cfg)
        R.FORECASTERS = R.FORECASTERS + (("lmm_cov", "lc", False), ("popref", "pr", False))
        rec = R4.Recorder(R)
        notes, folds, rec_sum, rec_ok = {}, {}, {}, True
        inputs = [paths[k] for k in paths] + [cfg.gq]
        five_ok = True
        for f in R.PRIMARY + R.EXPLORATORY:
            root = cfg.hold / ("fold_%02d_ho" % f)
            sd = "score" if f in R.PRIMARY else ("score_sens" if (root / "score_sens").exists() else "score")
            tl = time.time()
            rec.start()
            fo = R.load_fold(f, cfg, ctx, sd)
            buf = rec.stop()
            if f in R.PRIMARY and (not fo["converged"] or fo["reg"].get("target_scores_match") is False):
                finish("STOP fold_%d not converged or per-target scores differ" % f)
                return 2
            if f not in R.PRIMARY and fo["reg"].get("target_scores_match") is False:
                five_ok = False
            a1, w1, left = R4.assign_load(fo["df"], buf)
            rec.start()
            fo = R2.extend_fold(R, f, fo, cfg, ctx, notes)
            buf2 = rec.stop()
            a2, w2, mis = R4.assign_extend(fo["df"], buf2, a1["lm_f"])
            if a2 is None:
                finish("STOP fold_%d: recorder count differs" % f)
                return 2
            mx = max(list(w1.values()) + [v for v in w2.values() if isinstance(v, float)])
            if f in R.PRIMARY:
                rec_ok &= (left == 0 and mis == 0 and mx <= 1e-9)
            rec_sum["fold_%d" % f] = {"unassigned_calls": int(left + mis), "max_abs_diff": float("%.3g" % mx)}
            df = fo["df"]
            df["lo_fcrps"], df["lm_fcrps"], df["lc_fcrps"], df["pr_fcrps"] = a1["lo_f"], a1["lm_f"], a2["lc_f"], a2["pr_f"]
            folds[f] = fo
            inputs += [root / "stan_data_fit.json", root / "stan_data_targets.json", root / sd / "gq_ho.csv"]
            print("LOAD_STATUS fold_%d done %.1f s" % (f, time.time() - tl), flush=True)
        doc["_inputs"] = [str(p) for p in inputs]
        primary = R.Pool("primary", [folds[f]["df"] for f in R.PRIMARY])
        ps = json.loads(paths["pooled_scores.json"].read_text())
        r2out = json.loads(r2out_p.read_text())
        r4out = json.loads(r4out_p.read_text())
        primary_rec = {"summary": {k: v for k, v in rec_sum.items() if int(k[-1]) in R.PRIMARY}, "pass": bool(rec_ok)}
        rows = R4.g0_cheap(R, R3, cfg, primary, ps, r2out, notes, primary_rec)
        x7 = g0_x7(R, R4, primary, r4out)
        g0 = {"rows": rows, "x7": x7, "pass": all(r["pass"] for r in rows) and x7["pass"]}
        # five-fold pool against job 2 (gates Q7 only)
        five = None
        if five_ok:
            five = R.Pool("five", [folds[f]["df"] for f in R.PRIMARY + R.EXPLORATORY])
            mine = R.to_jsonable(R.item_release(five)["pooled"])
            ref5 = r2out["pools"]["exploratory_five_fold"]["C4_release"]["pooled"]
            worst, n, nbad = R3.num_diff(mine, ref5)
            g0["five_fold"] = {"numbers_compared": n, "max_abs_diff": worst, "mismatches": nbad,
                               "pass": bool(n > 0 and worst == 0.0 and nbad == 0 and sorted(mine) == sorted(ref5))}
        else:
            g0["five_fold"] = {"pass": False, "reason": "per-target scores of fold 2 or 5 differ from the record"}
        wr.write_item("G0_reproduction", g0)
        for r in rows:
            print("G0_ROW", "PASS" if r["pass"] else "FAIL", "|", r["check"], "|", r["reproduced"], flush=True)
        print("G0_X7", "PASS" if x7["pass"] else "FAIL", "| max_abs_diff", x7["max_abs_diff"], "| numbers",
              x7["numbers_compared"], flush=True)
        print("G0_FIVE", json.dumps(g0["five_fold"]), flush=True)
        if not g0["pass"] and not (mock and args.mock_continue):
            finish("FAIL: Gate 0; no X7 number computed")
            return 2
        doc["status"] = "Gate 0 passed; running X7"
        scr = cfg.scratch_root / str(cfg.job or "nojob")
        scr.mkdir(parents=True, exist_ok=True)

        # per-target structure used by Q3 and Q8
        Fds = {}
        for f in R.PRIMARY:
            fo = folds[f]
            Fd = R5.Fold(R, fo, f)
            Fds[f] = Fd
            nsteps = np.array([Fd.on[q] - Fd.anchor_node(int(fo["df"].at[q, "i"])) for q in range(len(fo["df"]))])
            set_col(primary, f, "nsteps", nsteps)
            kept = fo["obs"][fo["obs"]["test"]]
            cnts = kept.groupby(["i", "k"]).size()
            last_t = kept.groupby("i")["t"].max()
            at_last = {i: set(g.loc[g["t"] == last_t[i], "k"]) for i, g in kept.groupby("i")}
            dfo = fo["df"]
            nh = np.array([cnts.get((int(i), int(k)), 0) for i, k in zip(dfo["i"], dfo["k"])], float)
            ml = np.array([float((int(k) not in at_last.get(int(i), set())) and len(at_last.get(int(i), set())) > 0)
                           for i, k in zip(dfo["i"], dfo["k"])])
            set_col(primary, f, "nhist", nh)
            set_col(primary, f, "miss_last", ml)

        run("Q3_steps", lambda: item_q3(R, primary))
        run("Q8_sparse_history", lambda: item_q8(R, primary))
        run("Q6_who_had_a_target", lambda: item_q6(R, R3, ctx, folds, mock))
        if five is not None and g0["five_fold"]["pass"]:
            run("Q7_five_fold_joint", lambda: R4.item_x3(R, five, {}))
        else:
            wr.write_item("Q7_five_fold_joint", {"unavailable": "five-fold pool did not reproduce job 2"})

        # Q4 and Q2: the 400 draws of record
        ids = {}
        for f in R.PRIMARY:
            try:
                ids[f] = identify_400(R, cfg, folds[f], scr)
            except (R.Stop, SystemExit, Exception) as e:
                ids[f] = {"thin": None, "tried": "%s: %s" % (type(e).__name__, R.sanitize(e))}
        for f in R.PRIMARY:
            if ids[f].get("thin") is None and isinstance(ids[f].get("tried"), list):
                try:
                    ids[f] = identify_stat(R, R5, folds[f], Fds[f], scr, ids[f])
                except (R.Stop, SystemExit, Exception) as e:
                    ids[f]["stat_error"] = "%s: %s" % (type(e).__name__, R.sanitize(e))
        all_ok = all(ids[f].get("thin") is not None for f in R.PRIMARY)

        def q4():
            out = {"note": "divergent__ of the chain rows behind the forecast draws; parameter means in divergent and"
                           " non-divergent draws; class coverage and fair CRPS recomputed from the non-divergent draws"
                           " of each fold, D against the LOCF fair CRPS of record, both rules",
                   "identification": {"fold_%d" % f: {"rule": ids[f].get("rule"), "how": ids[f].get("how"),
                                                         "tried": ids[f].get("tried"),
                                                         "row_correlation": ids[f].get("row_correlation")}
                                      for f in R.PRIMARY}, "folds": {}}
            if not all_ok:
                out["unavailable"] = "the 400 draws of record were not identified in every fold"
                return out
            for f in R.PRIMARY:
                fo = folds[f]
                names = ["divergent__"] + [n for n, _ in QPAR]
                X, missing = read_cols(ids[f]["thin"], ids[f]["header"], names)
                if "divergent__" in missing:
                    out["folds"]["fold_%d" % f] = {"divergent": "column divergent__ not found"}
                    mask = np.ones(X.shape[0], bool)
                else:
                    dv = X[:, 0] == 1
                    mask = ~dv
                    out["folds"]["fold_%d" % f] = {
                        "draws": "%d" % X.shape[0], "divergent": "%d" % int(dv.sum()), "parameters_not_found": missing,
                        "means": {n: {"divergent": R.r4(X[dv, j + 1].mean()) if dv.any() else None,
                                      "non_divergent": R.r4(X[~dv, j + 1].mean())} for j, (n, _) in enumerate(QPAR)}}
                Dk = fo["draws"][mask]
                y = fo["df"]["y"].to_numpy(float)
                pt = R5.per_target(R, Dk, y)
                for kq in ("c95", "c50", "w95", "fcrps"):
                    set_col(primary, f, "nd_" + kq, pt[kq])
            out["classes"] = class_rows(R, primary, "nd")
            out["record"] = class_rows(R, primary, "tw")
            out["verdict_changes"] = verdict_changes(out["record"], out["classes"])
            return out
        run("Q4_divergences", q4)

        def q2():
            out = {"note": "each target forecast on its own grid: from the origin state (grid of record and posterior"
                           " innovations up to the origin), n = ceil(8 x days / 1461) equal steps to the target, fresh"
                           " innovations N(0, 1), one observation draw as model.stan; other targets ignored. Beside it"
                           " the grid of record (GQ of record) and the simulator on the grid of record with fresh"
                           " innovations after the origin; D against the LOCF fair CRPS of record; seeds 20261203 +"
                           " 10 x mode + 100 x fold", "classes": {}}
            if not all_ok:
                out["unavailable"] = "the 400 draws of record were not identified in every fold"
                return out
            out["draws"] = {"fold_%d" % f: "%s (%s)" % (ids[f]["rule"], ids[f]["how"]) for f in R.PRIMARY}
            for f in R.PRIMARY:
                fo, Fd = folds[f], Fds[f]
                par = R5.read_params(ids[f]["thin"], Fd.P, [i + 1 for i in Fd.parts], Fd.steps_needed())
                y = fo["df"]["y"].to_numpy(float)
                for j, (mode, pre) in enumerate((("post", "sp"), ("fresh", "rf"), ("own", "og"))):
                    rng = np.random.default_rng(SEED_SIM7 + 10 * j + 100 * f)
                    Y = sim7(R5, Fd, par, mode, rng)
                    pt = R5.per_target(R, Y, y)
                    for kq in ("c95", "c50", "w95", "fcrps"):
                        set_col(primary, f, "%s_%s" % (pre, kq), pt[kq])
                    del Y
                del par
                print("Q2 fold_%d simulated" % f, flush=True)
            dev = {}
            for k, name in R.ENDPOINTS.items():
                for cname in ("PD", "Prodromal"):
                    s = R.pick(primary.df, k, R.COHORTS[cname], "all")
                    dev["%s|%s" % (name, cname)] = R.r4(abs(s["sp_c95"].mean() - s["tw_c95"].mean()))
            mx = max(dev.values())
            out["G2"] = {"per_class_abs_diff": dev, "max_abs_diff": mx, "pass": bool(mx <= G2_TOL)}
            if not out["G2"]["pass"] and not mock:
                out["unavailable"] = "G2 failed: the simulator does not reproduce the GQ of record within 0.01"
                return out
            out["classes"]["record"] = class_rows(R, primary, "tw")
            out["classes"]["simulator_check"] = class_rows(R, primary, "sp")
            out["classes"]["record_fresh"] = class_rows(R, primary, "rf")
            out["classes"]["own"] = class_rows(R, primary, "og")
            df = primary.df
            df["_dc"] = df["og_c95"] - df["tw_c95"]
            df["_dw"] = df["og_w95"] - df["tw_w95"]
            out["differences"] = {}
            for k, name in R.ENDPOINTS.items():
                for cname in ("PD", "Prodromal"):
                    for w in WINDOWS:
                        s = R.pick(df, k, R.COHORTS[cname], w)
                        key = "%s|%s|%s" % (name, cname, w)
                        out["differences"][key] = R.SUPP if R.npart(s) < R.MIN_PART else {
                            "c95_diff": primary.boot(s, "_dc"), "w95_diff": primary.boot(s, "_dw")}
            out["verdict_changes"] = verdict_changes(out["classes"]["record"], out["classes"]["own"])
            out["verdict_changes_own_vs_record_grid_same_simulator"] = verdict_changes(out["classes"]["record_fresh"],
                                                                                     out["classes"]["own"])
            out["rule_no_verdict_changes"] = not out["verdict_changes"]
            return out
        run("Q2_own_grid", q2)

        def q9():
            infos, erows, recs = {}, [], []
            for f in R.PRIMARY:
                fo = folds[f]
                cols, Dm, info, chk = mv_fold(R, R2, ctx, fo, f, cfg)
                infos["fold_%d" % f] = info
                for c, v in cols.items():
                    set_col(primary, f, c, v)
                erows += energy_rows(R2, fo, f, Dm)
                recs += event_recs(R, fo, Dm, f)
                del Dm
                print("Q9 fold_%d fitted %s s, %s iterations, checks %s" % (f, info["fit_seconds"], info["iterations"],
                                                                           json.dumps(info["checks"])), flush=True)
            return item_q9(R, R2, R3, primary, folds, infos, erows, recs, mock)
        run("Q9_multivariate_mixed_model", q9)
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
