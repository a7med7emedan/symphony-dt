#!/usr/bin/env python3
"""R2 exploratory job 3, SYMPHONY v2, 2026-12-01. EXPLORATORY, added after the forecasts were scored (dagger).
No Stan, no fit of the twin, no SBC run. Imports job 1 (rescore.py, sha 978fc1a2...) and job 2 (rescore2.py,
sha 750f3c2d...) for every loading and scoring line, and adds:
  G0  reproduction gate: twin and LMM coverage (job 1 gate), LMM-cov re-estimation (job 2 values: s2, coverage
      levels, single-visit events, residual correlation), confirmed events (bridge_g1.json for all and PD, job 1
      M-66 for prodromal), pooled class coverage over the site groups, one site group per test participant
  X1  the LMM with covariates on confirmed events (bridge_gate.py block B, through a marked copy of job 1's
      confirmed_records): joint trajectory draws, (a) scores independent, (b) Gaussian copula on the residuals
  X2  coverage by site group (results/01_splits/fold_assignments_site.csv, fixed in preprocessing): per group,
      between-group range, random-effects meta-analysis of logit coverage, release verdicts per group
Writes only to r1_rescore3/ and never deletes; aggregates only; job 1's privacy check on every item; cells with
fewer than 10 participants are suppressed."""
import argparse, hashlib, json, math, os, sys, time
sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
import pandas as pd

HOME = Path("/mnt/std-pool/homedirs/ahemedan")
R1_DIR, R2_DIR, OUT_ROOT = HOME / "r1_rescore", HOME / "r1_rescore2", HOME / "r1_rescore3"
R1_SHA = "978fc1a298f0445608caac1bf12077479bca4dd3319a5d55f87c87196cc2cba2"
R2_SHA = "750f3c2d2a184146555040604eb7848749f6216d482054620108c493074ceacf"
R1_OUT_SHA = "431af89884a0d16f6c66d534c038203065ce4de677b698317846619700a34a7c"
R2_OUT_SHA = "31136e0d3cff6ab41966b3cd700b785271d2b926441f2872289f2d757dc99cc2"
PART_FILE = OUT_ROOT / "in" / "fold_assignments_site.csv"   # v3: partition of record, copied from the Mac
PART_SHA = "25e62cda68606d046043300256def45a3a7920592bd1e916fd0cdacfe685cba9"
SEED_CMP = 20261134
SEED_X1_RE, SEED_X1_RES = SEED_CMP + 300, SEED_CMP + 400      # + fold number
LAB3 = ("EXPLORATORY (dagger): added after the forecasts were scored; R2 job 3 (no Stan, no fit of the twin, no SBC);"
        " aggregates only")
T975 = {1: 12.706204736174698, 2: 4.302652729749464, 3: 3.182446305284263}   # Student t, 0.975 quantile
POOLED_MAP = {("UPDRS-III", "PD"): "caution", ("UPDRS-III", "Prodromal"): "withhold",
              ("MoCA", "PD"): "release", ("MoCA", "Prodromal"): "release",
              ("SCOPA-AUT", "PD"): "release", ("SCOPA-AUT", "Prodromal"): "release"}
# values of record (manuscript, NUMBERS.md, pooled_scores.txt), 3 decimals; checked in G0
REC_COV = {("twin", "UPDRS-III", "common"): (0.843, 6496), ("twin", "UPDRS-III", "all"): (0.842, 6505),
           ("twin", "MoCA", "all"): (0.968, 5321), ("twin", "SCOPA-AUT", "all"): (0.931, 5624),
           ("lmm_cov", "UPDRS-III", "all"): (0.929, 6505), ("lmm_cov", "MoCA", "all"): (0.959, 5321),
           ("lmm_cov", "SCOPA-AUT", "all"): (0.944, 5624)}
REC_CLASS = {("UPDRS-III", "PD"): (0.901, 3979), ("UPDRS-III", "Prodromal"): (0.749, 2526),
             ("MoCA", "PD"): (0.964, 3061), ("MoCA", "Prodromal"): (0.973, 2260),
             ("SCOPA-AUT", "PD"): (0.930, 3204), ("SCOPA-AUT", "Prodromal"): (0.932, 2420)}
REC_EVENT = {"composite|2y|all": (1073, 351, 0.715, 0.681)}
EV_TAGS = (("x", "composite"), ("m", "confirmed_motor"), ("c", "confirmed_cognitive"))


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def load_modules(r1_dir, r2_dir):
    sys.path.insert(0, str(r2_dir))
    sys.path.insert(0, str(r1_dir))
    import rescore as R
    import rescore2 as R2
    R2.R_ = R
    return R, R2


def num_diff(mine, ref):
    """Max abs difference over the numeric leaves both trees share; counts compared leaves and shape mismatches."""
    worst, n, bad = 0.0, 0, 0
    if isinstance(ref, dict):
        if not isinstance(mine, dict):
            return float("inf"), 0, 1
        for k, v in ref.items():
            if k == "privacy_withheld":
                continue
            if k not in mine:
                bad += 1
                continue
            w, c, b = num_diff(mine[k], v)
            worst, n, bad = max(worst, w), n + c, bad + b
    elif isinstance(ref, list):
        if not isinstance(mine, list) or len(mine) != len(ref):
            return float("inf"), 0, 1
        for a, v in zip(mine, ref):
            w, c, b = num_diff(a, v)
            worst, n, bad = max(worst, w), n + c, bad + b
    elif isinstance(ref, bool) or ref is None or isinstance(ref, str):
        if ref == "<10" and isinstance(mine, int) and not isinstance(mine, bool) and 1 <= mine <= 9:
            pass                                    # job 1's privacy check wrote small counts as '<10'
        elif mine != ref:
            bad += 1
    elif isinstance(ref, (int, float)):
        if not isinstance(mine, (int, float)) or isinstance(mine, bool):
            return float("inf"), 0, 1
        worst, n = abs(float(mine) - float(ref)), 1
    return worst, n, bad


# ================================================================================================ X1 records
def fold_rho(R, fo):
    """Residual correlation of the LMM with covariates between scores at the same visit, training participants,
    exactly as rescore2.item_energy computes it; returns the UPDRS-III / MoCA entry."""
    rs = pd.concat([fo["lc"][k]["res"] for k in R.ENDPOINTS], ignore_index=True)
    wide = rs.pivot_table(index=["i", "t"], columns="k", values="e")
    C = np.eye(3)
    for a in range(3):
        for b in range(a + 1, 3):
            sub = wide[[a + 1, b + 1]].dropna()
            C[a, b] = C[b, a] = np.corrcoef(sub[a + 1], sub[b + 1])[0, 1] if len(sub) > 30 else 0.0
    ev_, evec = np.linalg.eigh(C)
    C = evec @ np.diag(np.clip(ev_, 1e-6, None)) @ evec.T
    return float(C[0, 1]), [R.r4(C[0, 1]), R.r4(C[0, 2]), R.r4(C[1, 2])]


def confirmed_records_x(R, R2, order, folds, Vs):
    """Copy of rescore.confirmed_records (bridge_gate.py block B). Lines marked '# X1' are added; every other line is
    the original, so ptw_ and plm_ equal job 1's (checked in G0). Added: LMM with covariates, joint trajectory draws
    per participant and score (random effects once per draw, one residual per visit), (a) independent between
    scores, (b) Gaussian copula on the residual normals at visits shared by UPDRS-III and MoCA."""
    lrng = np.random.default_rng(R.SEED_LMM)
    recs = {w: [] for w in R.EV_WINDOWS}
    for f in order:
        fo = folds[f]
        dfo = fo["df"]
        rre = np.random.default_rng(SEED_X1_RE + f)                                      # X1
        rres = np.random.default_rng(SEED_X1_RES + f)                                    # X1
        rho = fo["x1_rho"]                                                               # X1
        V = Vs[f]                                                                        # X1
        obs = fo["obs"]                                                                  # X1
        tkg = {key: g for key, g in obs[obs["test"]].groupby(["i", "k"])}               # X1
        for i, gi in dfo.groupby("i", sort=True):
            per = {w: {} for w in R.EV_WINDOWS}
            e_motor = None                                                               # X1
            for k in (1, 2):
                gk = gi[gi["k"] == k].sort_values("t")
                if len(gk) < 2 or not np.isfinite(gk["lv"].iloc[0]):
                    continue
                lv = float(gk["lv"].iloc[0])
                qidx = gk["q"].to_numpy()
                tt = gk["t"].to_numpy(float)
                hh = gk["h"].to_numpy(float)
                yo = gk["y"].to_numpy(float)
                co = R.ev_cond(yo, lv, k)
                ct = R.ev_cond(np.round(fo["draws"][:, qidx]), lv, k)
                th = fo["lmm"][k]
                bh, Vb = fo["cond"][(i, k)]
                X = np.column_stack([np.ones_like(tt), tt])
                Lc = np.linalg.cholesky(Vb)
                u = (th["beta"] + bh)[None, :] + lrng.standard_normal((R.M_LMM, 2)) @ Lc.T
                ys = u @ X.T + math.sqrt(th["s2"]) * lrng.standard_normal((R.M_LMM, len(tt)))
                ys = np.clip(ys, fo["L"][k - 1], fo["U"][k - 1])
                cl = R.ev_cond(np.round(ys), lv, k)
                thc = fo["lc"][k]                                                        # X1
                g = tkg.get((i, k))                                                      # X1
                if g is not None and len(g):                                             # X1
                    tk_, yk_ = g["t"].to_numpy(), g["y"].to_numpy()                       # X1
                    Xk = np.vstack([R2.design(V, int(i), x) for x in tk_])[:, thc["keep"]]  # X1
                else:                                                                    # X1
                    tk_, yk_, Xk = np.array([]), np.array([]), np.zeros((0, len(thc["keep"])))  # X1
                bh2, Vb2 = R2.condition_x(thc, Xk, tk_, yk_)                             # X1
                Xt = np.vstack([R2.design(V, int(i), x) for x in tt])[:, thc["keep"]]    # X1
                u2 = bh2[None, :] + rre.standard_normal((R.M_LMM, 2)) @ np.linalg.cholesky(Vb2).T  # X1
                mu2 = (Xt @ thc["beta"])[None, :] + u2[:, [0]] + u2[:, [1]] * tt[None, :]  # X1
                E = rres.standard_normal((R.M_LMM, len(tt)))                              # X1
                sd2 = math.sqrt(thc["s2"])                                               # X1
                y2 = np.clip(mu2 + sd2 * E, fo["L"][k - 1], fo["U"][k - 1])               # X1
                c2 = R.ev_cond(np.round(y2), lv, k)                                      # X1
                c2c = c2                                                                 # X1
                if k == 1:                                                               # X1
                    e_motor = (np.round(tt, 6), E)                                       # X1
                elif e_motor is not None:                                                # X1
                    tm, Em = e_motor                                                     # X1
                    pos_m = {t_: j for j, t_ in enumerate(tm)}                           # X1
                    Ec = E.copy()                                                        # X1
                    for j, t_ in enumerate(np.round(tt, 6)):                              # X1
                        if t_ in pos_m:                                                  # X1
                            Ec[:, j] = rho * Em[:, pos_m[t_]] + math.sqrt(1 - rho * rho) * E[:, j]  # X1
                    y2c = np.clip(mu2 + sd2 * Ec, fo["L"][k - 1], fo["U"][k - 1])         # X1
                    c2c = R.ev_cond(np.round(y2c), lv, k)                                # X1
                for w, hmax in R.EV_WINDOWS.items():
                    a = np.where(hh[:-1] <= hmax)[0]
                    if a.size == 0:
                        continue
                    per[w][k] = {"obs": bool(np.any(co[a] & co[a + 1])),
                                 "tw": np.any(ct[:, a] & ct[:, a + 1], axis=1),
                                 "lm": np.any(cl[:, a] & cl[:, a + 1], axis=1),
                                 "lc": np.any(c2[:, a] & c2[:, a + 1], axis=1),          # X1
                                 "lcc": np.any(c2c[:, a] & c2c[:, a + 1], axis=1)}       # X1
            coh = str(gi["cohort"].iloc[0])
            for w in R.EV_WINDOWS:
                if not per[w]:
                    continue
                r = {"i": i, "cohort": coh, "fold": f}
                for k, tag in ((1, "m"), (2, "c")):
                    if k in per[w]:
                        r["ev_" + tag] = float(per[w][k]["obs"])
                        r["ptw_" + tag] = float(per[w][k]["tw"].mean())
                        r["plm_" + tag] = float(per[w][k]["lm"].mean())
                        r["plc_" + tag] = float(per[w][k]["lc"].mean())                 # X1
                ks = sorted(per[w])
                r["ev_x"] = float(any(per[w][k]["obs"] for k in ks))
                r["ptw_x"] = float(np.mean(np.any(np.vstack([per[w][k]["tw"] for k in ks]), axis=0)))
                r["plm_x"] = float(np.mean(np.any(np.vstack([per[w][k]["lm"] for k in ks]), axis=0)))
                r["plc_x"] = float(np.mean(np.any(np.vstack([per[w][k]["lc"] for k in ks]), axis=0)))    # X1
                r["plcc_x"] = float(np.mean(np.any(np.vstack([per[w][k]["lcc"] for k in ks]), axis=0)))  # X1
                recs[w].append(r)
    return recs


def subset(er, tag, cname, R):
    s = er[er["ev_" + tag].notna()] if ("ev_" + tag) in er else er.iloc[0:0]
    if cname != "all":
        s = s[s["cohort"] == R.COHORTS[cname]]
    return s


def cell_vs(R, s, pool, pos, tag, col_b):
    """Twin against the LMM with covariates on one subset, with job 1's event_cell rules and bootstrap."""
    e = s["ev_" + tag].to_numpy(float) if len(s) else np.array([])
    npos, nneg = int(e.sum()), int((1 - e).sum())
    if len(s) < R.MIN_PART or npos < R.MIN_PART or nneg < R.MIN_PART or s["i"].nunique() < R.MIN_PART:
        return {"n": R.cnt(len(s)), "events": R.cnt(npos), "suppressed": True}
    Wm = pool.W[:, s["i"].map(pos).to_numpy()]
    ptw, pb = s["ptw_" + tag].to_numpy(float), s[col_b].to_numpy(float)
    one = np.ones((1, len(s)))
    ci = lambda est, bs: [R.r4(est)] + [R.r4(v) for v in np.nanquantile(bs, [0.025, 0.975])]
    cn = Wm.sum(1)
    btw, bb_ = (ptw - e) ** 2, (pb - e) ** 2
    at, ab = R.auc_w(ptw, e, one)[0], R.auc_w(pb, e, one)[0]
    bt, bl = R.auc_w(ptw, e, Wm), R.auc_w(pb, e, Wm)
    b0 = R.recal(pb, e, np.ones(len(e)))
    bbr = np.array([R.recal(pb, e, Wm[j]) for j in range(Wm.shape[0])])
    return {"n": int(len(s)), "events": npos, "prevalence": ci(e.mean(), (Wm @ e) / cn),
            "auc_twin": ci(at, bt), "brier_twin": ci(btw.mean(), (Wm @ btw) / cn),
            "auc_lmm_cov": ci(ab, bl), "brier_lmm_cov": ci(bb_.mean(), (Wm @ bb_) / cn),
            "auc_diff_twin_minus_lmm_cov": ci(at - ab, bt - bl),
            "bss_twin_vs_lmm_cov": ci(1 - btw.sum() / bb_.sum(), 1 - (Wm @ btw) / np.maximum(Wm @ bb_, 1e-12)),
            "recal_slope_lmm_cov": ci(b0[1], bbr[:, 1]),
            "mean_p_minus_prevalence_lmm_cov": ci(pb.mean() - e.mean(), (Wm @ pb) / cn - (Wm @ e) / cn)}


def item_x1(R, pool, recs):
    pos = {p: n for n, p in enumerate(pool.parts)}
    out = {"note": "confirmed events (bridge_gate.py block B); twin p from its 400 joint draws; LMM with covariates p"
                   " from 2,000 joint trajectory draws per participant and score (random effects once per draw from"
                   " the conditional distribution given the kept observations, one residual per visit); variant a:"
                   " scores independent; variant b: Gaussian copula on the residual normals at visits shared by"
                   " UPDRS-III and MoCA (per-fold training residual correlation), which changes the composite only;"
                   " participant-cluster bootstrap B = 1,000, seed 20261021, paired; recalibration slope by job 1's"
                   " recal(); exploratory", "cells": {}}
    for w in R.EV_WINDOWS:
        er = pd.DataFrame(recs[w])
        for tag, ename in EV_TAGS:
            for cname in ("all", "PD", "Prodromal"):
                s = subset(er, tag, cname, R)
                key = "%s|%s|%s" % (ename, w, cname)
                out["cells"][key] = {"independent": cell_vs(R, s, pool, pos, tag, "plc_" + tag)}
                if tag == "x":
                    out["cells"][key]["copula"] = cell_vs(R, s, pool, pos, tag, "plcc_x")
    return out


# ================================================================================================ X2
def composition_of_record(stored, frame):
    """Compare the composition implied by a participant list (patno, site, cohort, fold, role) with the stored
    site_fold_composition.csv on participants, PD, prodromal, distinct sites, smallest and largest site, role."""
    bad, rows = 0, []
    for _, r in stored.iterrows():
        if pd.isna(r["fold"]):
            sub = frame[frame["role"] == "held_out_unknown_site"]
        else:
            sub = frame[(frame["role"] == "site_fold") & (frame["fold"] == int(r["fold"]))]
        sizes = sub.groupby("site").size() if len(sub) and sub["site"].notna().any() else pd.Series(dtype=int)
        mine = {"n_participants": len(sub), "n_pd": int((sub["cohort"] != "Prodromal").sum()),
                "n_prodromal": int((sub["cohort"] == "Prodromal").sum())}
        if not pd.isna(r["fold"]):
            mine.update(n_sites=int(sizes.size), min_site_size=int(sizes.min()), max_site_size=int(sizes.max()))
        for k, v in mine.items():
            if int(r[k]) != v:
                bad += 1
        rows.append({"fold": None if pd.isna(r["fold"]) else int(r["fold"]), **mine})
    return bad, rows


def read_partition_of_record(R, ctx):
    """v3. The partition of record written by build_block4.py on 2026-07-31 (fold_assignments_site.csv), copied
    from the Mac. Used only if its sha256 is the recorded one, its participants are those of fold_assignments.csv,
    and the composition it implies equals the stored site_fold_composition.csv."""
    got = sha(PART_FILE)
    if got != PART_SHA:
        raise R.Stop("fold_assignments_site.csv sha256 %s, expected %s" % (got, PART_SHA))
    fr = pd.read_csv(PART_FILE, dtype={"site": str})
    fr["fold"] = pd.to_numeric(fr["fold"], errors="coerce")
    fa = ctx.assign
    same_set = set(fr["patno"].astype(int)) == set(fa["patno"].astype(int)) and len(fr) == len(fa)
    coh_fa = dict(zip(fa["patno"].astype(int), fa["cohort"].astype(str)))
    coh_ok = all(coh_fa.get(int(p)) == str(c) for p, c in zip(fr["patno"], fr["cohort"]))
    stored_p = ctx.spl / "site_fold_composition.csv"
    stored = pd.read_csv(stored_p)
    bad, comp = composition_of_record(stored, fr)
    fold_of = dict(zip(fr["patno"].astype(int), fr["fold"]))
    role_of = dict(zip(fr["patno"].astype(int), fr["role"]))
    allp = [int(pn) for pn in ctx.participants]
    grp = np.array(["G%d" % int(fold_of[pn]) if (role_of.get(pn) == "site_fold" and pd.notna(fold_of.get(pn)))
                    else "unknown site" for pn in allp], dtype=object)
    n_unknown = int((grp == "unknown site").sum())
    ok = (same_set and coh_ok and bad == 0 and n_unknown == 677 and len(allp) == 5065
          and all(875 <= int((grp == "G%d" % j).sum()) <= 879 for j in range(1, 6)))
    summary = {"source": "partition of record fold_assignments_site.csv (build_block4.py, 2026-07-31), copied from"
                         " the Mac to r1_rescore3/in/", "partition_sha256": got,
               "stored_composition_sha256": sha(stored_p), "participants_equal_fold_assignments": bool(same_set),
               "cohorts_equal_fold_assignments": bool(coh_ok), "composition_cells_differing": bad,
               "composition_checked": "participants, PD, prodromal, sites, smallest and largest site, per site fold",
               "participants_per_group": {g: int((grp == g).sum()) for g in sorted(set(grp))},
               "participants_total": int(len(allp)), "unknown_site": n_unknown, "matches_expected": bool(ok),
               "how": "record"}
    return grp, summary


def read_partition(R, ctx):
    """Rebuild the site partition fixed in preprocessing with the code of record (no saved participant list exists on
    the cluster): covariates.load_site on the curated data cut, splits.site_folds and splits.site_fold_composition,
    exactly as build_block4.py calls them. The rebuilt composition must equal the stored site_fold_composition.csv
    in every cell, or the job stops."""
    import covariates                               # repo src, on sys.path through R.load_context
    import splits
    fa = ctx.assign.copy()
    site, laudit = covariates.load_site(set(int(p) for p in fa["patno"]))
    frame = fa.merge(site, on="patno", how="left", validate="one_to_one")
    table, saudit = splits.site_folds(frame)
    comp = splits.site_fold_composition(frame, table)
    stored_p = ctx.spl / "site_fold_composition.csv"
    stored_txt = stored_p.read_text()
    mine_txt = comp.to_csv(index=False)
    stored = pd.read_csv(stored_p)
    mine = pd.read_csv(__import__("io").StringIO(mine_txt))
    same_shape = list(stored.columns) == list(mine.columns) and stored.shape == mine.shape
    worst, cells_bad = 0.0, 0
    if same_shape:
        for c in stored.columns:
            a, b = stored[c], mine[c]
            if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
                na, nb = a.isna().to_numpy(), b.isna().to_numpy()
                cells_bad += int((na != nb).sum())
                d = np.abs(a.to_numpy(float)[~na & ~nb] - b.to_numpy(float)[~na & ~nb])
                worst = max(worst, float(d.max()) if d.size else 0.0)
            else:
                cells_bad += int((a.astype(str) != b.astype(str)).sum())
    equal = same_shape and cells_bad == 0 and worst <= 1e-9
    fold_of = dict(zip(table["patno"].astype(int), table["fold"]))
    role_of = dict(zip(table["patno"].astype(int), table["role"]))
    allp = [int(pn) for pn in ctx.participants]
    grp = np.array(["G%d" % int(fold_of[pn]) if (pn in role_of and role_of[pn] == "site_fold" and pd.notna(fold_of[pn]))
                    else "unknown site" for pn in allp], dtype=object)
    n_unknown = int((grp == "unknown site").sum())
    summary = {"source": "rebuilt by covariates.load_site, splits.site_folds and splits.site_fold_composition (code of"
                         " record, as build_block4.py); fold_assignments_site.csv is not on the cluster",
               "stored_composition_sha256": sha(stored_p),
               "rebuilt_composition_equals_stored": bool(equal), "rebuilt_text_identical": mine_txt == stored_txt,
               "composition_cells_differing": cells_bad, "composition_max_abs_diff": worst,
               "participants_per_group": {g: int((grp == g).sum()) for g in sorted(set(grp))},
               "participants_total": int(len(allp)), "unknown_site": n_unknown,
               "distinct_sites": laudit.get("distinct_sites"),
               "expected": "five groups of 875 to 879, 677 unknown, 5,065 in all, 55 sites", "how": "rebuilt"}
    ok = (equal and all(875 <= int((grp == "G%d" % j).sum()) <= 879 for j in range(1, 6)) and n_unknown == 677
          and len(allp) == 5065)
    summary["matches_expected"] = bool(ok)
    return grp, summary


def add_group(pool, grp):
    pool.df["site_group"] = grp[pool.df["i"].to_numpy(int)]


def logit(p):
    return np.log(p / (1 - p))


def meta(R, ests, vars_):
    """Random-effects meta-analysis of logit coverage: REML (fixed-point iteration) and DerSimonian-Laird tau^2,
    Q, I^2, the REML pooled estimate and its 95% prediction interval with t on k - 2 degrees of freedom."""
    y, v = np.asarray(ests, float), np.asarray(vars_, float)
    k = len(y)
    if k < 3 or np.any(~np.isfinite(v)) or np.any(v <= 0):
        return {"k_groups": str(k), "note": "fewer than three groups or a zero variance; not estimated"}
    w0 = 1 / v
    mu0 = np.sum(w0 * y) / w0.sum()
    Q = float(np.sum(w0 * (y - mu0) ** 2))
    tau_dl = max(0.0, (Q - (k - 1)) / (w0.sum() - np.sum(w0 ** 2) / w0.sum()))
    tau = tau_dl
    for _ in range(1000):
        w = 1 / (v + tau)
        mu = np.sum(w * y) / w.sum()
        new = max(0.0, float(np.sum(w ** 2 * ((y - mu) ** 2 - v)) / np.sum(w ** 2) + 1 / w.sum()))
        if abs(new - tau) < 1e-12:
            tau = new
            break
        tau = new
    w = 1 / (v + tau)
    mu = float(np.sum(w * y) / w.sum())
    se = math.sqrt(1 / w.sum())
    tq = T975[k - 2] if (k - 2) in T975 else 1.959963984540054
    half = tq * math.sqrt(tau + se ** 2)
    ex = lambda z: 1 / (1 + math.exp(-z))
    return {"k_groups": str(k), "tau2_reml_logit": R.r4(tau), "tau2_dl_logit": R.r4(tau_dl), "Q": R.r4(Q),
            "I2": R.r4(max(0.0, (Q - (k - 1)) / Q) if Q > 0 else 0.0),
            "pooled_coverage_reml": R.r4(ex(mu)), "prediction_interval_95": [R.r4(ex(mu - half)), R.r4(ex(mu + half))],
            "t_df": str(k - 2)}


def item_x2(R, pool):
    out = {"note": "site groups fixed in preprocessing (whole sites; five groups plus participants without a recorded"
                   " site); sites were not held out: a test participant's site also contributed to the fit, so this"
                   " measures between-site variation in forecast reliability, not performance at unseen sites;"
                   " all horizons; UPDRS-III on all its targets; participant-cluster bootstrap within each group,"
                   " B = 1,000, seed 20261021; meta-analysis over G1 to G5 on logit coverage, within-group variance"
                   " from the bootstrap replicates (coverage clipped to [0.5/n, 1 - 0.5/n] before the logit)",
           "groups": {}, "verdicts": {}, "between_groups": {}, "participants": {}}
    gpools = {}
    for g in sorted(pool.df["site_group"].unique()):
        sub = pool.df[pool.df["site_group"] == g].copy()
        gpools[g] = R.Pool(g, [sub.drop(columns=["pp"])])
        out["participants"][g] = {c: R.cnt(sub.loc[sub["cohort"] == R.COHORTS[c], "i"].nunique())
                                  for c in ("PD", "Prodromal")}
        out["participants"][g]["all"] = R.cnt(sub["i"].nunique())
    for g, gp in gpools.items():
        for k, name in R.ENDPOINTS.items():
            for cname in ("PD", "Prodromal", "all"):
                s = R.pick(gp.df, k, R.COHORTS[cname], "all")
                key = "%s|%s|%s" % (g, name, cname)
                if R.npart(s) < R.MIN_PART:
                    out["groups"][key] = R.SUPP
                    continue
                est, bs = gp.raw(s, "tw_c95")
                lo, hi = np.nanquantile(bs, [0.025, 0.975])
                n = len(s)
                eps = 0.5 / n
                lb = logit(np.clip(bs, eps, 1 - eps))
                cell = {"n_targets": n, "n_part": R.npart(s), "twin_c95": [R.r4(est), R.r4(lo), R.r4(hi)],
                        "twin_c50": gp.boot(s, "tw_c50"), "lmm_c95": gp.boot(s, "lm_c95"),
                        "lmm_cov_c95": gp.boot(s, "lc_c95"), "twin_crps": gp.boot(s, "tw_crps"),
                        "_logit": float(logit(min(max(est, eps), 1 - eps))), "_var": float(np.nanvar(lb, ddof=1))}
                out["groups"][key] = cell
                if cname != "all":
                    v = R.verdict(est, lo)
                    out["verdicts"][key] = {"verdict": v, "estimate_only": "estimate >= 0.90" if est >= R.RELEASE_LB
                                            else "estimate < 0.90", "pooled_map": POOLED_MAP[(name, cname)],
                                            "matches_pooled_map": v == POOLED_MAP[(name, cname)],
                                            "estimate_matches_pooled_map": (est >= R.RELEASE_LB) ==
                                            (POOLED_MAP[(name, cname)] != "withhold")}
    for k, name in R.ENDPOINTS.items():
        for cname in ("PD", "Prodromal", "all"):
            cs = [out["groups"].get("G%d|%s|%s" % (j, name, cname)) for j in range(1, 6)]
            cs = [c for c in cs if isinstance(c, dict) and not c.get("suppressed")]
            key = "%s|%s" % (name, cname)
            if not cs:
                out["between_groups"][key] = {"note": "all groups suppressed"}
                continue
            e = [c["twin_c95"][0] for c in cs]
            res = {"groups_reported": str(len(cs)), "range_twin_c95": [min(e), max(e)]}
            res.update(meta(R, [c["_logit"] for c in cs], [c["_var"] for c in cs]))
            out["between_groups"][key] = res
    for c in out["groups"].values():
        if isinstance(c, dict):
            c.pop("_logit", None)
            c.pop("_var", None)
    return out


# ================================================================================================ G0
def g0(R, R2, cfg, ctx, folds, primary, five, recs_p, recs_5, notes, r1out, r2out, grp):
    rows, ok = [], True

    def row(name, rec, mine, good, note=""):
        nonlocal ok
        ok &= bool(good)
        rows.append({"check": name, "value_of_record": rec, "reproduced": mine, "pass": bool(good), "note": note})

    gate = R.item_gate(cfg, primary, cfg.gate_ref)
    row("job 1 gate: twin coverage and CRPS against pooled_scores.json (4 decimals)", "max abs diff 0",
        gate["max_abs_diff"], gate["pass"])
    chk_lmm = max(max(v.values()) for k2, v in notes.items() if k2.endswith("_lmm_reproduction_max_abs"))
    chk_draw = max(v for k2, v in notes.items() if k2.endswith("_regenerated_crps_max_abs"))
    row("job 2 check: LMM reproduced by the general EM", "< 1e-6", chk_lmm, chk_lmm < 1e-6)
    row("job 2 check: LMM draws regenerated", "< 1e-9", chk_draw, chk_draw < 1e-9)
    for f in sorted(folds):
        ref = r2out["notes"].get("fold_%d_lmmcov" % f, {})
        mine = notes.get("fold_%d_lmmcov" % f, {})
        good = bool(ref) and all(mine.get(nm, {}).get("s2") == ref[nm]["s2"] and
                                 mine.get(nm, {}).get("n_fixed") == ref[nm]["n_fixed"] for nm in ref)
        row("LMM with covariates re-estimated, fold %s: s2 and fixed effects" % f, "job 2 notes",
            "equal" if good else "differs", good)
    p2 = r2out["pools"]["primary_folds_1_3_4"]
    for nm, fn in (("C3_levels", lambda: R2.item_levels(R, primary)),
                   ("C6_events_single", lambda: R2.item_events_single(R, primary))):
        w, n, b = num_diff(R.to_jsonable(fn()), p2[nm])
        row("job 2 %s, primary pool, all cells" % nm, "job 2 output", "max abs diff %s over %s values, %s shape"
            " mismatches" % (w, n, b), n > 0 and b == 0 and w <= 1e-9)
    c12 = p2.get("C12_energy", {})
    ref_rho = c12.get("residual_correlation_per_fold_UM_US_MS") if isinstance(c12, dict) else None
    mine_rho = [folds[f]["x1_rho_triplet"] for f in R.PRIMARY]
    row("residual correlation per fold (copula input), primary folds", ref_rho, mine_rho, ref_rho == mine_rho)
    # coverage values of record, 3 decimals
    for (fc, name, part), (val, n_) in REC_COV.items():
        k = [kk for kk, v in R.ENDPOINTS.items() if v == name][0]
        s = R.pick(primary.df, k)
        if part == "common":
            s = s[s["locf"] == 1.0]
        est = float(s[("tw" if fc == "twin" else "lc") + "_c95"].mean())
        row("%s 95%% coverage, %s, %s targets" % (fc, name, part), "%.3f (%d)" % (val, n_),
            "%.3f (%d)" % (est, len(s)), round(est, 3) == val and len(s) == n_)
    # confirmed events: my records equal job 1's records for twin and LMM
    ref_recs = R.confirmed_records(R.PRIMARY, folds)
    same = True
    for w in R.EV_WINDOWS:
        a, b = pd.DataFrame(recs_p[w]), pd.DataFrame(ref_recs[w])
        cols = [c for c in b.columns]
        same &= len(a) == len(b) and all(np.array_equal(a[c].to_numpy(), b[c].to_numpy(), equal_nan=True)
                                         if a[c].dtype.kind in "fi" else (a[c] == b[c]).all() for c in cols)
    row("confirmed-event records, twin and LMM, equal to job 1's", "identical", "identical" if same else "differ", same)
    bridge = json.loads((cfg.hold / "bridge_g1" / "bridge_g1.json").read_text()).get("events", {})
    pos = {p: n for n, p in enumerate(primary.parts)}
    for cname in ("all", "PD"):
        worst, nb, bad, ci_worst = 0.0, 0, 0, 0.0
        for w in R.EV_WINDOWS:
            er = pd.DataFrame(recs_p[w])
            for tag, ename in EV_TAGS:
                key = "%s|%s|%s" % (ename, w, cname)
                if key not in bridge or bridge[key].get("suppressed"):
                    continue
                mine = R.to_jsonable(R.event_cell(subset(er, tag, cname, R), primary, pos, tag, False))
                fields = ("auc_twin", "auc_lmm", "brier_twin", "brier_lmm", "bss_twin_vs_lmm", "auc_diff_twin_minus_lmm")
                ref = {a: bridge[key][a][0] for a in fields if a in bridge[key]}
                ref.update(n=bridge[key]["n"], events=bridge[key]["events"])
                pts = {a: mine[a][0] for a in fields if a in mine}
                pts.update(n=mine.get("n"), events=mine.get("events"))
                d, n, b = num_diff(pts, ref)
                worst, nb, bad = max(worst, d), nb + n, bad + b
                dci, _, _ = num_diff({a: mine[a] for a in fields if a in mine},
                                     {a: bridge[key][a] for a in fields if a in bridge[key]})
                ci_worst = max(ci_worst, dci)
        row("confirmed events, %s, primary pool, against bridge_g1.json (n, events, point estimates)" % cname,
            "max abs diff 0", "max abs diff %s over %s values, %s mismatches; intervals differ by at most %s"
            % (worst, nb, bad, ci_worst), nb > 0 and bad == 0 and worst <= 1e-9,
            "intervals reported, not gated: bridge_gate.py may resample differently within a subset")
    for pname, pool, recs in (("primary_folds_1_3_4", primary, recs_p), ("exploratory_five_fold", five, recs_5)):
        if pool is None:
            continue
        ref = r1out["pools"].get(pname, {}).get("M-66_M-17_events", {}).get("cells", {})
        posx = {p: n for n, p in enumerate(pool.parts)}
        worst, nb, bad = 0.0, 0, 0
        for w in R.EV_WINDOWS:
            er = pd.DataFrame(recs[w])
            for tag, ename in EV_TAGS:
                key = "%s|%s|Prodromal" % (ename, w)
                if key not in ref:
                    continue
                mine = R.to_jsonable(R.event_cell(subset(er, tag, "Prodromal", R), pool, posx, tag, tag == "x"))
                d, n, b = num_diff(mine, ref[key])
                worst, nb, bad = max(worst, d), nb + n, bad + b
        row("confirmed events, prodromal, %s, against job 1 M-66" % pname, "max abs diff 0",
            "max abs diff %s over %s values, %s mismatches" % (worst, nb, bad), nb > 0 and bad == 0 and worst <= 1e-9)
    er = pd.DataFrame(recs_p["2y"])
    c = R.event_cell(subset(er, "x", "all", R), primary, pos, "x", False)
    n_, e_, at, al = REC_EVENT["composite|2y|all"]
    row("confirmed composite, about 2 years, all: n, events, AUC twin, AUC LMM", "%d, %d, %.3f, %.3f" % (n_, e_, at, al),
        "%s, %s, %.3f, %.3f" % (c["n"], c["events"], c["auc_twin"][0], c["auc_lmm"][0]),
        c["n"] == n_ and c["events"] == e_ and round(c["auc_twin"][0], 3) == at and round(c["auc_lmm"][0], 3) == al)
    # site groups: one group per test participant, pooled classes reproduce
    if grp is None:
        rows.append({"check": "site partition rebuilt and equal to the record", "value_of_record":
                     "site_fold_composition.csv", "reproduced": "not reproduced or not available", "pass": False,
                     "note": "X2 not run; this row does not block X1"})
        return {"pass": bool(ok), "rows": rows, "x2_available": False}
    pg = primary.df.groupby("i")["site_group"].nunique()
    row("every primary test participant in exactly one site group", "yes",
        "yes" if bool((pg == 1).all()) else "no", bool((pg == 1).all()))
    for (name, cname), (val, n_) in REC_CLASS.items():
        k = [kk for kk, v in R.ENDPOINTS.items() if v == name][0]
        parts_ = [primary.df[(primary.df["site_group"] == g)] for g in sorted(primary.df["site_group"].unique())]
        s = R.pick(pd.concat(parts_), k, R.COHORTS[cname], "all")
        est = float(s["tw_c95"].mean())
        row("pooled over the six site groups: twin 95%% coverage, %s, %s" % (name, cname), "%.3f (%d)" % (val, n_),
            "%.3f (%d)" % (est, len(s)), round(est, 3) == val and len(s) == n_)
    return {"pass": bool(ok), "rows": rows, "x2_available": True}


# ================================================================================================ report
def fmt(c):
    return "%.3f [%.3f, %.3f]" % tuple(c) if isinstance(c, list) and None not in c else "n/a"


def report(doc, x1, x2, g0r, sha3):
    L = ["# Exploratory analyses X1 and X2 (dagger: added after the forecasts were scored)", "",
         LAB3, "", "Job %s; status %s; script sha256 %s." % (doc.get("job_id"), doc.get("status"), sha3), ""]
    L += ["## Reproduction gate G0", "", "| check | value of record | reproduced | pass |", "|---|---|---|---|"]
    for r in g0r["rows"]:
        L.append("| %s | %s | %s | %s |" % (r["check"], r["value_of_record"], r["reproduced"], "PASS" if r["pass"] else "FAIL"))
    L += ["", "G0 overall: **%s**" % ("PASS" if g0r["pass"] else "FAIL"), ""]
    if not g0r["pass"]:
        return "\n".join(L) + "\n"
    L += ["## X1. The LMM with covariates on confirmed events", "",
          "Methods. Confirmed events follow bridge_gate.py block B: a rise of at least 5 MDS-UPDRS-III points, or a"
          " fall of at least 2 MoCA points, over the last score in the fit, still present at the next held out visit,"
          " within about 1 or 2 years; the composite is either event. The LMM with covariates was re-estimated by the"
          " deterministic EM of job 2 and reproduced its stored values. Its event probabilities come from 2,000 joint"
          " trajectory draws per participant and score: random effects drawn once per draw from their conditional"
          " distribution given the kept observations, and one residual per visit. Variant a draws the two scores"
          " independently; variant b correlates their residual normals at shared visits with the training residual"
          " correlation of each fold, which changes the composite only. AUC, Brier score, Brier skill and the"
          " recalibration slope use a participant cluster bootstrap with 1,000 resamples (seed 20261021), paired"
          " across forecasters.", ""]
    for pname, res in x1.items():
        L += ["### %s" % pname, "", "| event | window | cohort | variant | n | events | AUC twin | Brier twin | AUC LMM-cov |"
              " AUC twin - LMM-cov | Brier LMM-cov | Brier skill twin vs LMM-cov | recal. slope LMM-cov |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for key, d in res["cells"].items():
            ev, w, coh = key.split("|")
            for var, c in d.items():
                if c.get("suppressed"):
                    L.append("| %s | %s | %s | %s | %s | %s | suppressed |  |  |  |  |  |  |" % (ev, w, coh, var, c["n"], c["events"]))
                    continue
                L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                    ev, w, coh, var, c["n"], c["events"], fmt(c["auc_twin"]), fmt(c["brier_twin"]),
                    fmt(c["auc_lmm_cov"]), fmt(c["auc_diff_twin_minus_lmm_cov"]), fmt(c["brier_lmm_cov"]),
                    fmt(c["bss_twin_vs_lmm_cov"]), fmt(c["recal_slope_lmm_cov"])))
        L.append("")
    if not x2:
        L += ["## X2. Coverage across site groups", "", "Not run: the site partition was not available (DEVIATIONS.md, item 5).", ""]
    else:
      L += ["## X2. Coverage across site groups", "",
          "Methods. Test participants were grouped by the site partition fixed in preprocessing: five groups of whole"
          " sites, plus the participants without a recorded site as a sixth group. Sites were not held out: a test"
          " participant's site also contributed to the fit, so these results describe how forecast reliability"
          " varies between sites, not performance at unseen sites. Coverage and CRPS come from the stored held out"
          " forecasts with no refit, all horizons, all three scores (MDS-UPDRS-III on all its targets), with a participant cluster"
          " bootstrap within each group (1,000 resamples, seed 20261021). Between groups, a random-effects"
          " meta-analysis of logit coverage over the five site groups gives tau squared (REML, with"
          " DerSimonian-Laird beside it) and a 95% prediction interval with t on k - 2 degrees of freedom. The release"
          " rule is applied as printed within each group, beside the verdict from the coverage estimate alone.", ""]
    for pname, res in x2.items():
        L += ["### %s" % pname, "", "Test participants per group: " + "; ".join(
            "%s PD %s, prodromal %s, all %s" % (g, v["PD"], v["Prodromal"], v["all"]) for g, v in res["participants"].items()), "",
              "| group | score | cohort | targets | participants | twin 95% | twin 50% | LMM 95% | LMM-cov 95% | twin CRPS |"
              " verdict | estimate alone | matches pooled map |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for key, c in res["groups"].items():
            g, name, coh = key.split("|")
            if c.get("suppressed"):
                L.append("| %s | %s | %s | suppressed |  |  |  |  |  |  |  |  |  |" % (g, name, coh))
                continue
            v = res["verdicts"].get(key, {})
            L.append("| %s | %s | %s | %s | %s | %s | %.3f | %s | %s | %s | %s | %s | %s |" % (
                g, name, coh, c["n_targets"], c["n_part"], fmt(c["twin_c95"]), c["twin_c50"][0], fmt(c["lmm_c95"]),
                fmt(c["lmm_cov_c95"]), fmt(c["twin_crps"]), v.get("verdict", ""), v.get("estimate_only", ""),
                v.get("matches_pooled_map", "")))
        L += ["", "| score | cohort | groups | range of twin 95% | tau2 REML | tau2 DL | I2 | pooled (REML) |"
              " 95% prediction interval |", "|---|---|---|---|---|---|---|---|---|"]
        for key, b in res["between_groups"].items():
            name, coh = key.split("|")
            if "range_twin_c95" not in b:
                L.append("| %s | %s | %s |  |  |  |  |  |  |" % (name, coh, b.get("note", "")))
                continue
            L.append("| %s | %s | %s | %.3f to %.3f | %s | %s | %s | %s | %s |" % (
                name, coh, b["groups_reported"], b["range_twin_c95"][0], b["range_twin_c95"][1],
                b.get("tau2_reml_logit", ""), b.get("tau2_dl_logit", ""), b.get("I2", ""),
                b.get("pooled_coverage_reml", ""), b.get("prediction_interval_95", b.get("note", ""))))
        L.append("")
    L += ["## Answers", "", "(a) Did either analysis already exist? No. Job 2 scored the LMM with covariates on"
          " single-visit events only; job 1 scored confirmed events for the twin and the LMM without covariates only;"
          " no site-group result existed.",
          "(b) Did every G0 value reproduce exactly? %s." % ("Yes" if g0r["pass"] else "No, see G0"), ""]
    return "\n".join(L) + "\n"


def csv_rows(x1, x2, sha3):
    rows = []
    for pname, res in x1.items():
        for key, d in res["cells"].items():
            for var, c in d.items():
                if c.get("suppressed"):
                    continue
                for m in ("auc_lmm_cov", "auc_diff_twin_minus_lmm_cov", "brier_lmm_cov", "bss_twin_vs_lmm_cov",
                          "recal_slope_lmm_cov", "mean_p_minus_prevalence_lmm_cov"):
                    rows.append({"item": "X1", "row_key": "%s|%s|%s" % (key, var, m), "pool": pname,
                                 "population": "participants with a confirmed-event record, %s" % key.split("|")[2],
                                 "numerator": c["events"], "denominator": c["n"], "value": c[m][0], "lower": c[m][1],
                                 "upper": c[m][2]})
    for pname, res in x2.items():
        for key, c in res["groups"].items():
            if c.get("suppressed"):
                continue
            for m in ("twin_c95", "twin_c50", "lmm_c95", "lmm_cov_c95", "twin_crps"):
                num = int(round(c[m][0] * c["n_targets"])) if m != "twin_crps" else ""
                rows.append({"item": "X2", "row_key": "%s|%s" % (key, m), "pool": pname,
                             "population": "held out targets of test participants in %s" % key.split("|")[0],
                             "numerator": num if (num == "" or num == 0 or num >= 10) else "<10",
                             "denominator": c["n_targets"], "value": c[m][0], "lower": c[m][1], "upper": c[m][2]})
        for key, b in res["between_groups"].items():
            for m in ("tau2_reml_logit", "tau2_dl_logit", "I2", "pooled_coverage_reml"):
                if m in b:
                    rows.append({"item": "X2", "row_key": "%s|%s" % (key, m), "pool": pname,
                                 "population": "site groups G1 to G5", "numerator": "", "denominator": b["groups_reported"],
                                 "value": b[m], "lower": "", "upper": ""})
            if "prediction_interval_95" in b:
                rows.append({"item": "X2", "row_key": "%s|prediction_interval_95" % key, "pool": pname,
                             "population": "site groups G1 to G5", "numerator": "", "denominator": b["groups_reported"],
                             "value": "", "lower": b["prediction_interval_95"][0], "upper": b["prediction_interval_95"][1]})
    df = pd.DataFrame(rows, columns=["item", "row_key", "pool", "population", "numerator", "denominator", "value",
                                     "lower", "upper"])
    df["label"] = "exploratory, added after the forecasts were scored"
    df["script_sha256"] = sha3
    return df


DEVIATIONS = """# Deviations from the request

1. X1 variant b (copula). The energy score's copula correlates the marginal predictive of the three scores at one
   visit. A confirmed event spans two visits, so it needs whole trajectories. Here the copula acts on the residual
   normals of UPDRS-III and MoCA at visits where both are observed, with the per-fold training residual correlation
   computed as the energy score computes it; the random effects of the two scores are drawn independently. The
   single-score events have the same distribution under both variants, so variant b is reported for the composite
   only.
2. The LMM with covariates is re-estimated by job 2's deterministic EM (no fitted model of it is stored), on
   Ahmed's decision D1 of 2026-12-01; G0 checks the re-estimate against job 2's stored values before any new number.
3. X2 uses all MDS-UPDRS-III targets (the reliability map's population), not the comparison set of Table 3.
4. Within-group variances for the meta-analysis are bootstrap variances of logit coverage, with coverage clipped to
   [0.5/n, 1 - 0.5/n] before the logit. With five groups, tau squared and the prediction interval are imprecise.
"""

DEV5 = {
    "record": "5. The site partition of record (fold_assignments_site.csv, sha256 25e62cda..., written by build_block4.py\n"
              "   on 2026-07-31) is not in the cluster working copy. It was copied from the Mac copy of\n"
              "   symphony_v2/results/01_splits/ to r1_rescore3/in/ and used only because its sha256 is the recorded one,\n"
              "   its participants and cohorts equal fold_assignments.csv, and the composition it implies (per site fold:\n"
              "   participants, PD, prodromal, sites, smallest and largest site) equals the stored site_fold_composition.csv.\n"
              "   G1 to G5 are site folds 1 to 5.\n",
    "rebuilt": "5. The participant list of the site partition (fold_assignments_site.csv) is not on the cluster. It was\n"
               "   rebuilt with the code of record exactly as build_block4.py builds it (covariates.load_site on the curated\n"
               "   data cut, splits.site_folds, splits.site_fold_composition), and used only because the rebuilt composition\n"
               "   table equals the stored site_fold_composition.csv in every cell. G1 to G5 are site folds 1 to 5.\n",
    None: "5. X2 was not run: the site partition of record was neither available nor reproduced (%s).\n"}


def deviations(psum, x2_run):
    if x2_run and psum.get("how") in ("record", "rebuilt"):
        return DEVIATIONS + DEV5[psum["how"]]
    why = "; ".join("%s: %s" % (t["how"], t.get("unavailable") or "did not match") for t in psum.get("tried", []))
    return DEVIATIONS + DEV5[None] % (why or "not attempted")


# ================================================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock-root", default=None)
    ap.add_argument("--r1-dir", default=str(R1_DIR))
    ap.add_argument("--r2-dir", default=str(R2_DIR))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    r1_dir, r2_dir = Path(args.r1_dir), Path(args.r2_dir)
    shas = {"rescore.py": sha(r1_dir / "rescore.py"), "rescore2.py": sha(r2_dir / "rescore2.py")}
    if not args.mock_root and (shas["rescore.py"] != R1_SHA or shas["rescore2.py"] != R2_SHA):
        print("STOP script sha mismatch", json.dumps(shas), flush=True)
        return 2
    R, R2 = load_modules(r1_dir, r2_dir)
    ns = argparse.Namespace(mock_root=args.mock_root, gate_ref=None, fullfit_dir=None, items="core")
    cfg = R.make_cfg(ns)
    if not cfg.mock and not cfg.job:
        print("STOP run through sbatch (no SLURM_JOB_ID); nothing written", flush=True)
        return 2
    out_root = Path(args.out) if args.out else (Path(args.mock_root) / "r1_rescore3" if args.mock_root else OUT_ROOT)
    r1out_p = (Path(args.mock_root) / "r1_rescore" if args.mock_root else r1_dir) / "out" / "rescore_out.json"
    r2out_p = (Path(args.mock_root) / "r1_rescore2" if args.mock_root else r2_dir) / "out" / "rescore2_out.json"
    shas["rescore_out.json"], shas["rescore2_out.json"] = sha(r1out_p), sha(r2out_p)
    if not cfg.mock and (shas["rescore_out.json"] != R1_OUT_SHA or shas["rescore2_out.json"] != R2_OUT_SHA):
        print("STOP output sha mismatch", json.dumps(shas), flush=True)
        return 2
    sha3 = sha(Path(__file__).resolve())
    t0 = time.time()
    wr = R.Writer(out_root)
    doc = wr.doc
    doc.update(label=LAB3, status="running", job_id=cfg.job or "none", mock=cfg.mock, script_sha256=sha3,
               input_sha256=shas, started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               python=sys.version.split()[0], numpy=np.__version__, pandas=pd.__version__,
               seeds={"bootstrap": R.SEED_BOOT, "lmm": R.SEED_LMM, "comparators": SEED_CMP,
                      "x1_random_effects": "%d + fold" % SEED_X1_RE, "x1_residuals": "%d + fold" % SEED_X1_RES})

    def finish(status, g0r=None, x1=None, x2=None):
        doc["status"] = status
        doc["seconds"] = round(time.time() - t0, 1)
        m = wr.merged()
        wr._atomic("rescore3_out.json", json.dumps(m, sort_keys=True, separators=(",", ":")) + "\n")
        if g0r is not None:
            wr._atomic("EXPLORATORY_X1_X2.md", report(doc, x1 or {}, x2 or {}, g0r, sha3))
        wr._atomic("DEVIATIONS.md", deviations(doc.get("_psum") or {}, bool(x2)))
        if x1:
            wr._atomic("exploratory_x1_x2.csv", csv_rows(x1, x2 or {}, sha3).to_csv(index=False))
        hashes = [(sha(p), str(p)) if Path(p).exists() else ("MISSING", str(p)) for p in sorted(doc.get("_inputs", []))]
        hashes += [(sha(p), p.name) for p in sorted(wr.dir.glob("*")) if p.is_file() and p.name != "HASHES.sha256"
                   and not p.name.startswith(".tmp_")]
        wr._atomic("HASHES.sha256", "".join("%s  %s\n" % h for h in hashes))
        print("STATUS", status, "seconds", doc["seconds"], flush=True)

    try:
        R.preflight(cfg)
        ctx = R.load_context(cfg)
        notes, folds, Vs, inputs = {}, {}, {}, [r1_dir / "rescore.py", r2_dir / "rescore2.py", Path(__file__).resolve(),
                                                r1out_p, r2out_p, cfg.hold / "bridge_g1" / "bridge_g1.json",
                                                cfg.hold / "cv_pooled" / "pooled_scores.json",
                                                ctx.spl / "fold_assignments.csv", ctx.spl / "site_fold_composition.csv",
                                                ctx.pre / "baseline.csv"]
        for f in R.PRIMARY + R.EXPLORATORY:
            tl = time.time()
            root = cfg.hold / ("fold_%02d_ho" % f)
            sd = "score" if f in R.PRIMARY else ("score_sens" if (root / "score_sens").exists() else "score")
            try:
                fo = R.load_fold(f, cfg, ctx, sd)
            except (R.Stop, SystemExit) as e:
                if f in R.PRIMARY:
                    finish("STOP fold_%d: %s" % (f, R.sanitize(e)))
                    return 2
                notes["fold_%d" % f] = "UNAVAILABLE: " + R.sanitize(e)
                continue
            if f in R.PRIMARY and fo["reg"].get("target_scores_match") is False:
                finish("STOP fold_%d per-target scores differ from target_scores.csv" % f)
                return 2
            folds[f] = R2.extend_fold(R, f, fo, cfg, ctx, notes)
            fit = json.loads((root / "stan_data_fit.json").read_text())
            Vs[f] = R2.participant_covariates(R, ctx, fit)[0]
            folds[f]["x1_rho"], folds[f]["x1_rho_triplet"] = fold_rho(R, folds[f])
            inputs += [root / "stan_data_fit.json", root / "stan_data_targets.json", root / "targets_meta.csv",
                       root / sd / "gq_ho.csv"] + ([root / sd / "target_scores.csv"]
                                                   if (root / sd / "target_scores.csv").exists() else [])
            print("LOAD_STATUS fold_%d done %.1f s" % (f, time.time() - tl), flush=True)
        doc["_inputs"] = [str(p) for p in inputs]
        tried = []
        grp, psum = None, {"matches_expected": False}
        for how, fn in (("record", read_partition_of_record), ("rebuilt", read_partition)):
            try:                                    # X2 needs the partition; G0 and X1 do not
                grp, psum = fn(R, ctx)
            except Exception as e:
                grp, psum = None, {"unavailable": "%s: %s" % (type(e).__name__, R.sanitize(e)),
                                   "matches_expected": False, "how": how}
            tried.append({"how": how, "matches_expected": psum.get("matches_expected"),
                          "unavailable": psum.get("unavailable")})
            if psum.get("matches_expected"):
                break
        psum["tried"] = tried
        doc["_psum"] = {k: psum.get(k) for k in ("how", "partition_sha256", "composition_cells_differing",
                                                  "participants_per_group", "unavailable", "tried")}
        if PART_FILE.exists():
            doc["_inputs"].append(str(PART_FILE))
        if not psum["matches_expected"]:
            grp = None                              # the partition is used only if it reproduces the record
        wr.write_item("site_partition_summary", psum)
        print("PARTITION", json.dumps(psum), flush=True)
        primary = R.Pool("primary", [folds[f]["df"] for f in R.PRIMARY])
        five = (R.Pool("five", [folds[f]["df"] for f in R.PRIMARY + R.EXPLORATORY])
                if all(f in folds for f in R.EXPLORATORY) else None)
        for p in (primary, five):
            if p is not None and grp is not None:
                add_group(p, grp)
        r1out, r2out = json.loads(r1out_p.read_text()), json.loads(r2out_p.read_text())
        recs_p = confirmed_records_x(R, R2, R.PRIMARY, folds, Vs)
        recs_5 = confirmed_records_x(R, R2, R.PRIMARY + R.EXPLORATORY, folds, Vs) if five is not None else None
        g0r = g0(R, R2, cfg, ctx, folds, primary, five, recs_p, recs_5, notes, r1out, r2out, grp)
        if grp is not None:
            g0r["rows"].append({"check": "site partition (%s) equal to the record: participants, cohorts, composition"
                                % psum["how"], "value_of_record": "site_fold_composition.csv; partition sha256 "
                                + PART_SHA[:8], "reproduced": "%d cells differ; groups %s" % (
                                    psum.get("composition_cells_differing", 0),
                                    ", ".join("%s %d" % kv for kv in psum["participants_per_group"].items())),
                                "pass": True})
        wr.write_item("G0_reproduction", g0r)
        print("G0", "PASS" if g0r["pass"] else "FAIL", flush=True)
        for r in g0r["rows"]:
            print("G0_ROW", "PASS" if r["pass"] else "FAIL", "|", r["check"], "|", r["value_of_record"], "|",
                  r["reproduced"], flush=True)
        if not g0r["pass"]:
            finish("FAIL: G0 reproduction gate; no new number written", g0r)
            return 2
        doc["fold_residual_correlation_UM_US_MS"] = {"fold_%d" % f: folds[f]["x1_rho_triplet"] for f in folds}
        x1, x2 = {}, {}
        pools = [("primary_folds_1_3_4", primary, recs_p)] + ([("exploratory_five_fold", five, recs_5)] if five else [])
        for pname, pool, recs in pools:
            ti = time.time()
            x1[pname] = R.to_jsonable(item_x1(R, pool, recs))
            wr.write_item("pool__%s__X1_confirmed_events_lmm_cov" % pname, x1[pname])
            print("ITEM_STATUS X1 %s done %.1f s" % (pname, time.time() - ti), flush=True)
            if grp is not None:
                ti = time.time()
                x2[pname] = R.to_jsonable(item_x2(R, pool))
                wr.write_item("pool__%s__X2_site_groups" % pname, x2[pname])
                print("ITEM_STATUS X2 %s done %.1f s" % (pname, time.time() - ti), flush=True)
        # report from the privacy-cleaned item files
        merged = wr.merged()["pools"]
        x1 = {p: merged[p]["X1_confirmed_events_lmm_cov"] for p in x1}
        x2 = {p: merged[p]["X2_site_groups"] for p in x2}
        finish("COMPLETE" if grp is not None else "COMPLETE for X1; X2 not run (site partition not reproduced)",
               g0r, x1, x2)
        return 0
    except R.Stop as e:
        finish("STOP " + R.sanitize(e))
        return 2
    except Exception as e:
        finish("ERROR %s: %s" % (type(e).__name__, R.sanitize(e)))
        raise


if __name__ == "__main__":
    raise SystemExit(main())
