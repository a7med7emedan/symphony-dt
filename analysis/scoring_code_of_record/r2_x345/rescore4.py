#!/usr/bin/env python3
"""R2 exploratory job 4, SYMPHONY v2, 2026-12-02. EXPLORATORY, added after the forecasts were scored (dagger).
No Stan fit, no refit of the twin, no SBC run. The only Stan executable that runs is the GQ executable of record, on
stored posterior draws, through job 1's item_2000. Imports job 1 (rescore.py, 978fc1a2...), job 2 (rescore2.py,
750f3c2d...) and job 3 (rescore3.py, cec48fe1...) for every loading, scoring, bootstrap, thinning, GQ, ESS, release and
partition line, and adds:
  G0  reproduction gate: twin class coverages (pooled_scores.json strata), Supplementary Table 33 (job 2 C4_release),
      Table 3 twin minus LOCF CRPS (pooled_scores.json), job 1 and job 2 checks, then the 2,000 draws regenerated and
      job 1's M-09 values reproduced; any mismatch stops the job before X3
  X3  the coverage rule joined with skill: per forecaster x class x window, coverage C [C_lo] and the fair-CRPS
      difference from LOCF D [D_lo, D_hi] on the comparison set; joint verdict by the rule fixed on 2 December 2026
  X4  twin class coverage at 2,000 draws beside 400, paired difference; quantile ESS on every target of the
      MDS-UPDRS-III Parkinson's disease class
  X5  primary test participants with no site group, per fold, from the partition of record
Fair CRPS of every sampled forecaster is taken by wrapping rescore.crps_samples while job 1 and job 2 build their
per-target rows: the wrapper returns the identical value and records the fair value of the same sample, computed with
rescore.crps_vec(fair=True); each recorded plain value is checked equal to the stored per-target column.
Writes only to r1_rescore4/ and /scratch/<jobid>/; never deletes; aggregates only; job 1's privacy check on every item;
cells with fewer than 10 participants suppressed."""
import argparse, hashlib, json, math, os, sys, time
sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
import pandas as pd

HOME = Path("/mnt/std-pool/homedirs/ahemedan")
R1_DIR, R2_DIR, R3_DIR, OUT_ROOT = HOME / "r1_rescore", HOME / "r1_rescore2", HOME / "r1_rescore3", HOME / "r1_rescore4"
REC_SHA = {"rescore.py": "978fc1a298f0445608caac1bf12077479bca4dd3319a5d55f87c87196cc2cba2",
           "rescore2.py": "750f3c2d2a184146555040604eb7848749f6216d482054620108c493074ceacf",
           "rescore3.py": "cec48fe19e3780bdf8e7e332091acc66190757559162f0167d2d60d7ce61c50b",
           "rescore_out.json": "431af89884a0d16f6c66d534c038203065ce4de677b698317846619700a34a7c",
           "rescore2_out.json": "31136e0d3cff6ab41966b3cd700b785271d2b926441f2872289f2d757dc99cc2",
           "pooled_scores.json": "195ac89ff751d6800b11ae4bd91100d28d3e02b5c7d5d63c5558be39f2a89025"}
GQ_SHA = "a2175c15f12e1f2016a225eb7730026209b68bf575383cbb2acb4feb12f1b300"
R3OUT_SHA_HEAD = "b2d7a119"
PREREG_NAME = "PREREG_X3_X4_X5_2026-12-02.md"
PREREG_SHA = "d58085d764b0ee96fce0b819f93726255d232464e2752141bcb9281e119443a4"
LAB4 = ("EXPLORATORY (dagger): added after the forecasts were scored; R2 job 4 (no Stan fit, no refit, no SBC; the GQ"
        " executable of record on stored draws); aggregates only")
DAG = "exploratory †"
# values of record printed in the request (3 decimals for G0.1, 4 for G0.3 and G0.4); the files are the record
PROMPT_CLASS = {("UPDRS-III", "PD"): (0.901, 0.882, 0.917, 3979, 732), ("UPDRS-III", "Prodromal"): (0.749, 0.721, 0.776, 2526, 838),
                ("MoCA", "PD"): (0.964, 0.953, 0.974, 3061, 724), ("MoCA", "Prodromal"): (0.973, 0.965, 0.981, 2260, 842),
                ("SCOPA-AUT", "PD"): (0.930, 0.917, 0.942, 3204, 731),
                ("SCOPA-AUT", "Prodromal"): (0.932, 0.916, 0.947, 2420, 851)}
PROMPT_M09 = {"MoCA": (0.9722, 1.2833), "SCOPA-AUT": (0.9347, 2.8151), "UPDRS-III": (0.8423, 5.4218)}
PROMPT_T3 = {"MoCA": [-0.0608, -0.0963, -0.0177], "SCOPA-AUT": [-0.2667, -0.3471, -0.191],
             "UPDRS-III": [0.1008, -0.0716, 0.2888]}
FCST = (("twin", "tw", False), ("lmm", "lm", False), ("lmm_cov", "lc", False), ("popref", "pr", False),
        ("locf", "lo", True))
FNAME = {"twin": "twin", "lmm": "LMM", "lmm_cov": "LMM with covariates", "popref": "population reference",
         "locf": "LOCF"}
SNAME = {"UPDRS-III": "MDS-UPDRS-III", "MoCA": "MoCA", "SCOPA-AUT": "SCOPA-AUT"}
WINDOWS = ("all", "2y")
WNAME = {"all": "all horizons", "2y": "about 2 years"}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def load_modules(r1_dir, r2_dir, r3_dir):
    sys.path.insert(0, str(r3_dir))
    import rescore3 as R3
    R, R2 = R3.load_modules(r1_dir, r2_dir)
    return R, R2, R3


# ================================================================================================ fair CRPS recorder
class Recorder:
    """Wraps R.crps_samples. Returns exactly the wrapped value; while on, records (plain, fair, sample size) of each
    call, the fair value from R.crps_vec(sample[:, None], [y], fair=True)."""

    def __init__(self, R):
        self.R, self.orig, self.on, self.buf = R, R.crps_samples, False, []
        R.crps_samples = self

    def __call__(self, x, y):
        v = self.orig(x, y)
        if self.on:
            xa = np.asarray(x, float)
            fv = float(self.R.crps_vec(xa[:, None], np.array([float(y)]), True)[0])
            self.buf.append((v, fv, int(xa.size)))
        return v

    def start(self):
        self.buf, self.on = [], True

    def stop(self):
        self.on = False
        b, self.buf = self.buf, []
        return b


def assign_load(df, buf):
    """load_fold order per target: twin, then LOCF if a last value exists, then LMM."""
    it = iter(buf)
    out = {"tw_f": [], "lo_f": [], "lo_m": [], "lm_f": []}
    worst = {"tw_plain": 0.0, "lo_plain": 0.0, "lm_plain": 0.0, "tw_fair_vs_crps_vec": 0.0}
    for q in range(len(df)):
        a = next(it)
        worst["tw_plain"] = max(worst["tw_plain"], abs(a[0] - float(df.at[q, "tw_crps"])))
        worst["tw_fair_vs_crps_vec"] = max(worst["tw_fair_vs_crps_vec"], abs(a[1] - float(df.at[q, "tw_fcrps"])))
        if float(df.at[q, "locf"]) == 1.0:
            b = next(it)
            worst["lo_plain"] = max(worst["lo_plain"], abs(b[0] - float(df.at[q, "lo_crps"])))
            out["lo_f"].append(b[1])
            out["lo_m"].append(b[2])
        else:
            out["lo_f"].append(np.nan)
            out["lo_m"].append(np.nan)
        c = next(it)
        worst["lm_plain"] = max(worst["lm_plain"], abs(c[0] - float(df.at[q, "lm_crps"])))
        out["lm_f"].append(c[1])
    left = sum(1 for _ in it)
    return out, worst, left


def assign_extend(df, buf, lm_f):
    """extend_fold order per target: regenerated LMM, LMM with covariates, population reference."""
    if len(buf) != 3 * len(df):
        return None, {"count_mismatch": True}, abs(len(buf) - 3 * len(df))
    out = {"lc_f": [], "pr_f": [], "pr_m": []}
    worst = {"lm_regen_plain": 0.0, "lm_regen_fair_vs_load": 0.0, "lc_plain": 0.0, "pr_plain": 0.0}
    for q in range(len(df)):
        a, b, c = buf[3 * q], buf[3 * q + 1], buf[3 * q + 2]
        worst["lm_regen_plain"] = max(worst["lm_regen_plain"], abs(a[0] - float(df.at[q, "lm_crps"])))
        worst["lm_regen_fair_vs_load"] = max(worst["lm_regen_fair_vs_load"], abs(a[1] - lm_f[q]))
        worst["lc_plain"] = max(worst["lc_plain"], abs(b[0] - float(df.at[q, "lc_crps"])))
        worst["pr_plain"] = max(worst["pr_plain"], abs(c[0] - float(df.at[q, "pr_crps"])))
        out["lc_f"].append(b[1])
        out["pr_f"].append(c[1])
        out["pr_m"].append(c[2])
    return out, worst, 0


# ================================================================================================ G0
def row(check, rec, rep, ok):
    return {"check": check, "value_of_record": rec, "reproduced": rep, "pass": bool(ok)}


def g0_cheap(R, R3, cfg, primary, ps, r2out, notes, rec_checks):
    rows = []
    gate = R.item_gate(cfg, primary, cfg.gate_ref)
    rows.append(row("job 1 gate: pooled twin c95, c50, CRPS and counts vs pooled_scores.json",
                    "18 values and 6 counts", "max abs diff %s" % gate["max_abs_diff"], gate["pass"]))
    chk = {"lmm_reproduction_max_abs": max(max(v.values()) for k2, v in notes.items()
                                           if k2.endswith("_lmm_reproduction_max_abs")),
           "lmm_draws_regenerated_crps_max_abs": max(v for k2, v in notes.items()
                                                     if k2.endswith("_regenerated_crps_max_abs"))}
    rows.append(row("job 2 checks: plain LMM by the general EM; LMM draws regenerated", "< 1e-6 and < 1e-9",
                    json.dumps({k: float("%.3g" % v) for k, v in chk.items()}),
                    chk["lmm_reproduction_max_abs"] < 1e-6 and chk["lmm_draws_regenerated_crps_max_abs"] < 1e-9))
    rows.append(row("fair-CRPS recorder: every recorded plain CRPS equals the stored per-target column",
                    "max abs diff 0, no unassigned call", json.dumps(rec_checks["summary"]), rec_checks["pass"]))
    # G0.1 twin class coverages, all horizons
    for k, name in R.ENDPOINTS.items():
        for cname in ("PD", "Prodromal"):
            coh = R.COHORTS[cname]
            s = R.pick(primary.df, k, coh, "all")
            mine = primary.boot(s, "tw_c95")
            st = ps["strata"]["%s|cohort=%s" % (name, coh)]
            p3 = PROMPT_CLASS[(name, cname)]
            ok = (mine == [R.r4(v) for v in st["twin_c95"]] and len(s) == st["n"] and R.npart(s) == st["n_part"])
            if not cfg.mock:
                ok = ok and [round(v, 3) for v in mine] == list(p3[:3]) and (len(s), R.npart(s)) == p3[3:]
            rows.append(row("G0.1 twin c95 %s %s, all horizons (400 draws)" % (SNAME[name], cname),
                            "%s; targets %s; participants %s" % (st["twin_c95"], st["n"], st["n_part"]),
                            "%s; targets %d; participants %d" % (mine, len(s), R.npart(s)), ok))
    # G0.2 Supplementary Table 33 (job 2 C4_release, pooled), every cell
    mine = R.to_jsonable(R.item_release(primary)["pooled"])
    ref = r2out["pools"]["primary_folds_1_3_4"]["C4_release"]["pooled"]
    worst, n, bad = R3.num_diff(mine, ref)
    same_keys = sorted(mine) == sorted(ref)
    rows.append(row("G0.2 Supplementary Table 33: rescore2_out.json C4_release.pooled, every cell",
                    "%d cells" % len(ref), "%d cells; %d numbers compared; max abs diff %s; %d mismatches; keys equal %s"
                    % (len(mine), n, worst, bad, same_keys), same_keys and n > 0 and worst == 0.0 and bad == 0))
    # G0.4 Table 3 twin minus LOCF CRPS, comparison set, all horizons
    for k, name in R.ENDPOINTS.items():
        s = R.pick(primary.df, k, None, "all", True).copy()
        s["_dp"] = s["tw_crps"] - s["lo_crps"]
        s["_df"] = s["tw_fcrps"] - s["lo_fcrps"]
        plain, fair = primary.boot(s, "_dp"), primary.boot(s, "_df")
        st = ps["cells"]["%s|all" % name]["crps_diff_twin_minus_locf"]
        ok = plain == [R.r4(v) for v in st]
        if not cfg.mock:
            ok = ok and plain == PROMPT_T3[name]
        rows.append(row("G0.4 Table 3 twin minus LOCF CRPS %s, all horizons, comparison set (plain estimator)"
                        % SNAME[name], "%s; targets %d" % (st, ps["cells"]["%s|all" % name]["n_common"]),
                        "%s; targets %d; fair estimator gives %s" % (plain, len(s), fair), ok))
    return rows


def g0_2000(R, R3, cfg, out2000, r1out):
    rows = []
    ref = r1out["M-09_2000_draws"]
    st = out2000.get("status")
    rows.append(row("G0.3 2,000 draws regenerated (thin2000, GQ of record, seed 20261021), all three folds",
                    "status done; folds %s" % ref.get("folds_done"), "status %s; folds %s" % (st, out2000.get("folds_done")),
                    st == "done" and out2000.get("folds_done") == ref.get("folds_done")))
    if st != "done":
        return rows
    gsha = out2000.get("gq_sha256")
    rows.append(row("G0.3 GQ executable sha256", GQ_SHA[:12] + "...", (gsha or "none")[:12] + "...",
                    cfg.mock or gsha == GQ_SHA))
    sizes = {f: ({m: v[m] for m in ("thin_bytes", "gq_bytes")} if isinstance(v, dict) else str(v)[:80])
             for f, v in out2000["folds"].items()}
    sizes_ref = {f: ({m: v[m] for m in ("thin_bytes", "gq_bytes")} if isinstance(v, dict) else str(v)[:80])
                 for f, v in ref["folds"].items()}
    rows.append(row("G0.3 thinned and GQ file sizes per fold (informational, not gating: CmdStan comment lines may"
                    " differ in length)", json.dumps(sizes_ref), json.dumps(sizes) + ("; equal" if sizes == sizes_ref
                                                                                      else "; differ"), True))
    for part in ("pooled", "ess"):
        mine = R.to_jsonable(out2000[part])
        worst, n, bad = R3.num_diff(mine, ref[part])
        rows.append(row("G0.3 M-09 %s, every value (job 1 rescore_out.json)" % part, "job 192137",
                        "%d numbers compared; max abs diff %s; %d mismatches" % (n, worst, bad),
                        n > 0 and worst == 0.0 and bad == 0))
    for name, (c95, fcrps) in PROMPT_M09.items():
        p = out2000["pooled"][name]
        ok = p["c95_2000"][0] == c95 and p["fair_crps_2000"][0] == fcrps
        rows.append(row("G0.3 pooled twin %s at 2,000 draws, all %d targets" % (SNAME[name], p["n_targets"]),
                        "c95 %.4f; fair CRPS %.4f" % (c95, fcrps),
                        "c95 %.4f; fair CRPS %.4f" % (p["c95_2000"][0], p["fair_crps_2000"][0]), cfg.mock or ok))
    return rows


# ================================================================================================ X3
def joint(est, lo, d, dhi):
    if lo >= 0.90 and dhi < 0:
        return "released"
    if est >= 0.90 and d < 0:
        return "released with caution"
    return "withheld"


def item_x3(R, pool, sizes):
    out = {"note": "C = held-out 95% coverage on the population of the published rule (job 1 item_release: all targets"
                   " of the class and window; LOCF on the targets with a last score); D = mean fair CRPS of the"
                   " forecaster minus that of LOCF on the comparison set (targets with a last score, pick(common=True))"
                   " of the same class and window; plain D uses the estimator of Table 3 (pairs including i = j);"
                   " participant-cluster bootstrap, B = 1,000, seed 20261021, the same resamples for every forecaster;"
                   " joint rule fixed 2 December 2026: released if C_lo >= 0.90 and D_hi < 0; released with caution if"
                   " C >= 0.90 and D < 0 and not released; withheld otherwise; verdicts from unrounded values",
           "rows": {}, "summary": {}, "rows_where_estimator_changes_joint_verdict": [], "sample_sizes": sizes}
    for fc, pre, common in FCST:
        out["summary"][fc] = {}
        for k, name in R.ENDPOINTS.items():
            for cname in ("PD", "Prodromal"):
                for w in WINDOWS:
                    key = "%s|%s|%s|%s" % (fc, name, cname, w)
                    sC = R.pick(pool.df, k, R.COHORTS[cname], w, common)
                    sD = R.pick(pool.df, k, R.COHORTS[cname], w, True).copy()
                    if R.npart(sC) < R.MIN_PART or R.npart(sD) < R.MIN_PART:
                        out["rows"][key] = R.SUPP
                        out["summary"][fc]["%s|%s|%s" % (name, cname, w)] = "suppressed"
                        continue
                    est, bs = pool.raw(sC, pre + "_c95")
                    lo, hi = np.nanquantile(bs, [0.025, 0.975])
                    r = {"n_targets_C": len(sC), "n_targets_D": len(sD), "n_part_C": R.npart(sC),
                         "n_part_D": R.npart(sD), "C": [R.r4(est), R.r4(lo), R.r4(hi)],
                         "coverage_only_verdict": R.verdict(est, lo)}
                    if fc == "locf":
                        r.update(D_fair="0 by construction", D_plain="0 by construction",
                                 joint_verdict="withheld by construction",
                                 joint_verdict_plain="withheld by construction")
                    else:
                        sD["_df"] = sD[pre + "_fcrps"] - sD["lo_fcrps"]
                        sD["_dp"] = sD[pre + "_crps"] - sD["lo_crps"]
                        d, dbs = pool.raw(sD, "_df")
                        dlo, dhi = np.nanquantile(dbs, [0.025, 0.975])
                        p, pbs = pool.raw(sD, "_dp")
                        plo, phi = np.nanquantile(pbs, [0.025, 0.975])
                        jf, jp = joint(est, lo, d, dhi), joint(est, lo, p, phi)
                        r.update(D_fair=[R.r4(d), R.r4(dlo), R.r4(dhi)], D_plain=[R.r4(p), R.r4(plo), R.r4(phi)],
                                 joint_verdict=jf, joint_verdict_plain=jp)
                        if jf != jp:
                            out["rows_where_estimator_changes_joint_verdict"].append(key)
                    out["rows"][key] = r
                    out["summary"][fc]["%s|%s|%s" % (name, cname, w)] = r["joint_verdict"]
    return out


# ================================================================================================ X4
def item_x4(R, cfg, folds, pool2, primary):
    out = {"note": "twin 95% coverage per class on all targets of the score, 2,000 draws (job 1 item_2000: every 6th"
                   " stored draw from draw 6 of each of the 8 chains, GQ of record, seed 20261021) beside the stored 400;"
                   " paired difference 2,000 - 400 per target; participant-cluster bootstrap, B = 1,000, seed 20261021;"
                   " verdict by the published rule from unrounded values; quantile ESS (job 1 ess_block: rank-free"
                   " indicator ESS of the 2.5% and 97.5% quantiles across the 8 chains, Vehtari et al. 2021) on every"
                   " target of the MDS-UPDRS-III Parkinson's disease class, all horizons",
           "same_bootstrap_participants_as_primary": bool(np.array_equal(pool2.parts, primary.parts)),
           "rows": {}, "ess_updrs3_pd_all": {}}
    df = pool2.df.copy()
    df["_d"] = df["t2_c95"] - df["tw_c95"]
    for k, name in R.ENDPOINTS.items():
        for cname in ("PD", "Prodromal"):
            for w in WINDOWS:
                key = "%s|%s|%s" % (name, cname, w)
                s = R.pick(df, k, R.COHORTS[cname], w)
                if R.npart(s) < R.MIN_PART:
                    out["rows"][key] = R.SUPP
                    continue
                e2, b2 = pool2.raw(s, "t2_c95")
                l2, h2 = np.nanquantile(b2, [0.025, 0.975])
                e4, b4 = pool2.raw(s, "tw_c95")
                l4, h4 = np.nanquantile(b4, [0.025, 0.975])
                out["rows"][key] = {"n_targets": len(s), "n_part": R.npart(s),
                                    "c95_2000": [R.r4(e2), R.r4(l2), R.r4(h2)], "verdict_2000": R.verdict(e2, l2),
                                    "c95_400": [R.r4(e4), R.r4(l4), R.r4(h4)], "verdict_400": R.verdict(e4, l4),
                                    "diff_2000_minus_400": pool2.boot(s, "_d")}
    scr = cfg.scratch_root / str(cfg.job or "nojob")
    e2s, e4s, n_sel, cov_dev = {m: [] for m in ("bulk", "tail", "q025", "q975")}, \
        {m: [] for m in ("bulk", "tail", "q025", "q975")}, 0, 0.0
    for f in R.PRIMARY:
        fo = folds[f]
        d = fo["df"]
        mask = ((d["k"] == 1) & (d["cohort"] == R.PD)).to_numpy()
        sel = d["q"].to_numpy()[mask]
        D = R.read_gq(scr / ("r1_rescore_fold_%02d" % f) / "gq2000.csv", fo["n_tgt"])
        y = d["y"].to_numpy(float)[mask]
        qs = np.quantile(D[:, sel], [0.025, 0.975], axis=0)
        cov_dev = max(cov_dev, float(np.max(np.abs(((qs[0] <= y) & (y <= qs[1])).astype(float)
                                                   - d["t2_c95"].to_numpy(float)[mask]))))
        a, b = R.ess_block(D, 8, sel), R.ess_block(fo["draws"], 8, sel)
        for m in e2s:
            e2s[m] += list(a[m])
            e4s[m] += list(b[m])
        n_sel += sel.size
        del D
    out["ess_updrs3_pd_all"] = {"n_targets": n_sel, "draws_2000": {m: R.ess_summary(v) for m, v in e2s.items()},
                                "draws_400": {m: R.ess_summary(v) for m, v in e4s.items()},
                                "gq2000_reread_coverage_max_abs_diff": cov_dev}
    return out


# ================================================================================================ X5
def item_x5(R, R3, ctx, folds, mock):
    grp, psum = R3.read_partition_of_record(R, ctx)
    if not psum["matches_expected"] and not mock:
        return {"unavailable": "partition of record did not reproduce the stored composition", "partition": psum}
    disp = lambda n: int(n) if n >= R.MIN_PART else "<10"
    groups = ["G1", "G2", "G3", "G4", "G5", "unknown site"]
    out = {"note": "primary test participants with at least one target, joined to the partition of record"
                   " (rescore3.read_partition_of_record: fold_assignments_site.csv, sha256 checked, composition equal to"
                   " site_fold_composition.csv); counts below 10, zero included, printed as <10",
           "partition_sha256": psum.get("partition_sha256"), "partition_matches_record": bool(psum["matches_expected"]),
           "per_fold": {}, "total": {}}
    tot = {g: 0 for g in groups}
    n_all = 0
    for f in R.PRIMARY:
        ii = np.unique(folds[f]["df"]["i"].to_numpy(int))
        g = grp[ii]
        n_all += ii.size
        out["per_fold"]["fold_%d" % f] = {**{x: disp(int((g == x).sum())) for x in groups},
                                         "test_participants_with_a_target": disp(ii.size)}
        for x in groups:
            tot[x] += int((g == x).sum())
    out["total"] = {**{x: disp(tot[x]) for x in groups}, "test_participants_with_a_target": disp(n_all)}
    any_unknown = tot["unknown site"] > 0
    out["any_primary_test_participant_without_a_site"] = "yes" if any_unknown else "no"
    out["supports"] = ("Supplementary Table 47 (fewer than 10 without a recorded site). Note 21's 'exactly one site"
                       " group' holds only if 'unknown site' is counted as a group." if any_unknown else
                       "Note 21 as written (every primary test participant is in one of G1 to G5); Table 47's '<10'"
                       " is a suppressed zero.")
    return out


# ================================================================================================ report
def F(v, nd=4):
    return ("%%.%df" % nd) % v if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v)


def ci(c, nd=4):
    if not isinstance(c, list):
        return str(c)
    return "%s [%s, %s]" % (F(c[0], nd), F(c[1], nd), F(c[2], nd))


def report(doc, g0r, x3, x4, x5, sha4):
    L = ["# X3, X4, X5: SYMPHONY v2, R2 exploratory job 4", "",
         "Label: %s." % doc["label"], "",
         "Job id: %s. Status: %s. Seconds: %s. Mock: %s." % (doc["job_id"], doc["status"], doc.get("seconds"),
                                                           doc["mock"]),
         "Script rescore4.py sha256 `%s`. Bootstrap seed %d (B = 1,000); GQ seed %d; LMM seed %d; comparators seed %d."
         % (sha4, doc["seeds"]["bootstrap"], doc["seeds"]["gq"], doc["seeds"]["lmm"], doc["seeds"]["comparators"]),
         "Python %s, numpy %s, pandas %s." % (doc["python"], doc["numpy"], doc["pandas"]), "",
         "## Inputs (sha256)", "", "| input | sha256 |", "|---|---|"]
    for k, v in doc["input_sha256"].items():
        L.append("| `%s` | `%s` |" % (k, v))
    L += ["", "## Gate 0, reproduction", "", "| | check | value of record | reproduced |", "|---|---|---|---|"]
    for r in g0r["rows"]:
        L.append("| %s | %s | %s | %s |" % ("PASS" if r["pass"] else "FAIL", r["check"], r["value_of_record"],
                                           r["reproduced"]))
    L += ["", "Gate 0: **%s**." % ("PASS" if g0r["pass"] else "FAIL"), ""]
    if x3:
        L += ["## X3, coverage rule joined with skill (%s)" % DAG, "",
              "C on the population of the published rule; D = fair CRPS of the forecaster minus LOCF on the comparison"
              " set; plain D with the Table 3 estimator. Joint verdict uses the fair D.", "",
              "| forecaster | score | cohort | window | targets C | targets D | participants C | C [C_lo, hi] |"
              " D fair [lo, hi] | D plain [lo, hi] | coverage-only | joint |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for key in ["%s|%s|%s|%s" % (fc, sc, coh, w) for fc, _, _ in FCST for sc in ("UPDRS-III", "MoCA", "SCOPA-AUT")
                    for coh in ("PD", "Prodromal") for w in WINDOWS]:
            r = x3["rows"].get(key, {"suppressed": True})
            fc, sc, coh, w = key.split("|")
            if r.get("suppressed"):
                L.append("| %s | %s | %s | %s | suppressed (<10 participants) | | | | | | | |"
                         % (FNAME[fc], SNAME[sc], coh, WNAME[w]))
                continue
            L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                FNAME[fc], SNAME[sc], coh, WNAME[w], r["n_targets_C"], r["n_targets_D"], r["n_part_C"], ci(r["C"]),
                ci(r["D_fair"]), ci(r["D_plain"]), r["coverage_only_verdict"], r["joint_verdict"]))
        L += ["", "Joint verdicts (fair D), classes x windows:", "",
              "| forecaster | " + " | ".join("%s %s %s" % (SNAME[s], c, "all" if w == "all" else "2y")
                                            for s in ("UPDRS-III", "MoCA", "SCOPA-AUT") for c in ("PD", "Prodromal")
                                            for w in WINDOWS) + " |",
              "|---|" + "---|" * 12]
        for fc in [x[0] for x in FCST]:
            d = x3["summary"].get(fc, {})
            L.append("| %s | %s |" % (FNAME[fc], " | ".join(str(d.get("%s|%s|%s" % (s, c, w), "-"))
                                                          for s in ("UPDRS-III", "MoCA", "SCOPA-AUT")
                                                          for c in ("PD", "Prodromal") for w in WINDOWS)))
        ch = x3["rows_where_estimator_changes_joint_verdict"]
        L += ["", "Rows where the plain estimator would change the joint verdict: %s." % (", ".join(ch) if ch else "none"),
              "", "Forecast sample sizes behind the fair CRPS (aggregates): %s." % json.dumps(x3["sample_sizes"]), ""]
    if x4:
        L += ["## X4, twin class coverage at 2,000 draws (%s)" % DAG, "",
              "Bootstrap participants identical to the primary pool: %s." % x4["same_bootstrap_participants_as_primary"],
              "", "| score | cohort | window | targets | participants | 2,000 draws C [lo, hi] | verdict 2,000 |"
                  " 400 draws C [lo, hi] | verdict 400 | 2,000 - 400 [lo, hi] |", "|---|---|---|---|---|---|---|---|---|---|"]
        for key in ["%s|%s|%s" % (sc, coh, w) for sc in ("UPDRS-III", "MoCA", "SCOPA-AUT") for coh in ("PD", "Prodromal")
                    for w in WINDOWS]:
            r = x4["rows"].get(key, {"suppressed": True})
            sc, coh, w = key.split("|")
            if r.get("suppressed"):
                L.append("| %s | %s | %s | suppressed (<10 participants) | | | | | | |" % (SNAME[sc], coh, WNAME[w]))
                continue
            L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                SNAME[sc], coh, WNAME[w], r["n_targets"], r["n_part"], ci(r["c95_2000"]), r["verdict_2000"],
                ci(r["c95_400"]), r["verdict_400"], ci(r["diff_2000_minus_400"])))
        e = x4["ess_updrs3_pd_all"]
        L += ["", "Quantile ESS across 8 chains, every target of MDS-UPDRS-III Parkinson's disease, all horizons"
                  " (%s targets):" % e["n_targets"], "",
              "| draws | quantile | min | 5th pct | median | share < 400 |", "|---|---|---|---|---|---|"]
        for dk, dn in (("draws_2000", "2,000"), ("draws_400", "400")):
            for m, mn in (("q025", "2.5%"), ("q975", "97.5%"), ("bulk", "bulk"), ("tail", "tail")):
                s = e[dk][m] or {}
                L.append("| %s | %s | %s | %s | %s | %s |" % (dn, mn, F(s.get("min"), 1), F(s.get("q05"), 1),
                                                              F(s.get("median"), 1), F(s.get("share_below_400"))))
        L += ["", "Re-read GQ file vs item_2000 coverage, max abs diff: %s." % e["gq2000_reread_coverage_max_abs_diff"], ""]
    if x5:
        L += ["## X5, primary test participants without a site group (%s)" % DAG, ""]
        if "unavailable" in x5:
            L.append("UNAVAILABLE: %s." % x5["unavailable"])
        else:
            gs = ["G1", "G2", "G3", "G4", "G5", "unknown site", "test_participants_with_a_target"]
            L += ["Partition sha256 `%s`; reproduces the record: %s." % (x5["partition_sha256"],
                                                                          x5["partition_matches_record"]), "",
                  "| fold | " + " | ".join(gs) + " |", "|---|" + "---|" * len(gs)]
            for f, d in list(x5["per_fold"].items()) + [("total", x5["total"])]:
                L.append("| %s | %s |" % (f, " | ".join(str(d[g]) for g in gs)))
            L += ["", "Any primary test participant without a site: %s." % x5["any_primary_test_participant_without_a_site"],
                  "The count supports: %s" % x5["supports"], ""]
    L += ["## Methods (%s)" % DAG, "",
          "**X3.** Stored forecasts of folds 1, 3 and 4 (1,601 test participants) were rescored with the code of record"
          " of jobs 1 and 2, with no model fitted. For each forecaster, score and cohort, coverage of the 95% central"
          " interval was taken on the population of the published release rule. The skill term was the mean fair CRPS"
          " (pairs i != j) of the forecaster minus that of last observation carried forward, on targets with a last"
          " score. Intervals came from a participant cluster bootstrap (1,000 resamples, seed 20261021) shared by all"
          " forecasters. The joint rule, fixed before any number was computed, releases a class when the lower coverage"
          " bound is at least 0.90 and the upper bound of the CRPS difference is below zero.", "",
          "**X4.** The 2,000 draws were regenerated from the stored chains with the generated-quantities executable of"
          " record (every sixth draw from the sixth, 250 per chain, seed 20261021). Twin coverage per class was compared"
          " with the stored 400 draws on the same targets and bootstrap resamples. Quantile effective sample sizes of"
          " the 2.5% and 97.5% quantiles were computed across the eight chains for every MDS-UPDRS-III target in"
          " Parkinson's disease.", "",
          "**X5.** Test participants of the primary folds with at least one target were joined to the site partition"
          " of record fixed in preprocessing. Participants without a recorded site were counted per fold; counts below"
          " 10 are suppressed.", "",
          "## Answers", "",
          "(a) Did any of X3, X4 or X5 already exist? No (read-only search of the Mac exports and of the cluster folders"
          " and job history, 2 December 2026). Before this job, twin minus LOCF CRPS existed per score and"
          " window only, the 2,000-draw results per score only (job 192137), and the no-site count for the pool only"
          " (job 194712).",
          "(b) Did every Gate 0 value reproduce exactly? %s." % ("Yes" if g0r["pass"] else "No; see the FAIL rows")]
    return "\n".join(L) + "\n"


DEV = """# Deviations from the request (R2 exploratory job 4)

1. Mock run. The mock run was done before submission, on a synthetic tree (no PPMI data), in the manuscript chat's
   workspace, with jobs 1 and 2 run on the same mock to produce the reference outputs; it was not repeated on the
   cluster, so the cluster run went straight to sbatch. The cluster run carries every check itself (Gate 0).
2. CRPS estimator per forecaster in X3 (joint verdict on the fair D; plain D reported beside it):
   - twin: fair over the 400 stored draws (job 1 tw_fcrps, crps_vec fair=True);
   - LMM: fair over its 2,000 clipped-normal draws (score_fold.py stream, seed 20261022);
   - LMM with covariates: fair over its 2,000 clipped-normal draws (job 2, seed 20261134 + fold);
   - population reference: fair over its training-score sample of the cell (job 2, at most 2,000, subsample seed
     20261234 + fold);
   - LOCF: fair over its sample, last value plus the training residuals of the horizon bin, clipped (score_fold.py;
     bins with fewer than 30 residuals use the score's pooled residuals). LOCF's CRPS of record is computed from this
     sample with crps_samples, so the fair estimator applies to it directly and no substitute was needed.
   For LOCF and the population reference the sample is the forecast distribution itself; the plain value is that
   distribution's exact CRPS and the fair value treats it as a sample. This is why the plain D is printed beside the
   fair D and any verdict that turns on the estimator is listed.
3. Fair CRPS values were captured by wrapping rescore.crps_samples while job 1 and job 2 built their per-target rows.
   The wrapper returns the identical value; the fair value of the same sample comes from rescore.crps_vec. No scoring
   function was rewritten. Every recorded plain value was checked equal to the stored per-target column (Gate 0).
4. X3 coverage population: LOCF's coverage uses its comparison set (targets with a last score), as in the published
   rule (job 1 FORECASTERS), because LOCF has no forecast without a last score. The other forecasters use all targets.
5. Verdict words: the coverage-only verdict keeps job 1's words (release, caution, withhold); the joint verdict uses
   the rule's words (released, released with caution, withheld).
6. G0.1 was checked at four decimals against pooled_scores.json, stricter than the three printed in the request.
7. X5: zero is printed as <10, as asked. To state which sentence the count supports, a yes/no on whether any primary
   test participant lacks a site is also printed; it carries no small count.
8. X4 also reports bulk and tail ESS beside the two quantile ESS, from the same job 1 function.
"""


def csv_rows(x3, x4, x5, sha4):
    rows = []

    def add(item, key, pop, num, den, v):
        if isinstance(v, list):
            val, lo, hi = v
        else:
            val, lo, hi = v, "", ""
        rows.append({"item": item, "row_key": key, "population": pop, "numerator": num, "denominator": den,
                     "value": val, "lower": lo, "upper": hi, "label": DAG, "script_sha256": sha4})
    for key, r in (x3 or {}).get("rows", {}).items():
        if r.get("suppressed"):
            add("X3", key, "suppressed", "", "", "<10 participants")
            continue
        n = r["n_targets_C"]
        add("X3", key + "|C", "C population", int(round(r["C"][0] * n)) if r["C"][0] is not None else "", n, r["C"])
        add("X3", key + "|D_fair", "comparison set", "", r["n_targets_D"], r["D_fair"])
        add("X3", key + "|D_plain", "comparison set", "", r["n_targets_D"], r["D_plain"])
        add("X3", key + "|joint_verdict", "", "", "", r["joint_verdict"])
    for key, r in (x4 or {}).get("rows", {}).items():
        if r.get("suppressed"):
            add("X4", key, "suppressed", "", "", "<10 participants")
            continue
        n = r["n_targets"]
        add("X4", key + "|c95_2000", "all targets", int(round(r["c95_2000"][0] * n)), n, r["c95_2000"])
        add("X4", key + "|c95_400", "all targets", int(round(r["c95_400"][0] * n)), n, r["c95_400"])
        add("X4", key + "|diff_2000_minus_400", "all targets", "", n, r["diff_2000_minus_400"])
        add("X4", key + "|verdict_2000", "", "", "", r["verdict_2000"])
        add("X4", key + "|verdict_400", "", "", "", r["verdict_400"])
    if x4:
        e = x4["ess_updrs3_pd_all"]
        for dk in ("draws_2000", "draws_400"):
            for m in ("q025", "q975", "bulk", "tail"):
                for s, v in (e[dk][m] or {}).items():
                    add("X4", "ess|UPDRS-III|PD|all|%s|%s|%s" % (dk, m, s), "all targets", "", e["n_targets"], v)
    if x5 and "per_fold" in x5:
        for f, d in list(x5["per_fold"].items()) + [("total", x5["total"])]:
            for g, v in d.items():
                add("X5", "%s|%s" % (f, g), "primary test participants with a target", v, "", v)
    for r in rows:
        for c in ("numerator", "denominator", "value"):
            if isinstance(r[c], int) and not isinstance(r[c], bool) and 1 <= r[c] <= 9:
                r[c] = "<10"
    return pd.DataFrame(rows)


# ================================================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock-root", default=None, help="test only: run against a mock tree")
    ap.add_argument("--r1-dir", default=str(R1_DIR))
    ap.add_argument("--r2-dir", default=str(R2_DIR))
    ap.add_argument("--r3-dir", default=str(R3_DIR))
    ap.add_argument("--out", default=None)
    ap.add_argument("--mock-continue", action="store_true", help="test only: continue past a Gate 0 failure")
    args = ap.parse_args()
    mock = bool(args.mock_root)
    r1_dir, r2_dir, r3_dir = Path(args.r1_dir), Path(args.r2_dir), Path(args.r3_dir)
    out_root = Path(args.out) if args.out else (Path(args.mock_root) / "r1_rescore4" if mock else OUT_ROOT)
    m = Path(args.mock_root).resolve() if mock else None
    r1out_p = (m / "r1_rescore" if mock else r1_dir) / "out" / "rescore_out.json"
    r2out_p = (m / "r1_rescore2" if mock else r2_dir) / "out" / "rescore2_out.json"
    r3out_p = (m / "r1_rescore3" if mock else r3_dir) / "out" / "rescore3_out.json"
    hold = (m / "HOLD") if mock else (HOME / "symphony_holdout")
    paths = {"rescore.py": r1_dir / "rescore.py", "rescore2.py": r2_dir / "rescore2.py",
             "rescore3.py": r3_dir / "rescore3.py", "rescore_out.json": r1out_p, "rescore2_out.json": r2out_p,
             "pooled_scores.json": hold / "cv_pooled" / "pooled_scores.json", PREREG_NAME: out_root / PREREG_NAME}
    shas = {k: sha(p) if Path(p).exists() else "MISSING" for k, p in paths.items()}
    shas["rescore3_out.json"] = sha(r3out_p) if r3out_p.exists() else "MISSING"
    bad = [k for k, v in REC_SHA.items() if shas[k] != v]
    if shas[PREREG_NAME] != PREREG_SHA:
        bad.append(PREREG_NAME)
    if not mock and not shas["rescore3_out.json"].startswith(R3OUT_SHA_HEAD):
        bad.append("rescore3_out.json")
    print("INPUT_SHA256", json.dumps(shas), flush=True)
    if bad and not mock:
        print("STOP sha256 differs from the record for: %s; nothing computed" % ", ".join(bad), flush=True)
        return 2
    if bad:
        print("MOCK: sha differences expected for", ", ".join(bad), flush=True)
    R, R2, R3 = load_modules(r1_dir, r2_dir, r3_dir)
    cfg = R.make_cfg(argparse.Namespace(mock_root=args.mock_root, gate_ref=None, fullfit_dir=None, items="core"))
    if not mock and not cfg.job:
        print("STOP run through sbatch (no SLURM_JOB_ID); nothing written", flush=True)
        return 2
    if mock:
        R3.PART_FILE = m / "r1_rescore3" / "in" / "fold_assignments_site.csv"
        R3.PART_SHA = sha(R3.PART_FILE)
    sha4 = sha(Path(__file__).resolve())
    t0 = time.time()
    wr = R.Writer(out_root)
    doc = wr.doc
    doc.update(label=LAB4, status="running", job_id=cfg.job or "none", mock=mock, script_sha256=sha4,
               input_sha256=shas, started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               python=sys.version.split()[0], numpy=np.__version__, pandas=pd.__version__,
               seeds={"bootstrap": R.SEED_BOOT, "gq": R.SEED_GQ, "lmm": R.SEED_LMM, "comparators": R2.SEED_CMP,
                      "ess_targets_m09": R.SEED_ESS})
    state = {"g0": None, "x3": None, "x4": None, "x5": None}

    def finish(status):
        doc["status"] = status
        doc["seconds"] = round(time.time() - t0, 1)
        mg = wr.merged()
        wr._atomic("rescore4_out.json", json.dumps(mg, sort_keys=True, separators=(",", ":")) + "\n")
        g0r = mg.get("G0_reproduction") or {"rows": [], "pass": False}
        wr._atomic("X3_X4_X5_REPORT.md", report(doc, g0r, mg.get("X3_coverage_and_skill"),
                                                 mg.get("X4_classes_2000_draws"), mg.get("X5_site_count"), sha4))
        dev = DEV + "".join("\n%d. %s\n" % (9 + j, t) for j, t in enumerate(doc.get("_runtime_deviations", [])))
        wr._atomic("DEVIATIONS.md", dev)
        if mg.get("X3_coverage_and_skill") or mg.get("X4_classes_2000_draws"):
            wr._atomic("x3_x4_x5.csv", csv_rows(mg.get("X3_coverage_and_skill"), mg.get("X4_classes_2000_draws"),
                                                mg.get("X5_site_count"), sha4).to_csv(index=False))
        hashes = [(sha(p), str(p)) for p in sorted(doc.get("_inputs", [])) if Path(p).exists()]
        hashes += [(sha(p), p.name) for p in sorted(wr.dir.glob("*")) if p.is_file() and p.name != "HASHES.sha256"
                   and not p.name.startswith(".tmp_")]
        wr._atomic("HASHES.sha256", "".join("%s  %s\n" % h for h in hashes))
        print("STATUS", status, "seconds", doc["seconds"], flush=True)
        for nm in ("X3_X4_X5_REPORT.md", "DEVIATIONS.md", "rescore4_out.json", "x3_x4_x5.csv"):
            p = wr.dir / nm
            if p.exists():
                print("OUTPUT %s sha256 %s" % (nm, sha(p)), flush=True)

    try:
        R.preflight(cfg)
        ctx = R.load_context(cfg)
        R.FORECASTERS = R.FORECASTERS + (("lmm_cov", "lc", False), ("popref", "pr", False))   # as job 2
        rec = Recorder(R)
        notes, folds, rec_sum, rec_ok = {}, {}, {}, True
        inputs = [paths[k] for k in paths] + [r3out_p, ctx.spl / "fold_assignments.csv",
                                              ctx.spl / "site_fold_composition.csv", ctx.pre / "baseline.csv",
                                              R3.PART_FILE, cfg.gq]
        szs = {"lo_m": [], "pr_m": []}
        for f in R.PRIMARY:
            tl = time.time()
            root = cfg.hold / ("fold_%02d_ho" % f)
            rec.start()
            fo = R.load_fold(f, cfg, ctx, "score")
            buf = rec.stop()
            if not fo["converged"] or fo["reg"].get("target_scores_match") is False:
                finish("STOP fold_%d not converged or per-target scores differ from target_scores.csv" % f)
                return 2
            a1, w1, left = assign_load(fo["df"], buf)
            rec.start()
            fo = R2.extend_fold(R, f, fo, cfg, ctx, notes)
            buf2 = rec.stop()
            a2, w2, mis = assign_extend(fo["df"], buf2, a1["lm_f"])
            ok = left == 0 and mis == 0 and a2 is not None and \
                max(list(w1.values()) + [v for v in w2.values() if isinstance(v, float)]) <= 1e-9
            rec_ok &= ok
            rec_sum["fold_%d" % f] = {"unassigned_calls": int(left + mis),
                                      "max_abs_diff": float("%.3g" % max(list(w1.values()) +
                                                                         [v for v in w2.values() if isinstance(v, float)]))}
            if a2 is None:
                finish("STOP fold_%d: recorder call count does not match job 2's targets" % f)
                return 2
            df = fo["df"]
            df["lo_fcrps"], df["lm_fcrps"] = a1["lo_f"], a1["lm_f"]
            df["lc_fcrps"], df["pr_fcrps"] = a2["lc_f"], a2["pr_f"]
            szs["lo_m"] += [v for v in a1["lo_m"] if np.isfinite(v)]
            szs["pr_m"] += a2["pr_m"]
            folds[f] = fo
            inputs += [root / "stan_data_fit.json", root / "stan_data_targets.json", root / "targets_meta.csv",
                       root / "score" / "gq_ho.csv"]
            print("LOAD_STATUS fold_%d done %.1f s; recorder %s" % (f, time.time() - tl, json.dumps(rec_sum["fold_%d" % f])),
                  flush=True)
        doc["_inputs"] = [str(p) for p in inputs]
        sizes = {k: {"min": int(np.min(v)), "median": float(np.median(v)), "max": int(np.max(v))} for k, v in szs.items()}
        sizes = {"locf_sample": sizes["lo_m"], "popref_sample": sizes["pr_m"], "twin_draws": 400, "lmm_draws": R.M_LMM,
                 "lmm_cov_draws": R.M_LMM}
        primary = R.Pool("primary", [folds[f]["df"] for f in R.PRIMARY])
        ps = json.loads(paths["pooled_scores.json"].read_text())
        r1out, r2out = json.loads(r1out_p.read_text()), json.loads(r2out_p.read_text())
        rows = g0_cheap(R, R3, cfg, primary, ps, r2out, notes,
                        {"summary": rec_sum, "pass": bool(rec_ok)})
        g0r = {"rows": rows, "pass": all(r["pass"] for r in rows)}
        wr.write_item("G0_reproduction", g0r)
        for r in rows:
            print("G0_ROW", "PASS" if r["pass"] else "FAIL", "|", r["check"], "|", r["value_of_record"], "|",
                  r["reproduced"], flush=True)
        if not g0r["pass"] and not (mock and args.mock_continue):
            finish("FAIL: Gate 0 (before the 2,000 draws); no X3, X4 or X5 number computed")
            return 2
        t2 = time.time()
        out2000 = R.item_2000(cfg, folds)
        print("M-09 regenerated %.1f s, status %s" % (time.time() - t2, out2000.get("status")), flush=True)
        rows += g0_2000(R, R3, cfg, out2000, r1out)
        g0r = {"rows": rows, "pass": all(r["pass"] for r in rows)}
        wr.write_item("G0_reproduction", g0r)
        for r in rows[-8:]:
            print("G0_ROW", "PASS" if r["pass"] else "FAIL", "|", r["check"], "|", r["value_of_record"], "|",
                  r["reproduced"], flush=True)
        if not g0r["pass"] and not (mock and args.mock_continue):
            finish("FAIL: Gate 0 (2,000 draws); no X3, X4 or X5 number computed")
            return 2
        doc["status"] = "Gate 0 passed; running X3, X4, X5"
        ti = time.time()
        wr.write_item("X3_coverage_and_skill", item_x3(R, primary, sizes))
        print("ITEM_STATUS X3 done %.1f s" % (time.time() - ti), flush=True)
        ti = time.time()
        pool2 = R.Pool("x4", [folds[f]["df"] for f in R.PRIMARY])
        wr.write_item("X4_classes_2000_draws", item_x4(R, cfg, folds, pool2, primary))
        print("ITEM_STATUS X4 done %.1f s" % (time.time() - ti), flush=True)
        ti = time.time()
        try:
            x5 = item_x5(R, R3, ctx, folds, mock)
        except (R.Stop, Exception) as e:
            x5 = {"unavailable": "%s: %s" % (type(e).__name__, R.sanitize(e))}
        wr.write_item("X5_site_count", x5)
        print("ITEM_STATUS X5 %s %.1f s" % ("UNAVAILABLE" if "unavailable" in x5 else "done", time.time() - ti),
              flush=True)
        scr = cfg.scratch_root / str(cfg.job or "nojob")
        doc["_inputs"] += [str(scr / ("r1_rescore_fold_%02d" % f) / "gq2000.csv") for f in R.PRIMARY]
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
