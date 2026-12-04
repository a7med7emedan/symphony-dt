#!/usr/bin/env python3
"""R2 exploratory job 9 (X9), SYMPHONY v2, 2026-12-04. EXPLORATORY (dagger): motor forecasts in Parkinson's disease
rated on medication. Questions and rules fixed before computation in QUESTIONS_X9_medication_2026-12-04.md.
Stored fold posteriors and forecast draws of record only; nothing is refitted (the two mixed models are the fits of
jobs 1 and 2, rebuilt by their own code). Imports jobs 1 to 4. Writes only to r1_rescore9/; aggregates only; never
deletes."""
import argparse, hashlib, json, sys, time
sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
import pandas as pd
from math import erf, sqrt

HOME = Path("/mnt/std-pool/homedirs/ahemedan")
DIRS = {"r1": HOME / "r1_rescore", "r2": HOME / "r1_rescore2", "r3": HOME / "r1_rescore3", "r4": HOME / "r1_rescore4"}
OUT_ROOT = HOME / "r1_rescore9"
REC_SHA = {"rescore.py": "978fc1a298f0445608caac1bf12077479bca4dd3319a5d55f87c87196cc2cba2",
           "rescore2.py": "750f3c2d2a184146555040604eb7848749f6216d482054620108c493074ceacf",
           "rescore3.py": "cec48fe19e3780bdf8e7e332091acc66190757559162f0167d2d60d7ce61c50b",
           "rescore4.py": "d9d00a62245a511c5f2dca98ebf647b57775f76410f03990ebf6be3f0ffa4b8c",
           "rescore2_out.json": "31136e0d3cff6ab41966b3cd700b785271d2b926441f2872289f2d757dc99cc2"}
SPEC = {"QUESTIONS_X9_medication_2026-12-04.md": "f8e1ec6f9b3f4baab84f3e44b9db497508fb7349c05ac99a77af6d5403830e2a"}
LAB = ("EXPLORATORY (dagger): added after the forecasts were scored; R2 job 9 (X9); motor forecasts on medication;"
       " stored forecasts of record; aggregates only")
FC = (("twin", "tw"), ("LMM", "lm"), ("LMM with covariates", "lc"))
Z975 = 1.959963984540054
TOL = 0.0001
STATE_ORDER = ["OFF", "ON", "treated, state unrecorded", "untreated", "no fitted motor score", "no visit match"]
DOSE_ORDER = ["within 10% of the carried dose", "increased by more than 10%", "decreased by more than 10%",
              "dose unrecorded at the target", "dose unrecorded at the last fitted visit"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def ncdf(x):
    return 0.5 * (1.0 + np.vectorize(erf)(x / sqrt(2.0)))


def load_ledd(R, ctx):
    """LEDD by visit, as job 1 reads it (visits.csv: patno, a years column, ledd)."""
    vp = ctx.pre / "visits.csv"
    head = pd.read_csv(vp, nrows=0).columns.tolist()
    tcol = next((c for c in R.TIME_CANDIDATES if c in head), None)
    if tcol is None or "patno" not in head or "ledd" not in head:
        raise R.Stop("visits.csv lacks patno, ledd or a years column")
    v = pd.read_csv(vp, usecols=["patno", tcol, "ledd"])
    pos = {p: j for j, p in enumerate(ctx.participants)}
    v["ix"] = v["patno"].map(pos)
    v = v.dropna(subset=["ix", tcol])
    out = {}
    for j, g in v.groupby("ix"):
        o = np.argsort(g[tcol].to_numpy(float), kind="mergesort")
        out[int(j)] = (g[tcol].to_numpy(float)[o], g["ledd"].to_numpy(float)[o])
    return out


def per_target(R, R2, fo, lab, vis):
    """Interval bounds, medians, misses and continuous PIT of the three forecasters; exam states; dose change."""
    df, draws, L, U = fo["df"], fo["draws"], fo["L"], fo["U"]
    n = len(df)
    y = df["y"].to_numpy(float)
    k = df["k"].to_numpy(int)
    qs = np.quantile(draws, [0.025, 0.5, 0.975], axis=0)
    col = {"tw_lo": qs[0], "tw_med": qs[1], "tw_hi": qs[2], "tw_pit": (draws <= y[None, :]).mean(axis=0)}
    for pre in ("lm", "lc"):
        for c in ("lo", "med", "hi", "pit"):
            col["%s_%s" % (pre, c)] = np.full(n, np.nan)
    for q in range(n):
        i, kk, t = int(df.at[q, "i"]), int(df.at[q, "k"]), float(df.at[q, "t"])
        lo_, hi_ = L[kk - 1], U[kk - 1]
        th = fo["lmm"][kk]
        bh, Vb = fo["cond"][(i, kk)]
        xv = np.array([1.0, t])
        mu, sd = float(xv @ (th["beta"] + bh)), float(np.sqrt(xv @ Vb @ xv + th["s2"]))
        mu2, sd2 = fo["lcmu"][q]
        for pre, m, s in (("lm", mu, sd), ("lc", mu2, sd2)):
            col[pre + "_lo"][q] = min(max(m - Z975 * s, lo_), hi_)
            col[pre + "_hi"][q] = min(max(m + Z975 * s, lo_), hi_)
            col[pre + "_med"][q] = min(max(m, lo_), hi_)
            col[pre + "_pit"][q] = 1.0 if y[q] >= hi_ else float(ncdf(np.array([(y[q] - m) / s]))[0])
    chk = {}
    for pre in ("tw", "lm", "lc"):
        col[pre + "_below"] = (y < col[pre + "_lo"]).astype(float)
        col[pre + "_above"] = (y > col[pre + "_hi"]).astype(float)
        col[pre + "_err"] = y - col[pre + "_med"]
        cov = 1.0 - col[pre + "_below"] - col[pre + "_above"]
        chk[pre] = float(np.max(np.abs(cov - df[pre + "_c95"].to_numpy(float))))
    # exam state at the target and at the last fitted motor score; dose change last fitted visit -> target
    obs = fo["obs"]
    lastm = obs[obs["test"] & (obs["k"] == 1)].groupby("i")["t"].max()
    st_t, st_l, dose = [], [], []
    for q in range(n):
        i, t = int(df.at[q, "i"]), float(df.at[q, "t"])
        if k[q] != 1:
            st_t.append(None); st_l.append(None); dose.append(None)
            continue
        st_t.append(R2.state_at(lab, i, t))
        tl = lastm.get(i, np.nan)
        st_l.append("no fitted motor score" if not np.isfinite(tl) else R2.state_at(lab, i, float(tl)))
        a = R.ledd_at(vis, i, float(fo["anchor"].get(i, np.nan)))
        b = R.ledd_at(vis, i, t)
        if np.isnan(a):
            dose.append(DOSE_ORDER[4])
        elif np.isnan(b):
            dose.append(DOSE_ORDER[3])
        elif abs(b - a) <= 0.10 * a:
            dose.append(DOSE_ORDER[0])
        elif b > a:
            dose.append(DOSE_ORDER[1])
        else:
            dose.append(DOSE_ORDER[2])
    col["state_target"], col["state_last"], col["dose_group"] = st_t, st_l, dose
    return col, chk


def set_cols(pool, f, col):
    m = (pool.df["fold"] == f).to_numpy()
    qq = pool.df.loc[m, "q"].to_numpy(int)
    for name, v in col.items():
        arr = np.asarray(v, dtype=object if name in ("state_target", "state_last", "dose_group") else float)
        if name not in pool.df:
            pool.df[name] = None if arr.dtype == object else np.nan
        pool.df.loc[m, name] = arr[qq]


def merge_small(R, s, gcol, order):
    """Groups in the stated order; a group with fewer than 10 participants is merged with the next group (the previous
    one if it is last), repeatedly. Returns [(label, frame, merged_from)]."""
    groups = [[g, [g]] for g in order if (s[gcol] == g).any()]
    groups += [[g, [g]] for g in sorted(set(s[gcol].dropna()) - set(order))]
    merges = []
    while len(groups) > 1:
        small = [j for j, (lbl, members) in enumerate(groups) if R.npart(s[s[gcol].isin(members)]) < R.MIN_PART]
        if not small:
            break
        j = small[0]
        nb = j + 1 if j + 1 < len(groups) else j - 1
        a, b = groups[min(j, nb)], groups[max(j, nb)]
        merges.append("'%s' merged with '%s' (fewer than 10 participants)" % (groups[j][0], groups[nb][0]))
        groups[min(j, nb)] = [a[0] + " + " + b[0], a[1] + b[1]]
        del groups[max(j, nb)]
    out = []
    for lbl, members in groups:
        ss = s[s[gcol].isin(members)]
        out.append((lbl, ss, members))
    return out, merges


def group_row(R, pool, ss):
    if R.npart(ss) < R.MIN_PART:
        return R.SUPP
    r = {"n_targets": len(ss), "n_part": R.npart(ss)}
    for name, pre in FC:
        r[name] = {"c95": pool.boot(ss, pre + "_c95"), "c50": pool.boot(ss, pre + "_c50"),
                   "w95": pool.boot(ss, pre + "_w95"), "signed_error": pool.boot(ss, pre + "_err"),
                   "share_below": pool.boot(ss, pre + "_below"), "share_above": pool.boot(ss, pre + "_above")}
    return r


def split_table(R, pool, s, gcol, order):
    groups, merges = merge_small(R, s, gcol, order)
    rows = {}
    for lbl, ss, members in groups:
        rows[lbl] = group_row(R, pool, ss)
    return {"groups": rows, "merges": merges}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock-root", default=None)
    for kk in DIRS:
        ap.add_argument("--%s-dir" % kk, default=str(DIRS[kk]))
    args = ap.parse_args()
    mock = bool(args.mock_root)
    d = {kk: Path(getattr(args, "%s_dir" % kk)) for kk in DIRS}
    m = Path(args.mock_root).resolve() if mock else None
    out_root = (m / "r1_rescore9") if mock else OUT_ROOT
    r2out_p = (m / "r1_rescore2" if mock else d["r2"]) / "out" / "rescore2_out.json"
    paths = {"rescore.py": d["r1"] / "rescore.py", "rescore2.py": d["r2"] / "rescore2.py",
             "rescore3.py": d["r3"] / "rescore3.py", "rescore4.py": d["r4"] / "rescore4.py",
             "rescore2_out.json": r2out_p}
    for nm in SPEC:
        paths[nm] = out_root / nm
    shas = {kk: sha(p) if Path(p).exists() else "MISSING" for kk, p in paths.items()}
    bad = [kk for kk, v in list(REC_SHA.items()) + list(SPEC.items()) if shas[kk] != v]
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
    t0 = time.time()
    sha9 = sha(Path(__file__).resolve())
    wr = R.Writer(out_root)
    doc = wr.doc
    doc.update(label=LAB, status="running", job_id=cfg.job or "none", mock=mock, script_sha256=sha9,
               input_sha256=shas, python=sys.version.split()[0], numpy=np.__version__, pandas=pd.__version__)
    res = {}

    def finish(status):
        doc["status"] = status
        doc["seconds"] = round(time.time() - t0, 1)
        clean = wr.write_item("X9_results", res)["result"]
        mg = wr.merged()
        wr._atomic("rescore9_out.json", json.dumps(mg, sort_keys=True, separators=(",", ":")) + "\n")
        wr._atomic("X9_REPORT.md", report(doc, clean, sha9))
        hs = [(sha(p), p.name) for p in sorted(wr.dir.glob("*")) if p.is_file() and p.name != "HASHES.sha256"
              and not p.name.startswith(".tmp_")]
        wr._atomic("HASHES.sha256", "".join("%s  %s\n" % h for h in hs))
        print("STATUS", status, "seconds", doc["seconds"], flush=True)
        for nm in ("X9_REPORT.md", "rescore9_out.json"):
            print("OUTPUT %s sha256 %s" % (nm, sha(wr.dir / nm)), flush=True)

    try:
        R.preflight(cfg)
        ctx = R.load_context(cfg)
        R.FORECASTERS = R.FORECASTERS + (("lmm_cov", "lc", False), ("popref", "pr", False))
        notes, folds = {}, {}
        for f in R.PRIMARY:
            tl = time.time()
            fo = R.load_fold(f, cfg, ctx, "score")
            if not fo["converged"] or fo["reg"].get("target_scores_match") is False:
                finish("STOP fold_%d not converged or per-target scores differ" % f)
                return 2
            fo = R2.extend_fold(R, f, fo, cfg, ctx, notes)
            folds[f] = fo
            print("LOAD_STATUS fold_%d done %.1f s" % (f, time.time() - tl), flush=True)
        pool = R.Pool("primary", [folds[f]["df"] for f in R.PRIMARY])
        lab, tcol = R2.exam_state_labels(R, cfg, ctx)
        vis = load_ledd(R, ctx)
        # Gate 0: Supplementary Table 37 (C8_exam_state of job 2), PD motor strata, three forecasters
        r2out = json.loads(r2out_p.read_text())
        ref = r2out["pools"]["primary_folds_1_3_4"]["C8_exam_state"]
        mine = R.to_jsonable(R2.item_exam_state(R, pool, lab))
        rows, worst, nbad = [], 0.0, 0
        for key, rv in sorted(ref["cells"].items()):
            if not key.startswith("PD|"):
                continue
            mv = mine["cells"].get(key)
            if not isinstance(rv, dict) or "twin" not in rv:
                rows.append({"stratum": key[3:], "stored": "suppressed", "reproduced": "suppressed"
                             if (isinstance(mv, dict) and "twin" not in mv) else "differs"})
                nbad += 0 if (isinstance(mv, dict) and "twin" not in mv) else 1
                continue
            if not isinstance(mv, dict) or "twin" not in mv:
                nbad += 1
                rows.append({"stratum": key[3:], "stored": "present", "reproduced": "missing"})
                continue
            row = {"stratum": key[3:], "n_targets_equal": bool(mv["n_targets"] == rv["n_targets"])}
            nbad += 0 if row["n_targets_equal"] else 1
            for name, kk in (("twin", "twin"), ("LMM", "lmm"), ("LMM with covariates", "lmm_cov")):
                dmax = max(abs(a - b) for a, b in zip(mv[kk]["c95"], rv[kk]["c95"]))
                worst = max(worst, dmax)
                row[name] = {"stored_c95": rv[kk]["c95"], "reproduced_c95": mv[kk]["c95"], "max_abs_diff": dmax}
            rows.append(row)
        g0 = {"rows": rows, "max_abs_diff": worst, "mismatches": nbad, "strata_compared": [r["stratum"] for r in rows],
              "pass": bool(len(rows) > 0 and worst <= TOL and nbad == 0)}
        cons = {}
        for f in R.PRIMARY:
            col, chk = per_target(R, R2, folds[f], lab, vis)
            set_cols(pool, f, col)
            for pre, v in chk.items():
                cons[pre] = max(cons.get(pre, 0.0), v)
        g0["interval_bounds_reproduce_stored_c95_max_abs"] = {kk: cons[kk] for kk in ("tw", "lm", "lc")}
        g0["pass"] = bool(g0["pass"] and all(v == 0.0 for v in cons.values()))
        res["G0"] = g0
        print("G0", json.dumps({"max_abs_diff": worst, "mismatches": nbad, "strata": [r["stratum"] for r in rows],
                                "bounds": g0["interval_bounds_reproduce_stored_c95_max_abs"], "pass": g0["pass"]}),
              flush=True)
        if not g0["pass"] and not mock:
            finish("FAIL: Gate 0; no X9 number computed")
            return 2
        df = pool.df
        pdm = df[(df["k"] == 1) & (df["cohort"] == R.PD)]
        on = pdm[pdm["state_target"] == "ON"]
        off = pdm[pdm["state_target"] == "OFF"]
        # Q1
        q1 = {"rated on medication": split_table(R, pool, on, "state_last", STATE_ORDER),
              "rated off medication": split_table(R, pool, off, "state_last", STATE_ORDER)}
        g_on = q1["rated on medication"]["groups"]
        a, b = g_on.get("ON"), g_on.get("OFF")
        ok = (isinstance(a, dict) and "twin" in a and isinstance(b, dict) and "twin" in b)
        q1["rule"] = {"evaluable": bool(ok),
                      "twin_on_after_on_lower_bound": a["twin"]["c95"][1] if ok else None,
                      "twin_on_after_off_upper_bound": b["twin"]["c95"][2] if ok else None,
                      "met": bool(ok and a["twin"]["c95"][1] >= 0.90 and b["twin"]["c95"][2] < 0.90)}
        res["Q1"] = q1
        print("ITEM_STATUS Q1 done", flush=True)
        # Q2
        q2 = split_table(R, pool, on, "dose_group", DOSE_ORDER)
        gq = q2["groups"]
        u = gq.get(DOSE_ORDER[0])
        chg = [gq.get(DOSE_ORDER[1]), gq.get(DOSE_ORDER[2])]
        ok2 = isinstance(u, dict) and "twin" in u
        q2["rule"] = {"evaluable": bool(ok2),
                      "twin_unchanged_lower_bound": u["twin"]["c95"][1] if ok2 else None,
                      "twin_changed_upper_bounds": [c["twin"]["c95"][2] if (isinstance(c, dict) and "twin" in c)
                                                    else None for c in chg],
                      "met": bool(ok2 and u["twin"]["c95"][1] >= 0.90 and
                                  any(isinstance(c, dict) and "twin" in c and c["twin"]["c95"][2] < 0.90 for c in chg))}
        res["Q2"] = q2
        print("ITEM_STATUS Q2 done", flush=True)
        # Q3
        edges = np.linspace(0, 1, 11)
        hist = {}
        for name, pre in (("twin", "tw"), ("LMM with covariates", "lc")):
            p = np.clip(on[pre + "_pit"].to_numpy(float), 0, 1)
            cnt_ = np.histogram(p, bins=edges)[0]
            hist[name] = [int(c) for c in cnt_]
        miss = on[(on["tw_below"] + on["tw_above"]) > 0]
        q3 = {"n_targets": len(on), "n_part": R.npart(on), "pit_bins": ["%.1f to %.1f" % (edges[j], edges[j + 1])
                                                                      for j in range(10)],
              "pit_counts": hist, "twin_misses": len(miss), "twin_misses_participants": R.npart(miss)}
        if R.npart(miss) >= R.MIN_PART:
            sb, sa = pool.boot(miss, "tw_below"), pool.boot(miss, "tw_above")
            q3["share_of_twin_misses_below"], q3["share_of_twin_misses_above"] = sb, sa
            side = "below" if sb[0] > 2 / 3 else ("above" if sa[0] > 2 / 3 else None)
            q3["rule"] = {"more_than_two_thirds_on_one_side": bool(side is not None), "side": side}
        else:
            q3["share_of_twin_misses_below"] = q3["share_of_twin_misses_above"] = R.SUPP
            q3["rule"] = {"more_than_two_thirds_on_one_side": None}
        res["Q3"] = q3
        print("ITEM_STATUS Q3 done", flush=True)
        finish("COMPLETE")
        return 0
    except (R.Stop, SystemExit, Exception) as e:
        res["error"] = "%s: %s" % (type(e).__name__, R.sanitize(e))
        finish("STOP: " + res["error"])
        return 2


# ================================================================================================ report
def F(v):
    if isinstance(v, list) and len(v) == 3 and all(isinstance(x, (int, float)) for x in v):
        return "%.4f [%.4f, %.4f]" % tuple(v)
    if isinstance(v, float):
        return "%.4f" % v
    if isinstance(v, dict) and v.get("suppressed"):
        return "suppressed (<10 participants)"
    return str(v)


def table(lines, title, block):
    lines += ["", "### " + title, ""]
    if block.get("merges"):
        lines.append("Merged: " + "; ".join(block["merges"]) + ".")
        lines.append("")
    lines.append("| group | targets | participants | forecaster | C95 | C50 | mean 95% width | mean signed error "
                 "(observed minus median) | share of targets below the 95% interval | share above |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for g, r in block["groups"].items():
        if not isinstance(r, dict) or "twin" not in r:
            lines.append("| %s | suppressed | <10 | | | | | | | |" % g)
            continue
        for name, _ in FC:
            c = r[name]
            lines.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                g, r["n_targets"], r["n_part"], name, F(c["c95"]), F(c["c50"]), F(c["w95"]), F(c["signed_error"]),
                F(c["share_below"]), F(c["share_above"])))


def report(doc, res, sha9):
    L = ["# X9: motor forecasts in Parkinson's disease rated on medication (R2 exploratory job 9)", "",
         "Label: " + doc.get("label", ""), "",
         "Job id: %s. Status: %s. Seconds: %s. Mock: %s." % (doc.get("job_id"), doc.get("status"),
                                                          doc.get("seconds"), doc.get("mock")),
         "Script rescore9.py sha256 `%s`; specification `QUESTIONS_X9_medication_2026-12-04.md` `%s`. Python %s,"
         " numpy %s, pandas %s." % (sha9, SPEC["QUESTIONS_X9_medication_2026-12-04.md"], doc.get("python"),
                                   doc.get("numpy"), doc.get("pandas")),
         "Primary pool, folds 1, 3, 4; 400 thinned draws per fold; participant-cluster bootstrap B = 1,000, seed"
         " 20261021; coverage from the continuous draws (twin) and the clipped normal bounds (mixed models), as"
         " stored. Examination state as Supplementary Table 37 (nearest visit within 0.125 y). Twin PIT = share of"
         " the 400 draws at or below the observed score; LMM with covariates PIT = normal CDF at the observed score"
         " (1 at the upper scale limit). Dose groups: LEDD at the last fitted visit against LEDD at the target visit"
         " (nearest visit within 0.125 y)."]
    if "error" in res:
        L += ["", "**Error:** " + res["error"]]
    g0 = res.get("G0")
    if g0:
        L += ["", "## Gate 0", "",
              "Largest absolute difference against Supplementary Table 37 (job 2 C8_exam_state, PD strata, 95%%"
              " coverage of the three forecasters): **%s**; strata compared: %s; mismatches %s; pass %s. Interval bounds"
              " rebuilt here reproduce the stored per-target 95%% coverage: max abs differences %s." % (
                  g0.get("max_abs_diff"), ", ".join(g0.get("strata_compared", [])), g0.get("mismatches"), g0.get("pass"),
                  json.dumps(g0.get("interval_bounds_reproduce_stored_c95_max_abs"))), "",
              "| stratum | forecaster | stored C95 | reproduced C95 | max abs diff |", "|---|---|---|---|---|"]
        for r in g0.get("rows", []):
            if "twin" not in r:
                L.append("| %s | | %s | %s | |" % (r["stratum"], r.get("stored"), r.get("reproduced")))
                continue
            for name, _ in FC:
                c = r[name]
                L.append("| %s | %s | %s | %s | %s |" % (r["stratum"], name, F(c["stored_c95"]),
                                                          F(c["reproduced_c95"]), c["max_abs_diff"]))
    if "Q1" in res:
        L += ["", "## Q1. Examination state of the last fitted motor score"]
        for nm in ("rated on medication", "rated off medication"):
            table(L, "Targets " + nm + ", by the state of the last motor score in the fit", res["Q1"][nm])
        L += ["", "Rule: %s" % json.dumps(res["Q1"]["rule"])]
    if "Q2" in res:
        L += ["", "## Q2. Dose carried forward (targets rated on medication)"]
        table(L, "By change in LEDD from the last fitted visit to the target visit", res["Q2"])
        L += ["", "Rule: %s" % json.dumps(res["Q2"]["rule"])]
    if "Q3" in res:
        q = res["Q3"]
        L += ["", "## Q3. Direction of the misses (targets rated on medication)", "",
              "Targets %s, participants %s; twin misses %s (participants %s)." % (
                  q["n_targets"], q["n_part"], q["twin_misses"], q["twin_misses_participants"]), "",
              "| PIT bin | twin count | LMM with covariates count |", "|---|---|---|"]
        for j, b in enumerate(q["pit_bins"]):
            L.append("| %s | %s | %s |" % (b, q["pit_counts"]["twin"][j], q["pit_counts"]["LMM with covariates"][j]))
        L += ["", "Share of twin misses below the 95%% interval: %s; above: %s." % (
            F(q["share_of_twin_misses_below"]), F(q["share_of_twin_misses_above"])),
              "", "Rule: %s" % json.dumps(q["rule"])]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
