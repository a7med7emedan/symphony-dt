#!/usr/bin/env python3
"""R2 exploratory job 8 (X8), SYMPHONY v2, 2026-12-04. EXPLORATORY (dagger): reliability against resolution of the
twin, the LMM with covariates and the multivariate mixed model, on the stored forecasts of record. Rules fixed before
computation in ADDENDUM_X8_2026-12-04.md. No refit of the twin, no SBC. Imports jobs 1 to 4 and job 7 (for the
multivariate model, same code and seed). Writes only to r1_rescore8/; aggregates only; never deletes."""
import argparse, hashlib, json, math, sys, time
sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
import pandas as pd

HOME = Path("/mnt/std-pool/homedirs/ahemedan")
DIRS = {"r1": HOME / "r1_rescore", "r2": HOME / "r1_rescore2", "r3": HOME / "r1_rescore3", "r4": HOME / "r1_rescore4",
        "r5": HOME / "r1_rescore5", "r7": HOME / "r1_rescore7"}
OUT_ROOT = HOME / "r1_rescore8"
REC_SHA = {"rescore.py": "978fc1a298f0445608caac1bf12077479bca4dd3319a5d55f87c87196cc2cba2",
           "rescore2.py": "750f3c2d2a184146555040604eb7848749f6216d482054620108c493074ceacf",
           "rescore3.py": "cec48fe19e3780bdf8e7e332091acc66190757559162f0167d2d60d7ce61c50b",
           "rescore4.py": "d9d00a62245a511c5f2dca98ebf647b57775f76410f03990ebf6be3f0ffa4b8c",
           "rescore5.py": "0738f8ba2dd69b70631e868f671f5ed73c8fd733d00f38224b5ecb6be6cf799f",
           "rescore7.py": "3f8030b5cd8b446ef2f9015147ea777dbb6621f426ea6636b261ee82c1129f4f",
           "rescore2_out.json": "31136e0d3cff6ab41966b3cd700b785271d2b926441f2872289f2d757dc99cc2"}
SPEC = {"ADDENDUM_X8_2026-12-04.md": "c98523c73070361880e25a2d2c314aaeee596d16d5d7f9024f23f9df5b02e575"}
LAB = ("EXPLORATORY (dagger): added after the forecasts were scored; R2 job 8 (X8); reliability against resolution;"
       " stored forecasts of record; aggregates only")
ALPHAS = np.round(np.arange(1, 20) * 0.05, 2)
B8 = 200
CLAIM_Q = (0.05 / 6 / 2, 1 - 0.05 / 6 / 2)
SNAME = {"UPDRS-III": "MDS-UPDRS-III", "MoCA": "MoCA", "SCOPA-AUT": "SCOPA-AUT"}
COMPS = (("lmm_cov", "LMM with covariates"), ("mv", "multivariate mixed model"))


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def pinball(q, y, a):
    d = y - q
    return np.where(d >= 0, a * d, (a - 1) * d)


def qtile(v, a):
    return float(np.quantile(v, a, method="inverted_cdf"))


def iso_quantile(q, y, a):
    """Isotonic (non-decreasing in q) alpha-quantile regression of y on q by pool-adjacent-violators; returns the
    recalibrated forecast for every element, in the input order."""
    order = np.lexsort((y, q))
    qs, ys = q[order], y[order]
    # initial blocks: equal forecasts
    starts = np.r_[0, np.where(np.diff(qs) != 0)[0] + 1]
    ends = np.r_[starts[1:], len(qs)]
    vals, blocks = [], []
    for s, e in zip(starts, ends):
        arr = np.sort(ys[s:e])
        v = qtile(arr, a)
        blocks.append([s, e, arr])
        vals.append(v)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            s2, e2, a2 = blocks.pop()
            vals.pop()
            s1, e1, a1 = blocks[-1]
            merged = np.sort(np.concatenate([a1, a2]), kind="mergesort")
            blocks[-1] = [s1, e2, merged]
            vals[-1] = qtile(merged, a)
    fit = np.empty(len(qs))
    for (s, e, _), v in zip(blocks, vals):
        fit[s:e] = v
    out = np.empty(len(qs))
    out[order] = fit
    return out


def corp(Q, y):
    """Q: (levels, n) quantile forecasts. Returns S, MCB, DSC, UNC, each 2 x mean over levels."""
    S = M = Dd = U = 0.0
    for j, a in enumerate(ALPHAS):
        q = Q[j]
        s = pinball(q, y, a).mean()
        r = pinball(iso_quantile(q, y, a), y, a).mean()
        c = pinball(np.full_like(y, qtile(y, a)), y, a).mean()
        S += s
        M += s - r
        Dd += c - r
        U += c
    L = len(ALPHAS)
    return {"S": 2 * S / L, "MCB": 2 * M / L, "DSC": 2 * Dd / L, "UNC": 2 * U / L}


def spearman(a, b):
    ra = pd.Series(a).rank().to_numpy()
    rb = pd.Series(b).rank().to_numpy()
    if np.std(ra) == 0 or np.std(rb) == 0:
        return np.nan
    return float(np.corrcoef(ra, rb)[0, 1])


def tert_range(cov, z):
    """Range of mean coverage across tertiles of z (ties broken by rank order)."""
    r = pd.Series(z).rank(method="first").to_numpy()
    n = len(r)
    g = np.minimum((3 * (r - 1) / n).astype(int), 2)
    m = [cov[g == t].mean() for t in range(3) if (g == t).any()]
    return (max(m) - min(m)) if len(m) == 3 else np.nan, m


def ci(est, bs):
    bs = np.asarray(bs, float)
    bs = bs[np.isfinite(bs)]
    if not bs.size:
        return {"est": round(float(est), 4)}
    lo, hi = np.quantile(bs, [0.025, 0.975])
    lo2, hi2 = np.quantile(bs, CLAIM_Q)
    return {"est": round(float(est), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)],
            "ci9917": [round(float(lo2), 4), round(float(hi2), 4)]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock-root", default=None)
    for k in DIRS:
        ap.add_argument("--%s-dir" % k, default=str(DIRS[k]))
    ap.add_argument("--boot", type=int, default=B8)
    args = ap.parse_args()
    mock = bool(args.mock_root)
    d = {k: Path(getattr(args, "%s_dir" % k)) for k in DIRS}
    m = Path(args.mock_root).resolve() if mock else None
    out_root = (m / "r1_rescore8") if mock else OUT_ROOT
    r2out_p = (m / "r1_rescore2" if mock else d["r2"]) / "out" / "rescore2_out.json"
    paths = {"rescore.py": d["r1"] / "rescore.py", "rescore2.py": d["r2"] / "rescore2.py",
             "rescore3.py": d["r3"] / "rescore3.py", "rescore4.py": d["r4"] / "rescore4.py",
             "rescore5.py": d["r5"] / "rescore5.py", "rescore7.py": d["r7"] / "rescore7.py",
             "rescore2_out.json": r2out_p}
    for nm in SPEC:
        paths[nm] = out_root / nm
    shas = {k: sha(p) if Path(p).exists() else "MISSING" for k, p in paths.items()}
    bad = [k for k, v in list(REC_SHA.items()) + list(SPEC.items()) if shas[k] != v]
    print("INPUT_SHA256", json.dumps(shas), flush=True)
    if bad and not mock:
        print("STOP sha256 differs from the record for: %s; nothing computed" % ", ".join(bad), flush=True)
        return 2
    for k in ("r4", "r5", "r7"):
        sys.path.insert(0, str(d[k]))
    import rescore4 as R4
    import rescore7 as R7
    R, R2, R3 = R4.load_modules(d["r1"], d["r2"], d["r3"])
    cfg = R.make_cfg(argparse.Namespace(mock_root=args.mock_root, gate_ref=None, fullfit_dir=None, items="core"))
    if not mock and not cfg.job:
        print("STOP run through sbatch (no SLURM_JOB_ID)", flush=True)
        return 2
    t0 = time.time()
    sha8 = sha(Path(__file__).resolve())
    wr = R.Writer(out_root)
    doc = wr.doc
    doc.update(label=LAB, status="running", job_id=cfg.job or "none", mock=mock, script_sha256=sha8,
               input_sha256=shas, python=sys.version.split()[0], numpy=np.__version__, pandas=pd.__version__,
               boot=args.boot, alphas=[float(a) for a in ALPHAS])
    res = {}

    def finish(status):
        doc["status"] = status
        doc["seconds"] = round(time.time() - t0, 1)
        wr.write_item("X8_results", res)
        mg = wr.merged()
        wr._atomic("rescore8_out.json", json.dumps(mg, sort_keys=True, separators=(",", ":")) + "\n")
        wr._atomic("X8_REPORT.md", report(doc, res, sha8))
        hs = [(sha(p), p.name) for p in sorted(wr.dir.glob("*")) if p.is_file() and p.name != "HASHES.sha256"
              and not p.name.startswith(".tmp_")]
        wr._atomic("HASHES.sha256", "".join("%s  %s\n" % h for h in hs))
        print("STATUS", status, "seconds", doc["seconds"], flush=True)
        for nm in ("X8_REPORT.md", "rescore8_out.json"):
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
        r2out = json.loads(r2out_p.read_text())
        mine = R.to_jsonable(R.item_release(pool)["pooled"])
        ref = r2out["pools"]["primary_folds_1_3_4"]["C4_release"]["pooled"]
        worst, n, nbad = R3.num_diff(mine, ref)
        g0 = {"C4_release_pooled": {"numbers_compared": n, "max_abs_diff": worst, "mismatches": nbad,
                                    "pass": bool(n > 0 and worst == 0.0 and nbad == 0)}}
        # per-target quantiles of the three forecasters, from their draws
        MV = {}
        twc = []
        for f in R.PRIMARY:
            fo = folds[f]
            cols, Dm, info, chk = R7.mv_fold(R, R2, ctx, fo, f, cfg)
            ok = all(v < 1e-6 for v in chk.values())
            MV[f] = Dm
            g0.setdefault("mv_start_checks", {})["fold_%d" % f] = {"pass": bool(ok), **{k: float("%.3g" % v) for k, v
                                                                                        in chk.items()}}
            print("MV fold_%d fitted, checks %s" % (f, json.dumps(chk)), flush=True)
        levels = np.r_[ALPHAS, 0.025, 0.5, 0.975]
        Q = {"twin": [], "lmm_cov": [], "mv": []}
        frames = []
        for f in R.PRIMARY:
            fo = folds[f]
            dfo = fo["df"]
            n_t = len(dfo)
            lcd = np.column_stack([fo["lcd"][q] for q in range(n_t)])
            for nm, Dr in (("twin", fo["draws"]), ("lmm_cov", lcd), ("mv", MV[f])):
                Q[nm].append(np.quantile(Dr, levels, axis=0))
            frames.append(dfo[["fold", "q", "i", "k", "cohort", "y", "lv", "tw_c95"]].copy())
            del lcd
        df = pd.concat(frames, ignore_index=True)
        df["pp"] = df["i"].map({p: n for n, p in enumerate(pool.parts)})
        for nm in Q:
            Q[nm] = np.concatenate(Q[nm], axis=1)
        nl = len(ALPHAS)
        y = df["y"].to_numpy(float)
        cov = {nm: ((Q[nm][nl] <= y) & (y <= Q[nm][nl + 2])).astype(float) for nm in Q}
        g0["twin_c95_from_quantiles_equals_stored"] = {"max_abs_diff": float(np.max(np.abs(cov["twin"] -
                                                                                             df["tw_c95"].to_numpy()))),
                                                        "pass": bool(np.array_equal(cov["twin"], df["tw_c95"].to_numpy()))}
        g0["pass"] = bool(g0["C4_release_pooled"]["pass"] and g0["twin_c95_from_quantiles_equals_stored"]["pass"]
                          and all(v["pass"] for v in g0["mv_start_checks"].values()))
        res["G0"] = g0
        print("G0", json.dumps(g0), flush=True)
        if not g0["pass"] and not mock:
            finish("FAIL: Gate 0; no X8 number computed")
            return 2
        W = pool.W[:args.boot]
        cells = {}
        for k, name in R.ENDPOINTS.items():
            for cname in ("PD", "Prodromal"):
                idx = np.where((df["k"] == k).to_numpy() & (df["cohort"] == R.COHORTS[cname]).to_numpy())[0]
                key = "%s|%s|all" % (name, cname)
                pp = df["pp"].to_numpy()[idx]
                if len(np.unique(pp)) < R.MIN_PART:
                    cells[key] = R.SUPP
                    continue
                yy = y[idx]
                lv = df["lv"].to_numpy(float)[idx]
                tc = time.time()
                # point estimates
                est = {}
                for nm in Q:
                    Qc = Q[nm][:nl, idx]
                    w95 = Q[nm][nl + 2, idx] - Q[nm][nl, idx]
                    err = np.abs(Q[nm][nl + 1, idx] - yy)
                    c = cov[nm][idx]
                    rw, mw = tert_range(c, w95)
                    has = np.isfinite(lv)
                    rl, ml = tert_range(c[has], lv[has]) if has.sum() >= 30 else (np.nan, None)
                    est[nm] = dict(corp(Qc, yy), rho=spearman(w95, err), range_w=rw, tert_w=mw, range_lv=rl, tert_lv=ml)
                # bootstrap: replicate targets by their participant's multiplicity
                bs = {nm: {s: [] for s in ("S", "MCB", "DSC", "rho", "range_w", "range_lv")} for nm in Q}
                for b in range(W.shape[0]):
                    rep = W[b, pp].astype(int)
                    sel = np.repeat(np.arange(len(idx)), rep)
                    if sel.size < 30:
                        continue
                    ys = yy[sel]
                    for nm in Q:
                        Qc = Q[nm][:nl, idx][:, sel]
                        cp = corp(Qc, ys)
                        w95 = (Q[nm][nl + 2, idx] - Q[nm][nl, idx])[sel]
                        err = np.abs(Q[nm][nl + 1, idx][sel] - ys)
                        c = cov[nm][idx][sel]
                        lvs = lv[sel]
                        has = np.isfinite(lvs)
                        for s in ("S", "MCB", "DSC"):
                            bs[nm][s].append(cp[s])
                        bs[nm]["rho"].append(spearman(w95, err))
                        bs[nm]["range_w"].append(tert_range(c, w95)[0])
                        bs[nm]["range_lv"].append(tert_range(c[has], lvs[has])[0] if has.sum() >= 30 else np.nan)
                row = {"n_targets": int(len(idx)), "n_part": int(len(np.unique(pp))), "forecasters": {}, "diffs": {},
                       "rules": {}}
                for nm in Q:
                    e = est[nm]
                    row["forecasters"][nm] = {
                        "S": ci(e["S"], bs[nm]["S"]), "MCB": ci(e["MCB"], bs[nm]["MCB"]), "DSC": ci(e["DSC"], bs[nm]["DSC"]),
                        "UNC": round(float(e["UNC"]), 4), "spearman_width_abs_error": ci(e["rho"], bs[nm]["rho"]),
                        "coverage_by_width_tertile": [round(float(v), 4) for v in e["tert_w"]],
                        "coverage_range_width_tertiles": ci(e["range_w"], bs[nm]["range_w"]),
                        "coverage_by_last_value_tertile": [round(float(v), 4) for v in e["tert_lv"]] if e["tert_lv"] else None,
                        "coverage_range_last_value_tertiles": ci(e["range_lv"], bs[nm]["range_lv"])}
                for cn, clab in COMPS:
                    dd = {}
                    for s, sk in (("MCB", "MCB"), ("DSC", "DSC"), ("S", "S"), ("rho", "rho"), ("range_w", "range_w"),
                                  ("range_lv", "range_lv")):
                        a, bb = np.array(bs["twin"][sk], float), np.array(bs[cn][sk], float)
                        dd[s] = ci(est["twin"][s] - est[cn][s], a - bb)
                    row["diffs"]["twin_minus_" + cn] = dd
                    hi = lambda s: dd[s].get("ci9917", [np.nan, np.nan])[1]
                    lo = lambda s: dd[s].get("ci9917", [np.nan, np.nan])[0]
                    row["rules"]["vs_" + cn] = {"R1_twin_better_calibrated": bool(hi("MCB") < 0),
                                                "R2_comparator_better_resolution": bool(hi("DSC") < 0),
                                                "R3_twin_uncertainty_more_informative": bool(lo("rho") > 0),
                                                "R4_twin_coverage_more_uniform_by_width": bool(hi("range_w") < 0),
                                                "R4_twin_coverage_more_uniform_by_last_value": bool(hi("range_lv") < 0)}
                cells[key] = row
                print("CELL %s done %.1f s" % (key, time.time() - tc), flush=True)
        res["cells"] = cells
        finish("COMPLETE")
        return 0
    except R.Stop as e:
        finish("STOP " + R.sanitize(e))
        return 2
    except Exception as e:
        finish("ERROR %s: %s" % (type(e).__name__, R.sanitize(e)))
        raise


def report(doc, res, sha8):
    L = ["# X8: reliability against resolution (R2 exploratory job 8)", "", "Label: %s." % LAB, "",
         "Job id: %s. Status: %s. Seconds: %s. Mock: %s. Bootstrap resamples: %s." % (
             doc.get("job_id"), doc.get("status"), doc.get("seconds"), doc.get("mock"), doc.get("boot")),
         "Script rescore8.py sha256 `%s`; rules `ADDENDUM_X8_2026-12-04.md` `%s`. Python %s, numpy %s, pandas %s." % (
             sha8, SPEC["ADDENDUM_X8_2026-12-04.md"][:12], doc.get("python"), doc.get("numpy"), doc.get("pandas")), "",
         "## Gate 0", "", "```", json.dumps(res.get("G0"), indent=1), "```", ""]
    cells = res.get("cells") or {}
    if not cells:
        return "\n".join(L) + "\n"
    F = lambda c: ("%s [%s, %s]" % (c["est"], c["ci95"][0], c["ci95"][1]) if isinstance(c, dict) and "ci95" in c
                   else (str(c.get("est")) if isinstance(c, dict) else "-"))
    G = lambda c: ("[%s, %s]" % tuple(c["ci9917"]) if isinstance(c, dict) and "ci9917" in c else "-")
    nm = {"twin": "twin", "lmm_cov": "LMM with covariates", "mv": "multivariate"}
    E = lambda c: str(c.get("est")) if isinstance(c, dict) else "-"
    L += ["## T1. CORP decomposition (score = MCB − DSC + UNC; lower MCB = better calibrated; higher DSC = more"
          " resolution). Estimates; the recalibration is fitted in sample, so intervals are given only for the paired"
          " differences below, where that fitting affects both forecasters alike.", "",
          "| cell | forecaster | score S | MCB | DSC | UNC |", "|---|---|---|---|---|---|"]
    for key, r in cells.items():
        if not isinstance(r, dict):
            L.append("| %s | suppressed | | | | |" % key)
            continue
        for f, v in r["forecasters"].items():
            L.append("| %s | %s | %s | %s | %s | %s |" % (key, nm[f], E(v["S"]), E(v["MCB"]), E(v["DSC"]), v["UNC"]))
    L += ["", "## T2 and T3. Spread and skill; coverage by tertile", "",
          "| cell | forecaster | Spearman(width, abs error) | coverage by width tertile (narrow, mid, wide) | range |"
          " coverage by last-value tertile (low, mid, high) | range |", "|---|---|---|---|---|---|---|"]
    for key, r in cells.items():
        if not isinstance(r, dict):
            continue
        for f, v in r["forecasters"].items():
            L.append("| %s | %s | %s | %s | %s | %s | %s |" % (key, nm[f], F(v["spearman_width_abs_error"]),
                                                               v["coverage_by_width_tertile"],
                                                               F(v["coverage_range_width_tertiles"]),
                                                               v["coverage_by_last_value_tertile"],
                                                               F(v["coverage_range_last_value_tertiles"])))
    L += ["", "## Differences twin minus comparator: estimate [95%] and the 99.17% interval used by the rules", "",
          "| cell | comparator | MCB | DSC | score S | Spearman | range by width | range by last value |",
          "|---|---|---|---|---|---|---|---|"]
    for key, r in cells.items():
        if not isinstance(r, dict):
            continue
        for cn, d in r["diffs"].items():
            L.append("| %s | %s | %s %s | %s %s | %s %s | %s %s | %s %s | %s %s |" % (
                key, nm[cn.replace("twin_minus_", "")], F(d["MCB"]), G(d["MCB"]), F(d["DSC"]), G(d["DSC"]), F(d["S"]),
                G(d["S"]), F(d["rho"]), G(d["rho"]), F(d["range_w"]), G(d["range_w"]), F(d["range_lv"]),
                G(d["range_lv"])))
    L += ["", "## Rules (fixed before computation)", "", "| cell | comparator | R1 twin better calibrated |"
          " R2 comparator better resolution | R3 twin uncertainty more informative | R4 more uniform by width |"
          " R4 more uniform by last value |", "|---|---|---|---|---|---|---|"]
    for key, r in cells.items():
        if not isinstance(r, dict):
            continue
        for cn, rr in r["rules"].items():
            L.append("| %s | %s | %s |" % (key, nm[cn.replace("vs_", "")], " | ".join(
                "yes" if v else "no" for v in rr.values())))
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
