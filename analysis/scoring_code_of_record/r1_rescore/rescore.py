#!/usr/bin/env python3
"""R1 rescoring package, SYMPHONY v2 revision, 2026-11-27. POST HOC, outside the pre-registration (labelled).
No model fit and no SBC run. Re-reads the stored twin forecast draws (score*/gq_ho.csv), the fold data files, the
stored chains and records on the LIH cluster, and writes aggregate summaries only.
Primary pool: folds 1, 3, 4 (converged, score/). Five-fold pool: folds 1 to 5, folds 2 and 5 from score_sens/ where it
exists (D-bf rule of fold_events.py), labelled EXPLORATORY (folds 2 and 5 did not meet C2).
  GATE      pooled twin cov95, cov50, CRPS of folds 1, 3, 4 must equal pooled_scores.json to 1e-9 (after the 4-decimal
            rounding the stored file carries) or the job writes STOP and exits non-zero
  M-42      interval widths and interval scores (alpha 0.05, 0.5), twin, LOCF, LMM, score x cohort, all and 2y
  M-31 M-35 discrete readings: rounded, clipped draws; inverse-ECDF interval; randomised PIT (seed 20261131)
  M-36 M-06 ten-bin randomised-PIT histograms, twin and LMM
  M-21      release rule (lower 95% bootstrap bound of cov95 >= 0.90 release, estimate only caution, else withhold)
            for twin, LMM, LOCF; leave-one-fold-out cross-fitting over folds 1, 3, 4
  M-49      participant-weighted coverage, weights 1 / (targets of the participant and score)
  M-26 M-53 M-13 strata: sex within cohort, prodromal subgroup, SAA, converters, LEDD change in PD
  M-66 M-17 prodromal confirmed events (bridge_gate.py block B definitions): AUC, Brier skill, smoothed calibration
  M-48      within-PD: coverage of the narrowest 10% of twin UPDRS-III 95% intervals vs 1,000 random selections
  M-09      2,000 draws per fold through the GQ executable into /scratch/<jobid>/; ESS of forecast quantiles
  M-46      posterior correlations of the whole-cohort fit (four chain CSVs streamed by header index)
  M-07 M-37 SBC truths (KS, inadmissible vs admissible) and contraction, only if records with those fields exist
Scoring code (targets, draws, LOCF bins, LMM) is copied verbatim from score_fold.py (946eb88b...) and checked at run
time against the cluster copy. Order: M-42 to M-48 (both pools), then M-07, then M-09, then M-46; each item is written
to out/item__<name>.json the moment it is done, and rescore_out.json is rebuilt from those files (--summarise-only
rebuilds it after a TIMEOUT without reading any data). Read only on HOLD and REPO. Writes only to r1_rescore/ and /scratch/<jobid>/; never
deletes; an earlier out/ is moved to stale/ with a STALE_ prefix. Aggregates only: a privacy check refuses any output
with a key named patno, patient_id, i or participant, an integer count from 1 to 9, or a list longer than 200."""
import argparse, ast, hashlib, inspect, json, math, os, re, shutil, subprocess, sys, time
sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
import pandas as pd

HOME = Path("/mnt/std-pool/homedirs/ahemedan")
HOLD = HOME / "symphony_holdout"
REPO = HOME / "symphony_v2"
GQ = HOME / "o16_ppc" / "symphony_ppc_gq"
OUT = HOME / "r1_rescore"
SCRATCH = Path("/scratch")
FULLFIT_REL = Path("results") / "03_inference" / "_real_fits" / "fold_01" / "chains"   # project record (VERIFIED there)
FULLFIT_EXPECT_DRAWS = 15033                                                          # per chain, warm-up not saved
SBC_REL = {"prior_regime": ("repo", Path("results") / "03_inference" / "_model_validation"),
           "posterior_regime": ("home", Path("b_sbc"))}
SCORE_FOLD_SHA = "946eb88b04728d76571a8050e8b22b2f6f6a40b16ac8e94b8f330760365c9f85"
FOLD1_FIT_SHA = "c28c4beeee838bdbafc37a682ca5a1d4714a2a552ef75560bd23159496db0bd5"
FOLD1_TGT_SHA_HEAD, FOLD1_TGT_SHA_TAIL = "6a80bdc6", "57a2"
ANCHOR = 2.0
EVENT = {1: ("up", 5.0), 2: ("down", 2.0)}   # addendum s. 3: UPDRS-III +5 or more; MoCA -2 or more; SCOPA none
BINS = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, np.inf]
MIN_BIN = 30
ENDPOINTS = {1: "UPDRS-III", 2: "MoCA", 3: "SCOPA-AUT"}
B_BOOT, SEED_BOOT, SEED_LMM, M_LMM = 1000, 20261021, 20261022, 2000
SEED_PIT, SEED_SEL, SEED_ESS, SEED_GQ = 20261131, 20261132, 20261133, 20261021
EV_WINDOWS = {"2y": 2.25, "1y": 1.25}          # bridge_gate.py
CLIP = (1.0 / 801.0, 800.0 / 801.0)            # bridge_gate.py
WIN = {"all": (-np.inf, np.inf), "2y": (1.75, 2.25)}
PD, PRO = "Parkinson's Disease", "Prodromal"
COHORTS = {"all": None, "PD": PD, "Prodromal": PRO}
SEX = {0: "Female", 1: "Male"}
PRIMARY, EXPLORATORY = (1, 3, 4), (2, 5)
MIN_PART = 10
RELEASE_LB = 0.90
CAL_POINTS = np.array([0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70])
FULL_COLS = ["a.1", "b.1", "sigma_xi.1", "sigma_obs.1", "mu_r.1", "c_MM", "c_CM", "c_CC", "c_CN", "c_NM", "c_NN"]
LABEL = "POST HOC; outside the pre-registration; R1 rescoring (no fit, no SBC run); aggregates only"
# pooled_scores.json (cv_pooled, folds 1, 3, 4; evidence copy, 28,051 bytes): cells <score>|all
REF = {"UPDRS-III": {"n_all": 6505, "n_common": 6496, "twin": {"c95": 0.8427, "c50": 0.4255, "crps": 5.4261},
                     "twin_all": {"c95": 0.8421, "c50": 0.4251, "crps": 5.4289}},
       "MoCA": {"n_all": 5321, "n_common": 5321, "twin": {"c95": 0.9677, "c50": 0.5392, "crps": 1.2878},
                "twin_all": {"c95": 0.9677, "c50": 0.5392, "crps": 1.2878}},
       "SCOPA-AUT": {"n_all": 5624, "n_common": 5624, "twin": {"c95": 0.9308, "c50": 0.5453, "crps": 2.8276},
                     "twin_all": {"c95": 0.9308, "c50": 0.5453, "crps": 2.8276}}}
VERBATIM = {"score_fold.py": ["node_times", "obs_table", "crps_samples", "lmm_em", "lmm_condition", "read_gq",
                              "event_p"],
            "combine_fold.py": ["chain_id", "chain_files"],
            "bridge_gate.py": ["ev_cond", "auc_w", "recal"]}


class Stop(Exception):
    pass


class Unavail(Stop):
    """An optional input is not where the code of record says; the message names paths and is kept as is."""


# ---- copied verbatim from score_fold.py (946eb88b...) ----
def node_times(d, i):
    s, k = d["step_start"][i], d["K"][i]
    return np.concatenate([[0.0], np.cumsum(np.asarray(d["h"][s:s + k], float))])


def obs_table(d):
    rows = []
    for i in range(d["N"]):
        tt = node_times(d, i)
        a, c = d["obs_start"][i], d["obs_count"][i]
        for j in range(a, a + c):
            rows.append((i, d["obs_k"][j], float(tt[d["obs_node"][j] - 1]), float(d["y"][j])))
    return pd.DataFrame(rows, columns=["i", "k", "t", "y"])


def crps_samples(x, y):
    """Empirical-distribution CRPS: mean|X-y| - 0.5 mean|X-X'| (pairs incl. i = j)."""
    x = np.sort(np.asarray(x, float))
    m = x.size
    term1 = np.mean(np.abs(x - y))
    w = 2 * np.arange(1, m + 1) - m - 1
    term2 = 2.0 * np.sum(w * x) / (m * m)
    return term1 - 0.5 * term2


def lmm_em(groups, max_iter=20000, tol=1e-12):
    """ML for y = (b0 + u0) + (b1 + u1) t + e, u ~ N(0, G), e ~ N(0, s2). groups: list of (t, y)."""
    XtX = np.array([[[len(t), t.sum()], [t.sum(), (t * t).sum()]] for t, y in groups])
    Xty = np.array([[y.sum(), (t * y).sum()] for t, y in groups])
    yty = np.array([(y * y).sum() for t, y in groups])
    n = np.array([len(t) for t, y in groups], float)
    beta = np.linalg.solve(XtX.sum(0), Xty.sum(0))
    r2 = yty - 2 * Xty @ beta + np.einsum("i,nij,j->n", beta, XtX, beta)
    s2 = max(r2.sum() / n.sum() / 2, 1e-6)
    G = np.diag([max(r2.sum() / n.sum() / 2, 1e-6), 0.1])
    ll_old = -np.inf
    for it in range(max_iter):
        Gi = np.linalg.inv(G)
        Vb = np.linalg.inv(XtX / s2 + Gi)
        Xr = Xty - XtX @ beta
        bh = np.einsum("nij,nj->ni", Vb, Xr) / s2
        # log-likelihood at current theta (Woodbury)
        M = np.linalg.inv(s2 * Gi + XtX)
        rr = yty - 2 * Xty @ beta + np.einsum("i,nij,j->n", beta, XtX, beta)
        quad = (rr - np.einsum("ni,nij,nj->n", Xr, M, Xr)) / s2
        ld = n * np.log(s2) + np.log(np.linalg.det(np.eye(2) + G @ XtX / s2))
        ll = -0.5 * np.sum(ld + quad + n * np.log(2 * np.pi))
        if abs(ll - ll_old) < tol * (1 + abs(ll)):
            break
        ll_old = ll
        beta = np.linalg.solve(XtX.sum(0), (Xty - np.einsum("nij,nj->ni", XtX, bh)).sum(0))
        G = (np.einsum("ni,nj->nij", bh, bh) + Vb).mean(0)
        c = beta[None, :] + bh
        rss = yty - 2 * np.einsum("ni,ni->n", c, Xty) + np.einsum("ni,nij,nj->n", c, XtX, c)
        s2 = (rss + np.einsum("nij,nji->n", XtX, Vb)).sum() / n.sum()
    return {"beta": beta, "G": G, "s2": s2, "iters": it + 1, "loglik": ll}


def lmm_condition(th, t, y):
    Gi = np.linalg.inv(th["G"])
    if len(t) == 0:
        return np.zeros(2), th["G"]
    X = np.column_stack([np.ones_like(t), t])
    Vb = np.linalg.inv(X.T @ X / th["s2"] + Gi)
    bh = Vb @ X.T @ (y - X @ th["beta"]) / th["s2"]
    return bh, Vb


def read_gq(path, n_tgt):
    with open(path) as f:
        rows = (line for line in f if not line.startswith("#") and line.strip())
        header = next(rows).rstrip("\n").split(",")
        idx = [j for j, h in enumerate(header) if h.startswith("y_rep_c.")]
        names = [header[j] for j in idx]
        if names != ["y_rep_c.%d" % (q + 1) for q in range(n_tgt)]:
            raise SystemExit("STOP y_rep_c columns do not match the target count or order")
        draws = []
        lo, hi = idx[0], idx[-1] + 1
        if idx != list(range(lo, hi)):
            raise SystemExit("STOP y_rep_c columns are not contiguous")
        for line in rows:
            parts = line.rstrip("\n").split(",")
            draws.append(np.asarray(parts[lo:hi], float))
    return np.vstack(draws)


def event_p(samples, lv, k):
    """Share of samples, rounded to the integer score scale, meeting the addendum's event for endpoint k."""
    direction, thr = EVENT[k]
    d = np.round(np.asarray(samples, float)) - lv
    return float(np.mean(d >= thr)) if direction == "up" else float(np.mean(-d >= thr))
# ---- end of verbatim copy ----

# ---- copied verbatim from combine_fold.py (fccd8244...) ----
CHAIN_DIRS = ("chains", "chains_ext", "chains_a", "chains_b", "chains_c")


def chain_id(path):
    m = re.search(r"_(\d+)\.csv\Z", path.name)
    return int(m.group(1)) if m else -1


def chain_files(root):
    files = []
    for d in CHAIN_DIRS:
        files += list((root / d).glob("*.csv")) if (root / d).exists() else []
    files = sorted(files, key=chain_id)
    ids = [chain_id(p) for p in files]
    if ids not in (list(range(1, 9)), list(range(1, 13))):
        raise SystemExit("STOP expected chain ids 1-8 or 1-12, found %s" % ids)
    return files
# ---- end of verbatim copy ----

# ---- copied verbatim from bridge_gate.py (94e10984...); auc_w and recal are nested in its main() there ----
def ev_cond(vals, lv, k):
    direction, thr = EVENT[k]
    d = vals - lv
    return d >= thr if direction == "up" else -d >= thr


def auc_w(p, e, Wm):
    uniq, inv = np.unique(p, return_inverse=True)
    ind = np.zeros((p.size, uniq.size))
    ind[np.arange(p.size), inv] = 1.0
    wp = (Wm * (e == 1)) @ ind
    wn = (Wm * (e == 0)) @ ind
    below = np.cumsum(wn, axis=1) - wn
    num = np.sum(wp * (below + 0.5 * wn), axis=1)
    den = wp.sum(1) * wn.sum(1)
    return np.where(den > 0, num / np.maximum(den, 1e-300), np.nan)


def recal(p, e, w):
    x = np.log(np.clip(p, *CLIP) / (1 - np.clip(p, *CLIP)))
    X = np.column_stack([np.ones_like(x), x])
    b = np.zeros(2)
    for _ in range(100):
        mu = 1 / (1 + np.exp(-(X @ b)))
        H = X.T @ (X * (w * mu * (1 - mu))[:, None]) + 1e-10 * np.eye(2)
        step = np.linalg.solve(H, X.T @ (w * (e - mu)))
        b += step
        if np.max(np.abs(step)) < 1e-10:
            break
    return b
# ---- end of verbatim copy ----


# ======================================================================================================== helpers
def r4(x):
    x = float(x)
    return round(x, 4) if np.isfinite(x) else None


def cnt(n):
    """A count for the output: 0 or >= 10 as an integer, otherwise the string '<10'."""
    n = int(n)
    return n if (n == 0 or n >= MIN_PART) else "<10"


def sha_file(p, limit=None):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def sanitize(msg):
    """Exception text for the output and the log: digits removed so no identifier or value can pass."""
    return re.sub(r"\d+", "#", str(msg))[:300]


def interval_score(lo, hi, y, alpha):
    lo, hi, y = np.asarray(lo, float), np.asarray(hi, float), np.asarray(y, float)
    return (hi - lo) + (2.0 / alpha) * (lo - y) * (y < lo) + (2.0 / alpha) * (y - hi) * (y > hi)


def j_of(m, p):
    """Index of the inverse-ECDF quantile p in m sorted values: smallest v with ECDF(v) >= p."""
    return max(int(math.ceil(m * p - 1e-9)) - 1, 0)


def discrete_1d(x, y, lo_b, hi_b):
    """Rounded, clipped sample x for one target: inverse-ECDF central intervals (inclusive) and F(y), F(y-1)."""
    xr = np.sort(np.clip(np.round(np.asarray(x, float)), lo_b, hi_b))
    m = xr.size
    l95, u95 = xr[j_of(m, 0.025)], xr[j_of(m, 0.975)]
    l50, u50 = xr[j_of(m, 0.25)], xr[j_of(m, 0.75)]
    F = np.searchsorted(xr, y, side="right") / m
    Fm = np.searchsorted(xr, y - 1.0, side="right") / m
    return float(l95 <= y <= u95), float(l50 <= y <= u50), float(F), float(Fm)


def crps_vec(draws, y, fair):
    """Column-wise CRPS of a (m, n) sample matrix. fair=False equals crps_samples (pairs incl. i = j);
    fair=True uses pairs i != j."""
    x = np.sort(draws, axis=0)
    m = x.shape[0]
    term1 = np.mean(np.abs(x - y[None, :]), axis=0)
    w = (2 * np.arange(1, m + 1) - m - 1)[:, None]
    s = np.sum(w * x, axis=0)
    return term1 - (s / (m * (m - 1)) if fair else s / (m * m))


def to_jsonable(o):
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return [to_jsonable(v) for v in o.tolist()]
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if o is None or isinstance(o, str):
        return o
    return str(o)


BANNED_KEYS = {"patno", "patient_id", "i", "participant"}


def privacy_check(o, path="root"):
    if isinstance(o, dict):
        for k, v in o.items():
            kl = str(k).strip().lower()
            if kl in BANNED_KEYS or "patno" in kl or "patient_id" in kl:
                raise Stop("privacy check: banned key at %s" % path)
            privacy_check(v, path + "/" + str(k))
    elif isinstance(o, list):
        if len(o) > 200:
            raise Stop("privacy check: list longer than 200 at %s" % path)
        for j, v in enumerate(o):
            privacy_check(v, "%s[%d]" % (path, j))
    elif isinstance(o, bool):
        return
    elif isinstance(o, int):
        if 1 <= o <= 9:
            raise Stop("privacy check: a count between 1 and 9 at %s" % path)
    elif isinstance(o, str):
        if "patno" in o.lower() or "patient_id" in o.lower():
            raise Stop("privacy check: identifier word in a string at %s" % path)


def privacy_scan(o, path=()):
    """All offending nodes as (path, kind); kinds: key, count, list, string."""
    hits = []
    if isinstance(o, dict):
        for k, v in o.items():
            kl = str(k).strip().lower()
            if kl in BANNED_KEYS or "patno" in kl or "patient_id" in kl:
                hits.append((path + (k,), "key"))
            else:
                hits += privacy_scan(v, path + (k,))
    elif isinstance(o, list):
        if len(o) > 200:
            hits.append((path, "list"))
        else:
            for j, v in enumerate(o):
                hits += privacy_scan(v, path + (j,))
    elif isinstance(o, bool):
        pass
    elif isinstance(o, int) and 1 <= o <= 9:
        hits.append((path, "count"))
    elif isinstance(o, str) and ("patno" in o.lower() or "patient_id" in o.lower()):
        hits.append((path, "string"))
    return hits


def privacy_withhold(clean):
    """Replace every offending node (banned key dropped; count -> '<10'; long list or string -> 'WITHHELD')."""
    hits = privacy_scan(clean)
    for path, kind in hits:
        parent = clean
        for p in path[:-1]:
            parent = parent[p]
        last = path[-1] if path else None
        if kind == "key":
            parent.pop(last, None)
        elif last is not None:
            parent[last] = "<10" if kind == "count" else "WITHHELD (privacy check)"
    if hits:
        clean["privacy_withheld"] = {"nodes": cnt(len(hits)), "kinds": sorted(set(k for _, k in hits)),
                                     "where": ["/".join("#" if (isinstance(x, str) and (x.strip().lower() in BANNED_KEYS
                                               or "patno" in x.lower() or "patient_id" in x.lower())) else str(x)
                                               for x in pth[:-1]) for pth, _ in hits][:50]}
    return hits


def privacy_check_text(text):
    low = text.lower()
    if "patno" in low or "patient_id" in low:
        raise Stop("privacy check: identifier word in the summary")
    if re.search(r"(?<![\w.\-\[])[1-9](?![\w.%\]])", text):
        raise Stop("privacy check: a bare integer between 1 and 9 in the summary")


class Writer:
    """Owns out/. An earlier out/ is moved (never deleted) to stale/ with a STALE_<utc>_ prefix. Each item is written to
    its own file out/item__<name>.json the moment it is done (privacy check, then atomic replace). rescore_out.json and
    rescore_summary.txt are rebuilt from the run metadata plus whatever item files exist, so a TIMEOUT loses only the
    item that was running."""

    def __init__(self, root, move_old=True):
        self.root = Path(root)
        self.dir = self.root / "out"
        old = sorted(self.dir.iterdir()) if (move_old and self.dir.exists()) else []
        if old:
            st = self.root / "stale"
            st.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
            for p in old:
                os.rename(p, st / ("STALE_%s_%s" % (stamp, p.name)))
            print("MOVED_EARLIER_OUTPUT_TO_STALE", str(st), flush=True)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.doc = {}

    def _atomic(self, name, body):
        tmp = self.dir / (".tmp_" + name)
        tmp.write_text(body)
        os.replace(tmp, self.dir / name)

    def _clean(self, obj):
        clean = to_jsonable(obj)
        if privacy_withhold(clean):
            print("PRIVACY_CHECK withheld some nodes; see privacy_withheld", flush=True)
        privacy_check(clean)                        # must now pass, or nothing is written
        return clean

    def write_item(self, name, obj):
        clean = self._clean({"item": name, "result": obj})
        raw = json.dumps(clean, sort_keys=True, separators=(",", ":")) + "\n"
        self._atomic("item__%s.json" % name, raw)
        return clean

    def merged(self):
        doc = to_jsonable(self.doc)
        doc.pop("pools", None)
        pools, unread = {}, []
        for fp in sorted(self.dir.glob("item__*.json")):
            name = fp.name[len("item__"):-len(".json")]
            try:
                res = json.loads(fp.read_text())["result"]
            except Exception:
                unread.append(name)
                continue
            parts = name.split("__")
            if parts[0] == "pool" and len(parts) == 3:
                pools.setdefault(parts[1], {})
                if parts[2] == "meta":
                    pools[parts[1]].update(res if isinstance(res, dict) else {"unavailable": res})
                else:
                    pools[parts[1]][parts[2]] = res
            else:
                doc[name] = res
        doc["pools"] = pools
        doc["item_files"] = sorted(fp.name for fp in self.dir.glob("item__*.json"))
        if unread:
            doc["item_files_unreadable"] = unread
        return doc

    def write(self):
        clean = self._clean(self.merged())
        raw = json.dumps(clean, sort_keys=True, separators=(",", ":")) + "\n"
        text = summary_text(clean)
        try:
            privacy_check_text(text)
        except Stop:
            text = re.sub(r"(?<![\w.\-\[])[1-9](?![\w.%\]])", "#", text)
            privacy_check_text(text)
        self._atomic("rescore_out.json", raw)
        self._atomic("rescore_summary.txt", text)
        print("WROTE rescore_out.json", len(raw), "bytes, sha256", hashlib.sha256(raw.encode()).hexdigest(),
              "| status", clean.get("status"), flush=True)


# ======================================================================================================== ESS
def _ndtri(p):
    try:
        from scipy.special import ndtri
        return ndtri(p)
    except Exception:
        from statistics import NormalDist
        nd = NormalDist()
        return np.vectorize(nd.inv_cdf)(p)


def _rank_avg(a):
    a = np.ravel(a)
    sorter = np.argsort(a, kind="mergesort")
    inv = np.empty(sorter.size, dtype=np.intp)
    inv[sorter] = np.arange(sorter.size, dtype=np.intp)
    s = a[sorter]
    obs = np.r_[True, s[1:] != s[:-1]]
    dense = obs.cumsum()[inv]
    count = np.r_[np.nonzero(obs)[0], len(obs)]
    return 0.5 * (count[dense] + count[dense - 1] + 1)


def _split(x):
    half = x.shape[1] // 2
    return np.vstack([x[:, :half], x[:, -half:]])


def _autocov(x):
    n = x.shape[1]
    xc = x - x.mean(axis=1, keepdims=True)
    m = 1
    while m < 2 * n:
        m *= 2
    f = np.fft.rfft(xc, n=m, axis=1)
    return np.fft.irfft(f * np.conjugate(f), n=m, axis=1)[:, :n] / n


def _ess(x):
    """ESS of a (chains, draws) array: Geyer initial monotone sequence, as arviz / posterior (Vehtari et al. 2021)."""
    x = np.asarray(x, float)
    n_chain, n_draw = x.shape
    if n_draw < 4 or not np.all(np.isfinite(x)) or np.ptp(x) == 0:
        return float("nan")
    acov = _autocov(x)
    chain_mean = x.mean(axis=1)
    mean_var = np.mean(acov[:, 0]) * n_draw / (n_draw - 1.0)
    var_plus = mean_var * (n_draw - 1.0) / n_draw
    if n_chain > 1:
        var_plus += np.var(chain_mean, ddof=1)
    rho = np.zeros(n_draw)
    rho_even = 1.0
    rho[0] = rho_even
    rho_odd = 1.0 - (mean_var - np.mean(acov[:, 1])) / var_plus
    rho[1] = rho_odd
    t = 1
    while t < (n_draw - 3) and (rho_even + rho_odd) > 0.0:
        rho_even = 1.0 - (mean_var - np.mean(acov[:, t + 1])) / var_plus
        rho_odd = 1.0 - (mean_var - np.mean(acov[:, t + 2])) / var_plus
        if (rho_even + rho_odd) >= 0:
            rho[t + 1] = rho_even
            rho[t + 2] = rho_odd
        t += 2
    max_t = t - 2
    if rho_even > 0:
        rho[max_t + 1] = rho_even
    t = 1
    while t <= max_t - 2:
        if (rho[t + 1] + rho[t + 2]) > (rho[t - 1] + rho[t]):
            rho[t + 1] = (rho[t - 1] + rho[t]) / 2.0
            rho[t + 2] = rho[t + 1]
        t += 2
    ess = n_chain * n_draw
    tau = -1.0 + 2.0 * np.sum(rho[:max_t + 1]) + np.sum(rho[max_t + 1:max_t + 2])
    tau = max(tau, 1 / np.log10(ess))
    return float(ess / tau)


def ess_bulk(x):
    xs = _split(np.asarray(x, float))
    z = _ndtri((_rank_avg(xs) - 0.375) / (xs.size + 0.25)).reshape(xs.shape)
    return _ess(z)


def ess_quantile(x, p):
    x = np.asarray(x, float)
    return _ess(_split((x <= np.quantile(x, p)).astype(float)))


def ess_tail(x):
    a, b = ess_quantile(x, 0.05), ess_quantile(x, 0.95)
    return float(np.nanmin([a, b])) if np.isfinite(a) or np.isfinite(b) else float("nan")


# ======================================================================================================== context
class Cfg:
    pass


def make_cfg(args):
    c = Cfg()
    c.mock = bool(args.mock_root)
    if c.mock:
        m = Path(args.mock_root).resolve()
        c.hold, c.repo, c.gq, c.out = m / "HOLD", m / "REPO", m / "bin" / "symphony_ppc_gq", m / "r1_rescore"
        c.scratch_root, c.home = m / "scratch", m / "home"
        c.gate_ref = Path(args.gate_ref) if args.gate_ref else m / "HOLD" / "cv_pooled" / "pooled_scores.json"
        c.fullfit_min_bytes = 10_000
        c.sbc_dirs = {k: (c.repo if base == "repo" else c.home) / rel for k, (base, rel) in SBC_REL.items()}
    else:
        c.hold, c.repo, c.gq, c.out, c.scratch_root, c.home = HOLD, REPO, GQ, OUT, SCRATCH, HOME
        c.gate_ref = Path(args.gate_ref) if args.gate_ref else None   # None: the embedded evidence values
        c.fullfit_min_bytes = int(5e9)
        c.sbc_dirs = {k: (REPO if base == "repo" else HOME) / rel for k, (base, rel) in SBC_REL.items()}
    c.fullfit_dir = args.fullfit_dir or os.environ.get("FULLFIT_DIR") or str(c.repo / FULLFIT_REL)
    c.items = set(args.items.split(","))
    c.job = os.environ.get("SLURM_JOB_ID")
    return c


def want(cfg, item):
    return "all" in cfg.items or item in cfg.items


def preflight(cfg):
    """Every path the core needs, confirmed before any work. Optional inputs are only recorded."""
    need = [cfg.hold, cfg.repo / "src" / "paths.py"]
    for f in PRIMARY:
        root = cfg.hold / ("fold_%02d_ho" % f)
        need += [root / "stan_data_fit.json", root / "stan_data_targets.json", root / "targets_meta.csv",
                 root / "fit_record_cv.json", root / "score" / "gq_ho.csv"]
        if f != 1:
            need.append(root / "data_record.json")
    missing = [str(p) for p in need if not p.exists()]
    if missing:
        raise Stop("missing required inputs: " + "; ".join(missing))
    opt = {}
    for f in PRIMARY + EXPLORATORY:
        root = cfg.hold / ("fold_%02d_ho" % f)
        for rel in ("score/target_scores.csv", "score/scores.json", "score_sens/gq_ho.csv",
                    "score_sens/target_scores.csv", "data_record.json"):
            opt["fold_%d/%s" % (f, rel)] = (root / rel).exists()
    for rel in ("cv/score_fold.py", "cv/combine_fold.py", "bridge_g1/bridge_gate.py", "bridge_g1/bridge_g1.json",
                "cv_pooled/pooled_scores.json", "cv_pooled_sens/pooled_scores.json"):
        opt[rel] = (cfg.hold / rel).exists()
    opt["gq_executable"] = cfg.gq.exists()
    return opt


def load_context(cfg):
    sys.path.insert(0, str(cfg.repo / "src"))
    import paths
    pre, spl = Path(paths.PREPROC_DIR), Path(paths.SPLITS_DIR)
    pre = pre if pre.is_absolute() else cfg.repo / pre
    spl = spl if spl.is_absolute() else cfg.repo / spl
    for p in (pre / "baseline.csv", spl / "fold_assignments.csv"):
        if not p.exists():
            raise Stop("missing required input " + str(p))
    ctx = Cfg()
    ctx.paths, ctx.pre, ctx.spl = paths, pre, spl
    ctx.baseline = pd.read_csv(pre / "baseline.csv")
    ctx.participants = np.sort(ctx.baseline["patno"].unique())
    ctx.assign = pd.read_csv(spl / "fold_assignments.csv")
    ctx.age = ctx.baseline.drop_duplicates("patno").set_index("patno")["age_baseline_years"].reindex(
        ctx.participants).to_numpy(float)
    ctx.paths_note = {"preproc_dir_is_results_02_preprocessing": pre.resolve() == (cfg.repo / "results" / "02_preprocessing").resolve(),
                      "splits_dir_is_results_01_splits": spl.resolve() == (cfg.repo / "results" / "01_splits").resolve(),
                      "omics_csv_present": (pre / "omics.csv").exists(), "visits_csv_present": (pre / "visits.csv").exists()}
    return ctx


def verbatim_check(cfg):
    """Each copied function must appear, line for line (indentation aside), in the cluster's code-of-record file."""
    files = {"score_fold.py": cfg.hold / "cv" / "score_fold.py", "combine_fold.py": cfg.hold / "cv" / "combine_fold.py",
             "bridge_gate.py": cfg.hold / "bridge_g1" / "bridge_gate.py"}
    out = {}
    mod = sys.modules[__name__]
    for fname, funcs in VERBATIM.items():
        p = files[fname]
        if not p.exists():
            out[fname] = "UNAVAILABLE: file not found"
            continue
        text = [l.strip() for l in p.read_text().splitlines()]
        joined = "\n".join(text)
        res = {}
        for fn in funcs:
            mine = "\n".join(l.strip() for l in inspect.getsource(getattr(mod, fn)).splitlines())
            res[fn] = mine in joined
        entry = {"all_verbatim": all(res.values()), "functions_not_verbatim": [k for k, v in res.items() if not v]}
        if fname == "score_fold.py":
            s = sha_file(p)
            entry["sha256"] = s
            entry["sha256_is_code_of_record"] = s == SCORE_FOLD_SHA
        out[fname] = entry
    return out


# ======================================================================================================== one fold
def load_fold(f, cfg, ctx, sdir_name):
    """score_fold.py main() up to target_scores.csv, verbatim in every scoring line, plus per-target extras."""
    root = cfg.hold / ("fold_%02d_ho" % f)
    sdir = root / sdir_name
    if f == 1:
        FIT_SHA, TGT_SHA_HEAD, TGT_SHA_TAIL = FOLD1_FIT_SHA, FOLD1_TGT_SHA_HEAD, FOLD1_TGT_SHA_TAIL
    else:
        drec = json.loads((root / "data_record.json").read_text())
        FIT_SHA, TGT_SHA_HEAD, TGT_SHA_TAIL = drec["fit_data_sha256"], drec["target_data_sha256"], ""
    raw_fit = (root / "stan_data_fit.json").read_bytes()
    raw_tgt = (root / "stan_data_targets.json").read_bytes()
    sf, st = hashlib.sha256(raw_fit).hexdigest(), hashlib.sha256(raw_tgt).hexdigest()
    sha_ok = sf == FIT_SHA and st.startswith(TGT_SHA_HEAD) and st.endswith(TGT_SHA_TAIL)
    print("FOLD", f, "SOURCE", sdir_name, "DATA_SHA256_MATCH", sha_ok, flush=True)
    if not sha_ok and not cfg.mock:
        raise Stop("fold_%d data sha mismatch" % f)
    rec = json.loads((root / "fit_record_cv.json").read_text())
    fit, tgt = json.loads(raw_fit), json.loads(raw_tgt)
    meta = pd.read_csv(root / "targets_meta.csv")
    L, U = np.asarray(tgt["Lk"], float), np.asarray(tgt["Uk"], float)
    n_tgt = tgt["n_obs"]
    if len(meta) != n_tgt or not np.allclose(meta["y"].to_numpy(), np.asarray(tgt["y"], float)):
        raise Stop("fold_%d targets_meta does not match the target data" % f)
    if not np.array_equal(meta["k"].to_numpy(), np.asarray(tgt["obs_k"])):
        raise Stop("fold_%d endpoint order mismatch" % f)
    # test set, exactly as score_fold.py builds it (cluster branch)
    participants = ctx.participants
    if len(participants) != fit["N"]:
        raise Stop("participant order mismatch")
    assign = ctx.assign
    test_patno = set(int(p) for p in assign.loc[assign["fold"] == f, "patno"])
    test_index = {i for i, p in enumerate(participants) if int(p) in test_patno}
    age = ctx.age
    if not set(meta["i"]).issubset(test_index):
        raise Stop("fold_%d: a target belongs to a non-test participant" % f)

    obs = obs_table(fit)
    obs["test"] = obs["i"].isin(test_index)
    leak = int(((obs["test"]) & (obs["t"] > ANCHOR)).sum())
    if leak:
        raise Stop("fold_%d masking violated" % f)

    draws = read_gq(sdir / "gq_ho.csv", n_tgt)
    print("FOLD", f, "TWIN_DRAWS", draws.shape[0], "TARGETS", draws.shape[1], flush=True)
    if not np.all(np.isfinite(draws)):
        raise Stop("fold_%d non-finite forecast draws" % f)

    # LOCF residuals from training participants, same anchor rule as the targets (verbatim)
    train = obs[~obs["test"]].copy()
    pre = train[train["t"] <= ANCHOR]
    anchor_t = pre.groupby("i")["t"].max()
    last = pre.sort_values("t").groupby(["i", "k"])["y"].last()
    post = train[train["t"] > ANCHOR].copy()
    post["anchor_t"] = post["i"].map(anchor_t).fillna(0.0)
    post["h"] = post["t"] - post["anchor_t"]
    post["last"] = [last.get((i, k), np.nan) for i, k in zip(post["i"], post["k"])]
    post = post.dropna(subset=["last"])
    post["res"] = post["y"] - post["last"]
    post["bin"] = np.digitize(post["h"], BINS) - 1
    resid = {}
    bin_report = {}
    for k in ENDPOINTS:
        pk = post[post["k"] == k]
        for b in range(len(BINS) - 1):
            rb = pk.loc[pk["bin"] == b, "res"].to_numpy()
            pooled = rb.size < MIN_BIN
            resid[(k, b)] = pk["res"].to_numpy() if pooled else rb
            bin_report["%d_%d" % (k, b)] = {"n": int(rb.size), "pooled": bool(pooled)}

    # LMM on training participants only (verbatim)
    lmm = {}
    for k in ENDPOINTS:
        tk = train[train["k"] == k]
        groups = [(g["t"].to_numpy(), g["y"].to_numpy()) for _, g in tk.groupby("i")]
        th = lmm_em(groups)
        lmm[k] = th

    test_kept = obs[obs["test"]]
    visits_pre = test_kept.groupby("i")["t"].nunique()
    tk_groups = {key: g for key, g in test_kept.groupby(["i", "k"])}
    rng = np.random.default_rng(SEED_LMM)
    zq = {0.25: -0.6744897501960817, 0.75: 0.6744897501960817, 0.025: -1.959963984540054, 0.975: 1.959963984540054}

    rec_rows = []
    cond = {}
    nan = float("nan")
    for q in range(n_tgt):
        i, k, t, y, h = int(meta.at[q, "i"]), int(meta.at[q, "k"]), float(meta.at[q, "t"]), \
            float(meta.at[q, "y"]), float(meta.at[q, "horizon"])
        g = tk_groups.get((i, k))
        row = {"q": q, "i": i, "k": k, "t": t, "h": h, "y": y,
               "cohort": str(meta.at[q, "cohort"]), "sex": int(meta.at[q, "sex"])}
        x = draws[:, q]
        qs = np.quantile(x, [0.025, 0.25, 0.5, 0.75, 0.975])
        row.update(tw_c50=float(qs[1] <= y <= qs[3]), tw_c95=float(qs[0] <= y <= qs[4]),
                   tw_crps=crps_samples(x, y), tw_ae=abs(qs[2] - y))
        # extras (R1): twin widths and interval scores
        row.update(tw_w95=qs[4] - qs[0], tw_w50=qs[3] - qs[1], tw_is05=float(interval_score(qs[0], qs[4], y, 0.05)),
                   tw_is50=float(interval_score(qs[1], qs[3], y, 0.5)))
        if g is not None and len(g):
            lv = float(g.sort_values("t")["y"].iloc[-1])
            b = int(np.digitize([h], BINS)[0] - 1)
            xs = np.clip(lv + resid[(k, b)], L[k - 1], U[k - 1])
            ql = np.quantile(xs, [0.025, 0.25, 0.75, 0.975])
            row.update(locf=1.0, lo_c50=float(ql[1] <= y <= ql[2]), lo_c95=float(ql[0] <= y <= ql[3]),
                       lo_crps=crps_samples(xs, y), lo_ae=abs(lv - y))
            row["lv"] = lv
            if k in EVENT:
                direction, thr = EVENT[k]
                row["ev"] = float((y - lv) >= thr) if direction == "up" else float((lv - y) >= thr)
                row["p_tw"] = event_p(x, lv, k)
                row["p_lo"] = event_p(xs, lv, k)
            # extras (R1): LOCF widths, interval scores, discrete reading
            d95, d50, F, Fm = discrete_1d(xs, y, L[k - 1], U[k - 1])
            row.update(lo_w95=ql[3] - ql[0], lo_w50=ql[2] - ql[1], lo_is05=float(interval_score(ql[0], ql[3], y, 0.05)),
                       lo_is50=float(interval_score(ql[1], ql[2], y, 0.5)), lo_dc95=d95, lo_dc50=d50, lo_F=F, lo_Fm1=Fm)
            tt, yy = g["t"].to_numpy(), g["y"].to_numpy()
        else:
            row.update(locf=0.0, lo_c50=np.nan, lo_c95=np.nan, lo_crps=np.nan, lo_ae=np.nan)
            row.update(lo_w95=nan, lo_w50=nan, lo_is05=nan, lo_is50=nan, lo_dc95=nan, lo_dc50=nan, lo_F=nan, lo_Fm1=nan)
            tt, yy = np.array([]), np.array([])
        th = lmm[k]
        bh, Vb = lmm_condition(th, tt, yy)
        cond[(i, k)] = (bh, Vb)
        xv = np.array([1.0, t])
        mu = float(xv @ (th["beta"] + bh))
        sd = float(np.sqrt(xv @ Vb @ xv + th["s2"]))
        lo_, hi_ = L[k - 1], U[k - 1]
        ivl = {p: min(max(mu + z * sd, lo_), hi_) for p, z in zq.items()}
        xs = np.clip(mu + sd * rng.standard_normal(M_LMM), lo_, hi_)
        row.update(lm_c50=float(ivl[0.25] <= y <= ivl[0.75]), lm_c95=float(ivl[0.025] <= y <= ivl[0.975]),
                   lm_crps=crps_samples(xs, y), lm_ae=abs(min(max(mu, lo_), hi_) - y))
        if "ev" in row:
            row["p_lm"] = event_p(xs, row["lv"], k)
        # extras (R1): LMM widths, interval scores, discrete reading of its 2,000 draws
        d95, d50, F, Fm = discrete_1d(xs, y, lo_, hi_)
        row.update(lm_w95=ivl[0.975] - ivl[0.025], lm_w50=ivl[0.75] - ivl[0.25],
                   lm_is05=float(interval_score(ivl[0.025], ivl[0.975], y, 0.05)),
                   lm_is50=float(interval_score(ivl[0.25], ivl[0.75], y, 0.5)), lm_dc95=d95, lm_dc50=d50, lm_F=F, lm_Fm1=Fm)
        row["age"] = float(age[i])
        row["visits_pre"] = int(visits_pre.get(i, 0))
        rec_rows.append(row)
    df = pd.DataFrame(rec_rows)
    first = df.groupby(["i", "k"])["t"].transform("min")
    df["w_next"] = (df["t"] == first)
    df["last_h"] = df.groupby("i")["h"].transform("max")
    for col in ("lv", "ev", "p_tw", "p_lo", "p_lm"):
        if col not in df:
            df[col] = np.nan
    df["fold"] = f

    # extras (R1), vectorised over targets: twin discrete reading and fair CRPS of the 400 stored draws
    kk = df["k"].to_numpy(int)
    yv = df["y"].to_numpy(float)
    xr = np.clip(np.round(draws), L[kk - 1][None, :], U[kk - 1][None, :])
    xsr = np.sort(xr, axis=0)
    m = draws.shape[0]
    df["tw_dc95"] = ((xsr[j_of(m, 0.025)] <= yv) & (yv <= xsr[j_of(m, 0.975)])).astype(float)
    df["tw_dc50"] = ((xsr[j_of(m, 0.25)] <= yv) & (yv <= xsr[j_of(m, 0.75)])).astype(float)
    df["tw_F"] = (xr <= yv[None, :]).mean(axis=0)
    df["tw_Fm1"] = (xr <= (yv - 1.0)[None, :]).mean(axis=0)
    df["tw_fcrps"] = crps_vec(draws, yv, fair=True)
    vec_dev = float(np.max(np.abs(crps_vec(draws, yv, fair=False) - df["tw_crps"].to_numpy(float))))
    del xr, xsr

    # regression against the stored per-target file and the stored LMM
    reg = {"crps_vectorised_vs_crps_samples_max_abs": vec_dev}
    tsp = sdir / "target_scores.csv"
    if tsp.exists():
        ts = pd.read_csv(tsp)
        cols = ["tw_c50", "tw_c95", "tw_crps", "tw_ae", "locf", "lo_c50", "lo_c95", "lo_crps", "lo_ae", "lv", "ev",
                "p_tw", "p_lo", "lm_c50", "lm_c95", "lm_crps", "lm_ae", "p_lm", "h", "y", "t"]
        if len(ts) != len(df) or not np.array_equal(ts["i"].to_numpy(), df["i"].to_numpy()) or \
                not np.array_equal(ts["k"].to_numpy(), df["k"].to_numpy()):
            reg["target_scores_rows_align"] = False
            reg["target_scores_match"] = False
        else:
            worst, bad = 0.0, []
            for c in cols:
                a, b2 = df[c].to_numpy(float), ts[c].to_numpy(float)
                na, nb = np.isnan(a), np.isnan(b2)
                if not np.array_equal(na, nb):
                    bad.append(c)
                    continue
                d = float(np.max(np.abs(a[~na] - b2[~na]))) if (~na).any() else 0.0
                worst = max(worst, d)
                if d > 1e-9:
                    bad.append(c)
            wn = bool(np.array_equal(ts["w_next"].astype(bool).to_numpy(), df["w_next"].to_numpy()))
            reg.update(target_scores_rows_align=True, max_abs_diff=worst, columns_differing=bad, w_next_equal=wn,
                       target_scores_match=(not bad) and wn)
    else:
        reg["target_scores_match"] = None
    sjp = sdir / "scores.json"
    if sjp.exists():
        sj = json.loads(sjp.read_text())
        dl = 0.0
        for k, th in lmm.items():
            v = sj["lmm"][str(k)]
            dl = max(dl, float(np.max(np.abs(np.asarray(v["beta"]) - th["beta"]))),
                     float(np.max(np.abs(np.asarray(v["G"]) - th["G"]))), abs(float(v["s2"]) - th["s2"]))
        reg["lmm_vs_scores_json_max_abs"] = dl
        reg["locf_bins_equal_scores_json"] = sj.get("locf_bins") == bin_report
    print("FOLD", f, "REGRESSION", json.dumps({k: v for k, v in reg.items() if k != "columns_differing"}), flush=True)
    # anchor time per participant (kept observations of test participants)
    anchor = test_kept.groupby("i")["t"].max()
    return {"fold": f, "root": root, "sdir": sdir, "df": df, "draws": draws, "lmm": lmm, "cond": cond, "L": L, "U": U,
            "anchor": anchor, "reg": reg, "converged": bool(rec.get("converged")), "n_tgt": int(n_tgt),
            "fit_sha_ok": sha_ok}


# ======================================================================================================== strata labels
def truthy3(v):
    """True / False / None (unknown) from 0/1, booleans or yes/no strings."""
    try:
        if v is None or pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, float, np.integer, np.floating)):
        return bool(v != 0)
    s = str(v).strip().lower()
    if s in ("1", "true", "yes", "y", "t", "1.0"):
        return True
    if s in ("0", "false", "no", "n", "f", "0.0"):
        return False
    return None


TIME_CANDIDATES = ("years_since_baseline", "years_from_baseline", "t", "years", "time_years", "t_years",
                   "visit_years", "yrs_since_bl", "years_bl", "time")


def strata_tables(cfg, ctx):
    """Per-participant labels indexed by the Stan index i (participants = sorted unique baseline patno)."""
    notes = {}
    part = ctx.participants
    b = ctx.baseline.drop_duplicates("patno").set_index("patno").reindex(part)
    lab = pd.DataFrame(index=np.arange(len(part)))
    groups = [("RBD", ["enrl_rbd"]), ("LRRK2", ["enrl_lrrk2"]), ("GBA", ["enrl_gba"]),
              ("SNCA/PRKN/PINK1/other genetic", ["enrl_snca", "enrl_prkn", "enrl_pink1", "enrl_othgv"]),
              ("hyposmia", ["enrl_hpsm"])]
    present = [c for _, cols in groups for c in cols if c in b.columns]
    notes["prodromal_flag_columns_missing"] = [c for _, cols in groups for c in cols if c not in b.columns]
    if present:
        sub = []
        for j in range(len(part)):
            label = "other"
            for name, cols in groups:
                if any(truthy3(b[c].iat[j]) for c in cols if c in b.columns):
                    label = name
                    break
            sub.append(label)
        lab["prod_sub"] = sub
    else:
        lab["prod_sub"] = None
    if "converted_to_pd" in b.columns:
        lab["conv"] = [{True: "converter", False: "non-converter"}.get(truthy3(v), "unknown") for v in b["converted_to_pd"]]
    else:
        lab["conv"] = None
        notes["converted_to_pd"] = "UNAVAILABLE: column not in baseline.csv"
    om = ctx.pre / "omics.csv"
    if om.exists():
        o = pd.read_csv(om)
        if {"patno", "saa_positive", "saa_missing"}.issubset(o.columns):
            def saa_of(g):
                vals = [(truthy3(p), truthy3(mm)) for p, mm in zip(g["saa_positive"], g["saa_missing"])]
                known = [p for p, mm in vals if p is not None and not mm]
                if not known:
                    return "SAA missing"
                return "SAA positive" if any(known) else "SAA negative"
            m = {p: saa_of(g) for p, g in o.groupby("patno")}
            lab["saa"] = [m.get(p, "SAA missing") for p in part]
            notes["saa_participants_without_omics_row"] = cnt(sum(1 for p in part if p not in m))
        else:
            lab["saa"] = None
            notes["saa"] = "UNAVAILABLE: omics.csv lacks patno, saa_positive or saa_missing"
    else:
        lab["saa"] = None
        notes["saa"] = "UNAVAILABLE: omics.csv not found"
    vis = None
    vp = ctx.pre / "visits.csv"
    if vp.exists():
        head = pd.read_csv(vp, nrows=0).columns.tolist()
        tcol = next((c for c in TIME_CANDIDATES if c in head), None)
        if "patno" in head and "ledd" in head and tcol:
            v = pd.read_csv(vp, usecols=["patno", tcol, "ledd"])
            pos = {p: j for j, p in enumerate(part)}
            v["ix"] = v["patno"].map(pos)
            v = v.dropna(subset=["ix", tcol])
            vis = {int(j): (g[tcol].to_numpy(float)[np.argsort(g[tcol].to_numpy(float), kind="mergesort")],
                            g["ledd"].to_numpy(float)[np.argsort(g[tcol].to_numpy(float), kind="mergesort")])
                   for j, g in v.groupby("ix")}
            notes["visits_time_column"] = tcol
        else:
            notes["dose"] = "UNAVAILABLE: visits.csv lacks the participant-number column, ledd or a years-since-baseline column; columns: " + \
                            ",".join([c for c in head if "patno" not in c.lower() and "patient" not in c.lower()][:60])
    else:
        notes["dose"] = "UNAVAILABLE: visits.csv not found"
    return lab, vis, notes


def ledd_at(vis, j, t, tol=0.125):
    v = vis.get(j)
    if v is None:
        return np.nan
    tt, ll = v
    a = np.searchsorted(tt, t)
    best, bd = np.nan, tol + 1e-12
    for c in (a - 1, a):
        if 0 <= c < tt.size and abs(tt[c] - t) <= bd:
            best, bd = ll[c], abs(tt[c] - t)
    return best


def attach_strata(fo, lab, vis):
    df = fo["df"]
    ii = df["i"].to_numpy(int)
    df["sex_label"] = df["sex"].map(SEX).fillna("unknown")
    for c in ("prod_sub", "conv", "saa"):
        df[c] = lab[c].to_numpy()[ii] if lab[c].notna().any() else None
    if vis is not None:
        chg = []
        for i, t, coh in zip(ii, df["t"].to_numpy(float), df["cohort"].to_numpy()):
            if coh != PD:
                chg.append(None)
                continue
            a = ledd_at(vis, i, float(fo["anchor"].get(i, np.nan)))
            b = ledd_at(vis, i, t)
            chg.append("unknown" if (np.isnan(a) or np.isnan(b)) else ("change >= 100 mg" if abs(b - a) >= 100 else
                                                                         "change < 100 mg"))
        df["dose_chg"] = chg
    else:
        df["dose_chg"] = None


# ======================================================================================================== pools
class Pool:
    """Pooled targets of several folds; participant-cluster bootstrap exactly as pool_folds.py builds it."""

    def __init__(self, name, frames):
        df = pd.concat(frames, ignore_index=True)
        if (df.groupby("i")["fold"].nunique() > 1).any():
            raise Stop("a participant is a test participant in more than one fold")
        self.name = name
        self.parts = np.array(sorted(df["i"].unique()))
        df["pp"] = df["i"].map({p: n for n, p in enumerate(self.parts)})
        rng = np.random.default_rng(SEED_BOOT)
        self.W = np.vstack([np.bincount(rng.integers(0, self.parts.size, self.parts.size), minlength=self.parts.size)
                            for _ in range(B_BOOT)]).astype(float)
        self.df = df
        self.P = self.parts.size

    def raw(self, sub, col, wcol=None):
        v = sub[col].to_numpy(float)
        w = np.ones(len(sub)) if wcol is None else sub[wcol].to_numpy(float)
        sums = np.bincount(sub["pp"], weights=v * w if wcol is not None else v, minlength=self.P)
        cnt_ = (np.bincount(sub["pp"], minlength=self.P).astype(float) if wcol is None else
                np.bincount(sub["pp"], weights=w, minlength=self.P))
        return sums.sum() / cnt_.sum(), (self.W @ sums) / np.maximum(self.W @ cnt_, 1e-12)

    def boot(self, sub, col, wcol=None):
        est, bs = self.raw(sub, col, wcol)
        lo, hi = np.nanquantile(bs, [0.025, 0.975])
        return [r4(est), r4(lo), r4(hi)]


def pick(df, k=None, coh=None, w="all", common=False):
    s = df
    if k is not None:
        s = s[s["k"] == k]
    if coh is not None:
        s = s[s["cohort"] == coh]
    if w != "all":
        lo, hi = WIN[w]
        s = s[(s["h"] >= lo) & (s["h"] <= hi)]
    if common:
        s = s[s["locf"] == 1.0]
    return s


def npart(s):
    return int(s["i"].nunique())


SUPP = {"n_part": "<10", "suppressed": True}
FORECASTERS = (("twin", "tw", False), ("lmm", "lm", False), ("locf", "lo", True), ("twin_common", "tw", True),
               ("lmm_common", "lm", True))


def cells(pool, fn, cohorts=COHORTS, windows=("all", "2y")):
    out = {}
    for k, name in ENDPOINTS.items():
        for cname, coh in cohorts.items():
            for w in windows:
                out["%s|%s|%s" % (name, cname, w)] = fn(pool, k, coh, w)
    return out


# ---- M-42
def item_widths(pool):
    def fn(pool, k, coh, w):
        cell = {}
        for fc, pre, common in FORECASTERS:
            s = pick(pool.df, k, coh, w, common)
            if npart(s) < MIN_PART:
                cell[fc] = SUPP
                continue
            c = {"n_targets": len(s), "n_part": npart(s)}
            for m in ("w50", "w95", "is50", "is05"):
                c[m + "_mean"] = pool.boot(s, pre + "_" + m)
                c[m + "_median"] = r4(np.median(s[pre + "_" + m].to_numpy(float)))
            cell[fc] = c
        return cell
    return {"note": "w = upper minus lower central-interval bound (twin: draw quantiles; LOCF: residual-sample quantiles;"
                    " LMM: clipped normal bounds, as score_fold.py); is = interval score at alpha 0.05 (95%) and 0.5"
                    " (50%), Gneiting and Raftery 2007; mean with participant-cluster bootstrap 95% interval;"
                    " *_common = targets where LOCF is defined",
            "cells": cells(pool, fn)}


# ---- M-31, M-35
def add_pit(df):
    for pre in ("tw", "lo", "lm"):
        F, Fm = df[pre + "_F"].to_numpy(float), df[pre + "_Fm1"].to_numpy(float)
        pit = Fm + df["V"].to_numpy(float) * (F - Fm)
        df[pre + "_pit"] = pit
        with np.errstate(invalid="ignore"):
            df[pre + "_pit95"] = np.where(np.isnan(pit), np.nan, ((pit >= 0.025) & (pit <= 0.975)).astype(float))
            df[pre + "_pit50"] = np.where(np.isnan(pit), np.nan, ((pit >= 0.25) & (pit <= 0.75)).astype(float))


def item_discrete(pool):
    def fn(pool, k, coh, w):
        cell = {}
        for fc, pre, common in FORECASTERS:
            s = pick(pool.df, k, coh, w, common)
            if npart(s) < MIN_PART:
                cell[fc] = SUPP
                continue
            cell[fc] = {"n_targets": len(s), "n_part": npart(s),
                        "c95_continuous": pool.boot(s, pre + "_c95"), "c50_continuous": pool.boot(s, pre + "_c50"),
                        "c95_rounded_interval": pool.boot(s, pre + "_dc95"),
                        "c50_rounded_interval": pool.boot(s, pre + "_dc50"),
                        "c95_randomised_pit": pool.boot(s, pre + "_pit95"),
                        "c50_randomised_pit": pool.boot(s, pre + "_pit50")}
        return cell
    c = cells(pool, fn)
    nonint = {ENDPOINTS[k]: r4(np.mean(np.abs(pick(pool.df, k)["y"] - np.round(pick(pool.df, k)["y"])) > 1e-9))
              for k in ENDPOINTS}
    return {"note": "draws rounded to integers (numpy half-to-even, as event_p) and clipped to [L, U]; interval ="
                    " inverse-ECDF 2.5-97.5 and 25-75 quantiles of the rounded draws, inclusive; randomised PIT ="
                    " F(y-1) + V (F(y) - F(y-1)), V ~ U(0,1), seed 20261131, one V per target shared by all"
                    " forecasters; LMM uses its 2,000 score_fold.py draws (seed 20261022)",
            "share_non_integer_y": nonint,
            "prodromal_updrs3": {w: c["UPDRS-III|Prodromal|%s" % w] for w in ("all", "2y")},
            "cells": c}


# ---- M-36, M-06
def item_pit_hist(pool):
    edges = np.linspace(0.0, 1.0, 11)

    def fn(pool, k, coh, w):
        cell = {}
        for fc, pre in (("twin", "tw"), ("lmm", "lm")):
            s = pick(pool.df, k, coh, w)
            if npart(s) < MIN_PART:
                cell[fc] = SUPP
                continue
            pit = s[pre + "_pit"].to_numpy(float)
            h, _ = np.histogram(pit, bins=edges)
            share = h / max(h.sum(), 1)
            cell[fc] = {"n_targets": len(s), "n_part": npart(s), "bin_share": [r4(x) for x in share],
                        "max_abs_dev_from_0_1": r4(np.max(np.abs(share - 0.1))),
                        "share_below_0_025": r4(np.mean(pit < 0.025)), "share_above_0_975": r4(np.mean(pit > 0.975))}
        return cell
    return {"note": "ten equal bins on [0, 1] of the randomised PIT (same V as M-31); shares, not counts",
            "cells": cells(pool, fn)}


# ---- M-21
def verdict(est, lo):
    return "release" if lo >= RELEASE_LB else ("caution" if est >= RELEASE_LB else "withhold")


def item_release(pool, folds_frames=None):
    out = {"note": "class = score x cohort; release if the lower bound of the participant-cluster bootstrap 95% interval"
                   " of 95% coverage >= 0.90; caution if only the estimate is >= 0.90; else withhold; B = 1,000,"
                   " seed 20261021; verdicts from unrounded values", "pooled": {}}
    for fc, pre, common in FORECASTERS:
        for k, name in ENDPOINTS.items():
            for cname in ("PD", "Prodromal"):
                for w in ("all", "2y"):
                    s = pick(pool.df, k, COHORTS[cname], w, common)
                    key = "%s|%s|%s|%s" % (fc, name, cname, w)
                    if npart(s) < MIN_PART:
                        out["pooled"][key] = SUPP
                        continue
                    est, bs = pool.raw(s, pre + "_c95")
                    lo, hi = np.nanquantile(bs, [0.025, 0.975])
                    out["pooled"][key] = {"cov95": [r4(est), r4(lo), r4(hi)], "verdict": verdict(est, lo),
                                          "n_targets": len(s), "n_part": npart(s)}
    if folds_frames is None:
        return out
    # leave-one-fold-out cross-fitting over folds 1, 3, 4
    lofo, summ = {}, {}
    for held in PRIMARY:
        trn = Pool("train", [folds_frames[f] for f in PRIMARY if f != held])
        tst = Pool("test", [folds_frames[held]])
        for fc, pre, common in FORECASTERS:
            for k, name in ENDPOINTS.items():
                for cname in ("PD", "Prodromal"):
                    for w in ("all", "2y"):
                        key = "%s|%s|%s|%s|heldout_fold_%d" % (fc, name, cname, w, held)
                        s_tr = pick(trn.df, k, COHORTS[cname], w, common)
                        s_te = pick(tst.df, k, COHORTS[cname], w, common)
                        if npart(s_tr) < MIN_PART or npart(s_te) < MIN_PART:
                            lofo[key] = SUPP
                            continue
                        est, bs = trn.raw(s_tr, pre + "_c95")
                        lo, hi = np.nanquantile(bs, [0.025, 0.975])
                        v = verdict(est, lo)
                        lofo[key] = {"verdict_from_two_folds": v, "cov95_two_folds": [r4(est), r4(lo), r4(hi)],
                                     "realised_cov95_heldout": tst.boot(s_te, pre + "_c95"),
                                     "n_part_heldout": npart(s_te), "n_targets_heldout": len(s_te)}
                        sk = "%s|%s" % (fc, w)
                        summ.setdefault(sk, {}).setdefault(v, []).append(s_te[pre + "_c95"].to_numpy(float))
    sm = {}
    for sk, d in summ.items():
        total = sum(len(v) for v in d.values())
        sm[sk] = {}
        for v, arrs in d.items():
            a = np.concatenate(arrs)
            sm[sk][v] = {"share_of_class_folds": r4(len(arrs) / total), "realised_cov95_target_weighted": r4(a.mean()),
                         "n_targets": cnt(a.size)}
    out["leave_one_fold_out"] = {"note": "verdict fixed on two folds (their own participant bootstrap, seed 20261021),"
                                         " realised 95% coverage on the third (its own bootstrap); summary pools the"
                                         " held-out targets of every class-fold with the same verdict",
                                 "cells": lofo, "summary": sm}
    return out


# ---- M-49
def item_pweight(pool):
    def fn(pool, k, coh, w):
        cell = {}
        for fc, pre, common in FORECASTERS:
            s = pick(pool.df, k, coh, w, common).copy()
            if npart(s) < MIN_PART:
                cell[fc] = SUPP
                continue
            s["wt"] = 1.0 / s.groupby("i")["k"].transform("size").to_numpy(float)
            cell[fc] = {"n_targets": len(s), "n_part": npart(s),
                        "c95_target_weighted": pool.boot(s, pre + "_c95"),
                        "c95_participant_weighted": pool.boot(s, pre + "_c95", "wt"),
                        "c50_target_weighted": pool.boot(s, pre + "_c50"),
                        "c50_participant_weighted": pool.boot(s, pre + "_c50", "wt")}
        return cell
    return {"note": "weight 1 / (targets of the participant and score in the cell); within a score and cohort, all"
                    " horizons, this is the stated weight; bootstrap with the same participant resamples",
            "cells": cells(pool, fn)}


# ---- M-26, M-53, M-13
def item_strata(pool, notes):
    df = pool.df
    out = {"note": "twin and LMM 95% coverage, all horizons; participant-cluster bootstrap; cells under 10 participants"
                   " suppressed", "label_notes": notes, "families": {}}

    def stratum(s):
        if npart(s) < MIN_PART:
            return SUPP
        return {"n_targets": len(s), "n_part": npart(s), "twin_c95": pool.boot(s, "tw_c95"),
                "lmm_c95": pool.boot(s, "lm_c95"), "twin_c50": pool.boot(s, "tw_c50")}

    fam = {}
    for k, name in ENDPOINTS.items():
        for cname in ("PD", "Prodromal"):
            for sx in ("Female", "Male"):
                fam["%s|%s|%s" % (name, cname, sx)] = stratum(df[(df["k"] == k) & (df["cohort"] == COHORTS[cname]) &
                                                                (df["sex_label"] == sx)])
    out["families"]["sex_within_cohort"] = fam
    for col, family, cohort_filter in (("prod_sub", "prodromal_subgroup", PRO), ("conv", "converter_prodromal", PRO),
                                       ("dose_chg", "ledd_change_anchor_to_target_PD", PD)):
        if df[col].isna().all():
            out["families"][family] = "UNAVAILABLE: labels not built (see label_notes)"
            continue
        fam = {}
        for k, name in ENDPOINTS.items():
            sk = df[(df["k"] == k) & (df["cohort"] == cohort_filter)]
            for val in sorted(v for v in sk[col].dropna().unique()):
                fam["%s|%s" % (name, val)] = stratum(sk[sk[col] == val])
        out["families"][family] = fam
    if df["saa"].isna().all():
        out["families"]["saa"] = "UNAVAILABLE: labels not built (see label_notes)"
    else:
        fam = {}
        for k, name in ENDPOINTS.items():
            for cname, coh in COHORTS.items():
                sk = df[df["k"] == k] if coh is None else df[(df["k"] == k) & (df["cohort"] == coh)]
                for val in sorted(sk["saa"].dropna().unique()):
                    fam["%s|%s|%s" % (name, cname, val)] = stratum(sk[sk["saa"] == val])
        out["families"]["saa"] = fam
    return out


# ---- M-66, M-17
def confirmed_records(order, folds):
    """bridge_gate.py block B, record building, line for line (joint LMM draws from one stream, seed 20261022)."""
    lrng = np.random.default_rng(SEED_LMM)
    recs = {w: [] for w in EV_WINDOWS}
    for f in order:
        fo = folds[f]
        dfo = fo["df"]
        for i, gi in dfo.groupby("i", sort=True):
            per = {w: {} for w in EV_WINDOWS}
            for k in (1, 2):
                gk = gi[gi["k"] == k].sort_values("t")
                if len(gk) < 2 or not np.isfinite(gk["lv"].iloc[0]):
                    continue
                lv = float(gk["lv"].iloc[0])
                qidx = gk["q"].to_numpy()
                tt = gk["t"].to_numpy(float)
                hh = gk["h"].to_numpy(float)
                yo = gk["y"].to_numpy(float)
                co = ev_cond(yo, lv, k)
                ct = ev_cond(np.round(fo["draws"][:, qidx]), lv, k)
                th = fo["lmm"][k]
                bh, Vb = fo["cond"][(i, k)]
                X = np.column_stack([np.ones_like(tt), tt])
                Lc = np.linalg.cholesky(Vb)
                u = (th["beta"] + bh)[None, :] + lrng.standard_normal((M_LMM, 2)) @ Lc.T
                ys = u @ X.T + math.sqrt(th["s2"]) * lrng.standard_normal((M_LMM, len(tt)))
                ys = np.clip(ys, fo["L"][k - 1], fo["U"][k - 1])
                cl = ev_cond(np.round(ys), lv, k)
                for w, hmax in EV_WINDOWS.items():
                    a = np.where(hh[:-1] <= hmax)[0]
                    if a.size == 0:
                        continue
                    per[w][k] = {"obs": bool(np.any(co[a] & co[a + 1])),
                                 "tw": np.any(ct[:, a] & ct[:, a + 1], axis=1),
                                 "lm": np.any(cl[:, a] & cl[:, a + 1], axis=1)}
            coh = str(gi["cohort"].iloc[0])
            for w in EV_WINDOWS:
                if not per[w]:
                    continue
                r = {"i": i, "cohort": coh, "fold": f}
                for k, tag in ((1, "m"), (2, "c")):
                    if k in per[w]:
                        r["ev_" + tag] = float(per[w][k]["obs"])
                        r["ptw_" + tag] = float(per[w][k]["tw"].mean())
                        r["plm_" + tag] = float(per[w][k]["lm"].mean())
                ks = sorted(per[w])
                r["ev_x"] = float(any(per[w][k]["obs"] for k in ks))
                r["ptw_x"] = float(np.mean(np.any(np.vstack([per[w][k]["tw"] for k in ks]), axis=0)))
                r["plm_x"] = float(np.mean(np.any(np.vstack([per[w][k]["lm"] for k in ks]), axis=0)))
                recs[w].append(r)
    return recs


def logit_fit(X, e, w):
    b = np.zeros(X.shape[1])
    for _ in range(100):
        mu = 1 / (1 + np.exp(-(X @ b)))
        H = X.T @ (X * (w * mu * (1 - mu))[:, None]) + 1e-10 * np.eye(X.shape[1])
        try:
            step = np.linalg.solve(H, X.T @ (w * (e - mu)))
        except np.linalg.LinAlgError:
            return np.full(X.shape[1], np.nan)
        b += step
        if not np.all(np.isfinite(b)):
            return np.full(X.shape[1], np.nan)
        if np.max(np.abs(step)) < 1e-10:
            return b
    return np.full(X.shape[1], np.nan)


def spline_calibration(p, e, Wm):
    """Logistic regression of the event on a natural (restricted) cubic spline of logit p, knots at the 10th, 50th and
    90th percentiles of logit p (Harrell; one non-linear term), read at fixed probabilities; bootstrap refits with
    the participant weights, knots held at the full-sample values."""
    lg = lambda v: np.log(np.clip(v, *CLIP) / (1 - np.clip(v, *CLIP)))
    x = lg(p)
    kn = np.percentile(x, [10, 50, 90])
    spline = bool(kn[0] < kn[1] < kn[2])

    def basis(v):
        cols = [np.ones_like(v), v]
        if spline:
            t1, t2, t3 = kn
            pos = lambda z: np.maximum(z, 0.0) ** 3
            hv = (pos(v - t1) - pos(v - t2) * (t3 - t1) / (t3 - t2) + pos(v - t3) * (t2 - t1) / (t3 - t2)) / (t3 - t1) ** 2
            cols.append(hv)
        return np.column_stack(cols)
    X, Xp = basis(x), basis(lg(CAL_POINTS))
    b0 = logit_fit(X, e, np.ones(len(e)))
    est = 1 / (1 + np.exp(-(Xp @ b0)))
    bb = np.array([1 / (1 + np.exp(-(Xp @ logit_fit(X, e, Wm[j])))) for j in range(Wm.shape[0])])
    lo, hi = np.nanquantile(bb, [0.025, 0.975], axis=0)
    p5, p95 = np.percentile(p, [5, 95])
    return {"basis": "restricted cubic spline, 3 knots" if spline else "linear in logit p (knots tied)",
            "points": [{"p": r4(cp), "observed_rate": r4(es), "band": [r4(l), r4(h)],
                        "within_5_95_pct_of_predictions": bool(p5 <= cp <= p95)}
                       for cp, es, l, h in zip(CAL_POINTS, est, lo, hi)],
            "failed_bootstrap_fits": cnt(int(np.isnan(bb[:, 0]).sum()))}


def event_cell(s, pool, pos, tag, with_spline):
    e = s["ev_" + tag].to_numpy(float) if len(s) else np.array([])
    npos, nneg = int(e.sum()), int((1 - e).sum())
    if len(s) < MIN_PART or npos < MIN_PART or nneg < MIN_PART or s["i"].nunique() < MIN_PART:
        return {"n": cnt(len(s)), "events": cnt(npos), "suppressed": True}
    W = pool.W
    pp = s["i"].map(pos).to_numpy()
    Wm = W[:, pp]
    ptw, plm = s["ptw_" + tag].to_numpy(float), s["plm_" + tag].to_numpy(float)
    one = np.ones((1, len(s)))
    ci = lambda est, bs: [r4(est)] + [r4(v) for v in np.nanquantile(bs, [0.025, 0.975])]
    cell = {"n": int(len(s)), "events": npos}
    cn = Wm.sum(1)
    cell["prevalence"] = ci(e.mean(), (Wm @ e) / cn)
    btw, blm = (ptw - e) ** 2, (plm - e) ** 2
    cell["brier_twin"] = ci(btw.mean(), (Wm @ btw) / cn)
    cell["brier_lmm"] = ci(blm.mean(), (Wm @ blm) / cn)
    cell["bss_twin_vs_lmm"] = ci(1 - btw.sum() / blm.sum(), 1 - (Wm @ btw) / np.maximum(Wm @ blm, 1e-12))
    at, al = auc_w(ptw, e, one)[0], auc_w(plm, e, one)[0]
    bt, bl = auc_w(ptw, e, Wm), auc_w(plm, e, Wm)
    cell["auc_twin"], cell["auc_lmm"], cell["auc_diff_twin_minus_lmm"] = ci(at, bt), ci(al, bl), ci(at - al, bt - bl)
    for meth, pv in (("twin", ptw), ("lmm", plm)):
        b0 = recal(pv, e, np.ones(len(e)))
        bb = np.array([recal(pv, e, Wm[j]) for j in range(Wm.shape[0])])
        c = {"mean_p_minus_prevalence": ci(pv.mean() - e.mean(), (Wm @ pv) / cn - (Wm @ e) / cn),
             "recal_intercept": ci(b0[0], bb[:, 0]), "recal_slope": ci(b0[1], bb[:, 1])}
        if with_spline:
            c["smoothed"] = spline_calibration(pv, e, Wm)
        cell["calibration_" + meth] = c
    return cell


def item_events(pool, order, folds, bridge_json=None):
    recs = confirmed_records(order, folds)
    pos = {p: n for n, p in enumerate(pool.parts)}
    out = {"note": "bridge_gate.py block B definitions (fold_events.py defines single-visit events only, no composite):"
                   " motor = UPDRS-III +5 from the last kept value, confirmed at the next held-out visit; cognitive ="
                   " MoCA -2, confirmed; composite = either; windows: first visit of the pair within 1.25 or 2.25"
                   " years of the anchor; twin p from the 400 joint draws; LMM p from joint draws (seed 20261022);"
                   " AUC, Brier, BSS with participant-cluster bootstrap (B = 1,000, seed 20261021); smoothed"
                   " calibration only for the composite", "cells": {}}
    for w in EV_WINDOWS:
        er = pd.DataFrame(recs[w])
        for tag, ename in (("x", "composite"), ("m", "confirmed_motor"), ("c", "confirmed_cognitive")):
            s = er[er["ev_" + tag].notna()] if ("ev_" + tag) in er else er.iloc[0:0]
            s = s[s["cohort"] == PRO]
            out["cells"]["%s|%s|Prodromal" % (ename, w)] = event_cell(s, pool, pos, tag, tag == "x")
    if bridge_json is not None and bridge_json.exists():
        ref = json.loads(bridge_json.read_text()).get("events", {})
        worst, compared, nmis = 0.0, 0, 0
        for w in EV_WINDOWS:
            er = pd.DataFrame(recs[w])
            for tag, ename in (("x", "composite"), ("m", "confirmed_motor"), ("c", "confirmed_cognitive")):
                rk = "%s|%s|all" % (ename, w)
                if rk not in ref or ref[rk].get("suppressed"):
                    continue
                s = er[er["ev_" + tag].notna()]
                mine = event_cell(s, pool, pos, tag, False)
                if mine.get("suppressed"):
                    nmis += 1
                    continue
                nmis += int(mine["n"] != ref[rk]["n"] or mine["events"] != ref[rk]["events"])
                for a, b in (("auc_twin", "auc_twin"), ("auc_lmm", "auc_lmm"), ("brier_twin", "brier_twin"),
                             ("brier_lmm", "brier_lmm"), ("bss_twin_vs_lmm", "bss_twin_vs_lmm")):
                    for j in range(3):
                        x, z = mine[a][j], ref[rk][b][j]
                        worst = max(worst, abs(x - z) if (x is not None and z is not None) else float("inf"))
                compared += 1
        out["regression_vs_bridge_g1_all_subset"] = {"cells_compared": cnt(compared), "n_or_event_mismatches": cnt(nmis),
                                                      "max_abs_diff_point_and_ci": r4(worst) if compared else None,
                                                      "pass": bool(compared and not nmis and worst < 1e-9)}
    return out


# ---- M-48
def item_narrow(pool):
    out = {"note": "targets ranked by twin 95% interval width (ties broken by fold, then target order); narrowest"
                   " ceil(10%) against 1,000 random selections of the same size without replacement, seed 20261132"
                   " (chosen; not specified)", "cells": {}}
    for cname in ("PD", "all"):
        for w in ("all", "2y"):
            s = pick(pool.df, 1, COHORTS[cname], w)
            key = "UPDRS-III|%s|%s" % (cname, w)
            n = len(s)
            m = int(math.ceil(0.10 * n))
            if npart(s) < MIN_PART or m < MIN_PART:
                out["cells"][key] = SUPP
                continue
            order = np.lexsort((s["q"].to_numpy(), s["fold"].to_numpy(), s["tw_w95"].to_numpy(float)))
            sel = s.iloc[order[:m]]
            if npart(sel) < MIN_PART:
                out["cells"][key] = SUPP
                continue
            c95 = s["tw_c95"].to_numpy(float)
            rng = np.random.default_rng(SEED_SEL)
            rc = np.array([c95[rng.choice(n, m, replace=False)].mean() for _ in range(1000)])
            cov = float(sel["tw_c95"].mean())
            cut = float(sel["tw_w95"].max())
            out["cells"][key] = {"n_targets": n, "n_part": npart(s), "n_selected": m, "n_part_selected": npart(sel),
                                 "cov95_narrowest": r4(cov), "cov50_narrowest": r4(sel["tw_c50"].mean()),
                                 "cov95_all": r4(c95.mean()), "random_cov95_mean": r4(rc.mean()),
                                 "random_cov95_2_5_97_5": [r4(x) for x in np.quantile(rc, [0.025, 0.975])],
                                 "share_random_le_narrowest": r4(np.mean(rc <= cov + 1e-12)),
                                 "width95_cutoff": r4(cut), "median_width95_selected": r4(sel["tw_w95"].median()),
                                 "share_targets_tied_at_cutoff": r4(np.mean(s["tw_w95"].to_numpy(float) == cut))}
    return out


# ======================================================================================================== M-09
def thin2000(root, out_csv):
    """thin_fold.py's loop (header, adaptation block of chain 1, header equality, 1,500 draws per chain), keeping draw
    6, 12, ..., 1,500 of each of the eight chains: 250 per chain, 2,000 in all."""
    files = chain_files(root)
    if len(files) != 8:
        raise Stop("fold has %d chains, not 8" % len(files))
    header0 = None
    kept = {}
    first = True
    with open(out_csv, "w") as out:
        for p in files:
            c = chain_id(p)
            header = None
            n = 0
            kept[c] = 0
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
                            raise Stop("header differs between chains")
                        continue
                    if line.startswith("#") or not line.strip():
                        if first and n == 0:
                            out.write(line)
                        continue
                    if (n + 1) % 6 == 0:
                        out.write(line)
                        kept[c] += 1
                    n += 1
            if n != 1500:
                raise Stop("a chain has a draw count other than 1500")
            first = False
    total = sum(kept.values())
    if total != 2000 or set(kept.values()) != {250}:
        raise Stop("thinning kept a total other than 2000")
    return [chain_id(p) for p in files]


def ess_summary(vals):
    v = np.asarray(vals, float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return None
    return {"min": r4(v.min()), "q05": r4(np.quantile(v, 0.05)), "q25": r4(np.quantile(v, 0.25)),
            "median": r4(np.median(v)), "share_below_400": r4(np.mean(v < 400)), "share_below_100": r4(np.mean(v < 100))}


def ess_block(D, n_chains, sel):
    """D (draws, targets) in chain order; per selected target: bulk, tail, quantile 2.5% and 97.5% ESS."""
    res = {"bulk": [], "tail": [], "q025": [], "q975": []}
    per = D.shape[0] // n_chains
    for q in sel:
        x = D[:per * n_chains, q].reshape(n_chains, per)
        res["bulk"].append(ess_bulk(x))
        res["tail"].append(ess_tail(x))
        res["q025"].append(ess_quantile(x, 0.025))
        res["q975"].append(ess_quantile(x, 0.975))
    return res


def item_2000(cfg, folds, ckpt=None):
    out = {"note": "per fold: every 6th draw from draw 6 of each of the 8 stored chains (250 per chain) into scratch,"
                   " the GQ executable with the code-of-record command line (data stan_data_targets.json, random seed"
                   " 20261021), twin 95%/50% coverage and CRPS on all targets beside the stored 400 draws; fair CRPS"
                   " uses pairs i != j; ESS (rank-normalised split-chain bulk, tail, and 2.5%/97.5% quantile ESS,"
                   " Vehtari et al. 2021) across chains for 200 random targets per fold, seed 20261133",
           "folds": {}, "pooled": {}, "ess": {}}
    if not cfg.job and not cfg.mock:
        out["status"] = "UNAVAILABLE: no SLURM_JOB_ID"
        return out
    if not cfg.gq.exists():
        out["status"] = "UNAVAILABLE: GQ executable not found"
        return out
    if not cfg.scratch_root.is_dir():
        out["status"] = "UNAVAILABLE: %s not found on the node" % cfg.scratch_root
        return out
    out["gq_sha256"] = sha_file(cfg.gq)
    srng = np.random.default_rng(SEED_ESS)
    sels = {f: np.sort(srng.choice(folds[f]["n_tgt"], size=min(200, folds[f]["n_tgt"]), replace=False))
            for f in PRIMARY}
    scr = cfg.scratch_root / str(cfg.job or "nojob")
    done = {}
    for f in PRIMARY:
        fo = folds[f]
        t0 = time.time()
        key = "fold_%d" % f
        try:
            files = chain_files(fo["root"])
            if len(files) != 8:
                out["folds"][key] = "UNAVAILABLE: %s chains, not 8" % ("12" if len(files) == 12 else "other than 8")
                continue
            d = scr / ("r1_rescore_fold_%02d" % f)
            d.mkdir(parents=True, exist_ok=True)
            per_line = sum(p.stat().st_size for p in files) / (8 * 1500.0)
            need = 2.4 * 2000 * per_line + 1e9
            free = shutil.disk_usage(d).free
            if free < need:
                out["folds"][key] = "UNAVAILABLE: scratch free %.1f GB, need about %.1f GB" % (free / 1e9, need / 1e9)
                continue
            thin_csv, gq_csv = d / "thin2000.csv", d / "gq2000.csv"
            chain_ids = thin2000(fo["root"], thin_csv)
            cmd = [str(cfg.gq), "generate_quantities", "fitted_params=%s" % thin_csv, "data",
                   "file=%s" % (fo["root"] / "stan_data_targets.json"), "output", "file=%s" % gq_csv, "random",
                   "seed=%d" % SEED_GQ]
            with open(d / "gq_console.txt", "w") as con:
                rc = subprocess.run(cmd, stdout=con, stderr=subprocess.STDOUT, cwd=str(d)).returncode
            if rc != 0:
                out["folds"][key] = "UNAVAILABLE: GQ exit code %s" % ("non-zero" if rc else rc)
                continue
            D = read_gq(gq_csv, fo["n_tgt"])
            if D.shape[0] != 2000 or not np.all(np.isfinite(D)):
                out["folds"][key] = "UNAVAILABLE: GQ output has a draw count other than 2000 or non-finite values"
                continue
            df = fo["df"]
            y = df["y"].to_numpy(float)
            qs = np.quantile(D, [0.025, 0.25, 0.75, 0.975], axis=0)
            df["t2_c95"] = ((qs[0] <= y) & (y <= qs[3])).astype(float)
            df["t2_c50"] = ((qs[1] <= y) & (y <= qs[2])).astype(float)
            df["t2_crps"] = crps_vec(D, y, fair=False)
            df["t2_fcrps"] = crps_vec(D, y, fair=True)
            e2 = ess_block(D, 8, sels[f])
            e4 = ess_block(fo["draws"], 8, sels[f])
            out["ess"][key] = {"draws_2000": {m: ess_summary(v) for m, v in e2.items()},
                               "draws_400": {m: ess_summary(v) for m, v in e4.items()}}
            done[f] = (e2, e4)
            out["folds"][key] = {"status": "done", "chains": "ids %s" % ",".join(str(c) for c in chain_ids),
                                 "seconds": round(time.time() - t0, 1),
                                 "thin_bytes": thin_csv.stat().st_size, "gq_bytes": gq_csv.stat().st_size}
            del D
        except (Stop, SystemExit) as e:
            out["folds"][key] = "UNAVAILABLE: " + sanitize(e)
        except Exception as e:
            out["folds"][key] = "ERROR: %s: %s" % (type(e).__name__, sanitize(e))
        print("M-09 fold", f, out["folds"][key] if isinstance(out["folds"][key], str) else "done",
              round(time.time() - t0, 1), "s", flush=True)
        if ckpt is not None:
            out["status"] = "running; finished so far: " + (",".join("fold_%d" % g for g in sorted(done)) or "none")
            ckpt(out)
    if not done:
        out["status"] = "UNAVAILABLE: no fold completed"
        return out
    sub_pool = Pool("m09", [folds[f]["df"] for f in sorted(done)])   # same participants and seed as the primary
    dfp = sub_pool.df
    dfp["d_c95"] = dfp["t2_c95"] - dfp["tw_c95"]
    dfp["d_c50"] = dfp["t2_c50"] - dfp["tw_c50"]
    dfp["d_fcrps"] = dfp["t2_fcrps"] - dfp["tw_fcrps"]
    for k, name in ENDPOINTS.items():
        s = dfp[dfp["k"] == k]
        out["pooled"][name] = {"n_targets": len(s), "n_part": npart(s),
                               "c95_400": sub_pool.boot(s, "tw_c95"), "c95_2000": sub_pool.boot(s, "t2_c95"),
                               "c50_400": sub_pool.boot(s, "tw_c50"), "c50_2000": sub_pool.boot(s, "t2_c50"),
                               "crps_400": sub_pool.boot(s, "tw_crps"), "crps_2000": sub_pool.boot(s, "t2_crps"),
                               "fair_crps_400": sub_pool.boot(s, "tw_fcrps"), "fair_crps_2000": sub_pool.boot(s, "t2_fcrps"),
                               "diff_c95_2000_minus_400": sub_pool.boot(s, "d_c95"),
                               "diff_c50_2000_minus_400": sub_pool.boot(s, "d_c50"),
                               "diff_fair_crps_2000_minus_400": sub_pool.boot(s, "d_fcrps")}
    allv = {m: np.concatenate([np.asarray(done[f][0][m]) for f in done]) for m in ("bulk", "tail", "q025", "q975")}
    allv4 = {m: np.concatenate([np.asarray(done[f][1][m]) for f in done]) for m in ("bulk", "tail", "q025", "q975")}
    out["ess"]["pooled"] = {"draws_2000": {m: ess_summary(v) for m, v in allv.items()},
                            "draws_400": {m: ess_summary(v) for m, v in allv4.items()}}
    out["folds_done"] = ",".join("fold_%d" % f for f in sorted(done))
    out["status"] = "done"
    return out


# ======================================================================================================== M-46
def stream_cols(path, names, every):
    vals, n, idx, mx = [], 0, None, None
    with open(path, "rb") as f:
        for line in f:
            if line.startswith(b"#") or not line.strip():
                continue
            if idx is None:
                head = line.rstrip(b"\r\n").split(b",")
                pos = {h.decode(): j for j, h in enumerate(head)}
                miss = [c for c in names if c not in pos]
                if miss:
                    raise Stop("columns not in the chain header: " + ",".join(miss))
                idx = [pos[c] for c in names]
                mx = max(idx)
                continue
            if n % every == 0:
                parts = line.split(b",", mx + 1)
                vals.append([float(parts[j]) for j in idx])
            n += 1
    return np.asarray(vals, float), n


def find_fullfit(cfg):
    if cfg.fullfit_dir and Path(cfg.fullfit_dir).is_dir():
        return Path(cfg.fullfit_dir), "given" if cfg.fullfit_dir != str(cfg.repo / FULLFIT_REL) else "default"
    skip = {"miniconda3", "symphony_holdout", "r1_rescore", ".git", ".cache", ".conda", "envs", "pkgs", "node_modules",
            ".local"}
    groups, seen = {}, 0
    stack = [(cfg.home, 0)]
    while stack and seen < 300000:
        d, depth = stack.pop()
        try:
            with os.scandir(d) as it:
                for e in it:
                    seen += 1
                    try:
                        if e.is_dir(follow_symlinks=False):
                            if depth < 5 and e.name not in skip:
                                stack.append((Path(e.path), depth + 1))
                        elif e.name.endswith(".csv") and e.stat(follow_symlinks=False).st_size >= cfg.fullfit_min_bytes:
                            groups.setdefault(str(Path(e.path).parent), []).append(Path(e.path))
                    except OSError:
                        continue
        except OSError:
            continue
    cands = []
    for d, fl in groups.items():
        ids = sorted(chain_id(p) for p in fl)
        if ids == [1, 2, 3, 4]:
            cands.append(Path(d))
    good = []
    for d in cands:
        try:
            p = sorted(d.glob("*.csv"), key=chain_id)[0]
            with open(p, "rb") as f:
                for line in f:
                    if not line.startswith(b"#") and line.strip():
                        head = set(h.decode() for h in line.rstrip(b"\r\n").split(b","))
                        break
            if all(c in head for c in FULL_COLS):
                good.append(d)
        except Exception:
            continue
    if len(good) == 1:
        return good[0], "discovered"
    raise Unavail("whole-cohort chain directory not named in the code of record; discovery under the home folder"
                  " found %s candidate directories (four chain CSVs of at least 5e9 bytes with the needed columns): %s" % (
                   "no" if not good else "several", "; ".join(str(g) for g in good[:10])))


def item_corr(cfg):
    out = {"note": "Pearson correlations over every 10th draw (draw index 0, 10, 20, ... of each chain), four chains"
                   " pooled; columns by header index; per-chain means and sds for a between-chain check; default"
                   " directory symphony_v2/results/03_inference/_real_fits/fold_01/chains (FULLFIT_DIR overrides;"
                   " discovery only if the directory is absent)"}
    try:
        d, how = find_fullfit(cfg)
        files = sorted([p for p in d.glob("*.csv") if chain_id(p) in (1, 2, 3, 4)], key=chain_id)
        if [chain_id(p) for p in files] != [1, 2, 3, 4]:
            raise Stop("expected chain ids 1-4 in " + str(d))
        t0 = time.time()
        per, per_n = [], []
        for p in files:
            v, n = stream_cols(p, FULL_COLS, 10)
            per.append(v)
            per_n.append(n)
            print("M-46 chain streamed", round(time.time() - t0, 1), "s", flush=True)
        X = np.vstack(per)
        C = np.corrcoef(X, rowvar=False)
        out["draws_per_chain_equal_record_15033"] = all(n == FULLFIT_EXPECT_DRAWS for n in per_n)
        out.update(status="done", directory=str(d), located=how, columns=FULL_COLS,
                   draws_per_chain=",".join(str(n) for n in per_n), kept_per_chain=",".join(str(len(v)) for v in per),
                   bytes_streamed=int(sum(p.stat().st_size for p in files)), seconds=round(time.time() - t0, 1),
                   correlation=[[r4(x) for x in row] for row in C],
                   chain_means={c: [r4(v[:, j].mean()) for v in per] for j, c in enumerate(FULL_COLS)},
                   chain_sds={c: [r4(v[:, j].std(ddof=1)) for v in per] for j, c in enumerate(FULL_COLS)})
        off = np.abs(C - np.eye(len(FULL_COLS)))
        a, b = np.unravel_index(np.nanargmax(off), off.shape)
        out["max_abs_offdiag"] = {"pair": "%s ~ %s" % (FULL_COLS[a], FULL_COLS[b]), "r": r4(C[a, b])}
    except Unavail as e:
        out["status"] = "UNAVAILABLE: " + str(e)
    except (Stop, SystemExit) as e:
        out["status"] = "UNAVAILABLE: " + sanitize(e)
    except Exception as e:
        out["status"] = "ERROR: %s: %s" % (type(e).__name__, sanitize(e))
    return out


# ======================================================================================================== M-07, M-37
def ks_2samp(a, b):
    a, b = np.sort(np.asarray(a, float)), np.sort(np.asarray(b, float))
    try:
        from scipy.stats import ks_2samp as k2
        r = k2(a, b)
        return float(r.statistic), float(r.pvalue), "scipy exact/auto"
    except Exception:
        allv = np.concatenate([a, b])
        d = float(np.max(np.abs(np.searchsorted(a, allv, "right") / a.size - np.searchsorted(b, allv, "right") / b.size)))
        ne = a.size * b.size / (a.size + b.size)
        lam = (math.sqrt(ne) + 0.12 + 0.11 / math.sqrt(ne)) * d
        p = 2 * sum((-1) ** (j - 1) * math.exp(-2 * j * j * lam * lam) for j in range(1, 101))
        return d, float(min(max(p, 0.0), 1.0)), "asymptotic"


def norm_name(n):
    m = re.match(r"^([A-Za-z_]+?)[\[._](\d+)\]?\Z", str(n))
    return "%s[%s]" % (m.group(1), m.group(2)) if m else str(n)


def flat_params(d):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            if isinstance(v, (list, tuple)):
                for j, x in enumerate(v):
                    if isinstance(x, (int, float)):
                        out["%s[%d]" % (k, j + 1)] = float(x)
            elif isinstance(v, (int, float)) and not isinstance(v, bool):
                out[norm_name(k)] = float(v)
    return out


def find_key(r, names):
    for n in names:
        if n in r:
            return r[n]
    for v in r.values():
        if isinstance(v, dict):
            for n in names:
                if n in v:
                    return v[n]
    return None


REC_EXT = (".json", ".jsonl", ".csv", ".tsv", ".npz", ".npy", ".pkl", ".pickle", ".rds", ".txt", ".log", ".parquet")


def list_tree(root, max_files=200000, max_depth=6):
    files, seen = [], 0
    stack = [(Path(root), 0)]
    while stack and seen < max_files:
        d, depth = stack.pop()
        try:
            with os.scandir(d) as it:
                for e in it:
                    seen += 1
                    try:
                        if e.is_dir(follow_symlinks=False):
                            if depth < max_depth:
                                stack.append((Path(e.path), depth + 1))
                        elif e.is_file(follow_symlinks=False):
                            files.append(Path(e.path))
                    except OSError:
                        continue
        except OSError:
            continue
    return sorted(files), seen >= max_files


def describe_value(v):
    if isinstance(v, dict):
        return "dict(%s keys)" % ("many" if len(v) >= 10 else "few" if v else "no")
    if isinstance(v, list):
        return "list(%s)" % ("many" if len(v) >= 10 else "few" if v else "empty")
    return type(v).__name__


def record_format(fp):
    """Top-level structure of one record file, for learning the format. Names and types only, no values."""
    ext = fp.suffix.lower()
    out = {"extension": ext, "bytes": fp.stat().st_size}
    if ext == ".json":
        r = json.loads(fp.read_text())
        if isinstance(r, dict):
            out["top_level_keys"] = [str(k) for k in list(r)[:150]]
            out["top_level_types"] = {str(k): describe_value(v) for k, v in list(r.items())[:150]}
            out["second_level_keys"] = {str(k): [str(x) for x in list(v)[:60]] for k, v in list(r.items())[:40]
                                        if isinstance(v, dict)}
        else:
            out["top_level_type"] = describe_value(r)
    elif ext in (".jsonl",):
        with open(fp) as f:
            r = json.loads(f.readline())
        out["first_line_keys"] = [str(k) for k in list(r)[:150]] if isinstance(r, dict) else describe_value(r)
    elif ext in (".csv", ".tsv"):
        with open(fp) as f:
            head = next((l for l in f if not l.startswith("#") and l.strip()), "")
        out["header_columns"] = head.rstrip("\n").split("\t" if ext == ".tsv" else ",")[:150]
    elif ext == ".npz":
        with np.load(fp, allow_pickle=False) as z:
            out["arrays"] = {k: list(z[k].shape) for k in list(z.files)[:60]}
    else:
        out["note"] = "format not parsed"
    return out


def sbc_campaign(root):
    """List the record files of one campaign, describe one record, then analyse JSON records if the fields exist."""
    out = {"directory": str(root)}
    if not root.is_dir():
        out["status"] = "UNAVAILABLE: directory not found"
        return out
    files, capped = list_tree(root)
    out["files_total"] = cnt(len(files))
    out["listing_capped_at_200000_entries"] = capped
    ext = {}
    for p in files:
        ext[p.suffix.lower() or "(none)"] = ext.get(p.suffix.lower() or "(none)", 0) + 1
    out["files_by_extension"] = {k: cnt(v) for k, v in sorted(ext.items())}
    out["example_relative_paths"] = [str(p.relative_to(root)) for p in files[:12]]
    recs = [p for p in files if p.suffix.lower() in REC_EXT and p.suffix.lower() not in (".txt", ".log")]
    pref = [p for p in recs if "record" in p.name.lower()] or [p for p in recs if p.suffix.lower() == ".json"] or recs
    if pref:
        try:
            out["example_record"] = {"relative_path": str(pref[0].relative_to(root)), **record_format(pref[0])}
        except Exception as e:
            out["example_record"] = {"relative_path": str(pref[0].relative_to(root)),
                                     "error": "%s: %s" % (type(e).__name__, sanitize(e))}
    js = [p for p in files if p.suffix.lower() == ".json"][:50000]
    rows, bad, big = [], 0, 0
    truth_keys = ("theta_true", "true_values", "truth", "true", "theta")
    adm_keys = ("admissible", "is_admissible", "admissible_replicate")
    sd_keys = ("posterior_sd", "post_sd", "sd_post", "posterior_sds")
    for fp in js:
        try:
            if fp.stat().st_size > 50e6:
                big += 1
                continue
            r = json.loads(fp.read_text())
        except Exception:
            bad += 1
            continue
        if not isinstance(r, dict):
            continue
        tr, ad = find_key(r, truth_keys), find_key(r, adm_keys)
        if tr is None or ad is None:
            continue
        rows.append((truthy3(ad), flat_params(tr), flat_params(find_key(r, sd_keys) or {})))
    out.update(json_files_read=cnt(len(js) - bad - big), json_unparsed=cnt(bad), json_over_50mb_skipped=cnt(big),
               records_with_truth_and_admissibility=cnt(len(rows)))
    if not rows:
        out["status"] = ("UNAVAILABLE: no JSON record carries both a truth field (%s) and an admissibility flag (%s);"
                         " see example_record for the format" % (", ".join(truth_keys), ", ".join(adm_keys)))
        return out
    adm = [t for a, t, _ in rows if a is True]
    ina = [t for a, t, _ in rows if a is False]
    out["n_admissible"], out["n_inadmissible"] = cnt(len(adm)), cnt(len(ina))
    ks = {}
    for base in ("sigma_xi", "sigma_r", "b"):
        for j in (1, 2, 3):
            pn = "%s[%d]" % (base, j)
            a = [t[pn] for t in adm if pn in t]
            b = [t[pn] for t in ina if pn in t]
            if len(a) < MIN_PART or len(b) < MIN_PART:
                ks[pn] = {"suppressed": True, "reason": "fewer than 10 replicates in a group"}
                continue
            d, pv, how = ks_2samp(b, a)
            ks[pn] = {"D": r4(d), "p": r4(pv), "method": how, "median_truth_inadmissible": r4(np.median(b)),
                      "median_truth_admissible": r4(np.median(a))}
    out["ks_truth_inadmissible_vs_admissible"] = ks
    con = {}
    for pn in sorted(set().union(*[set(t) for _, t, _ in rows])):
        tr_all = [t[pn] for _, t, _ in rows if pn in t]
        sds = [s_[pn] for a, t, s_ in rows if a is True and pn in s_ and pn in t]
        if len(tr_all) < MIN_PART or len(sds) < MIN_PART:
            continue
        pv = float(np.var(tr_all, ddof=1))
        con[pn] = {"contraction_admissible": r4(1 - np.mean(np.square(sds)) / pv) if pv > 0 else None,
                   "n_replicates": cnt(len(sds))}
    out["contraction"] = con if con else "UNAVAILABLE: no posterior SD field (%s) in the records" % ", ".join(sd_keys)
    out["status"] = "done"
    return out


def item_sbc(cfg):
    out = {"note": "read only. Per campaign: the record files are listed (counts by extension, example paths) and the"
                   " top-level structure of one record is reported (names and types only), so the format is known even"
                   " when the analysis is UNAVAILABLE. Analysis, if JSON records carry the fields: two-sample KS of the"
                   " sigma_xi, sigma_r and b truths, inadmissible vs admissible; contraction = 1 - mean posterior"
                   " variance / prior variance, the prior variance estimated by the variance of the truths over all"
                   " replicates (prior-regime truths are prior draws; for the posterior regime this is labelled only)",
           "campaigns": {}}
    for name, root in cfg.sbc_dirs.items():
        tc = time.time()
        try:
            out["campaigns"][name] = sbc_campaign(root)
        except Exception as e:
            out["campaigns"][name] = {"directory": str(root), "status": "ERROR: %s: %s" % (type(e).__name__, sanitize(e))}
        print("M-07 campaign", name, out["campaigns"][name].get("status", "listed"), "%.1f s" % (time.time() - tc),
              flush=True)
    st = [c.get("status", "") for c in out["campaigns"].values()]
    out["status"] = "done" if any(x == "done" for x in st) else (
        "UNAVAILABLE: no campaign record carries truth and admissibility fields (formats listed per campaign)")
    return out


# ======================================================================================================== gate
def item_gate(cfg, pool, ref_path):
    """Pooled twin coverage and CRPS of folds 1, 3, 4 against pooled_scores.json, after the stored 4-decimal rounding."""
    if ref_path is not None:
        rj = json.loads(Path(ref_path).read_text())["cells"]
        ref = {name: {"n_all": rj[name + "|all"]["n_all"], "n_common": rj[name + "|all"]["n_common"],
                      "twin": {m: rj[name + "|all"]["twin"][m][0] for m in ("c95", "c50", "crps")},
                      "twin_all": {m: rj[name + "|all"]["twin_all"][m][0] for m in ("c95", "c50", "crps")}}
               for name in ENDPOINTS.values()}
        src = "file " + str(ref_path)
    else:
        ref, src = REF, "embedded evidence copy of cv_pooled/pooled_scores.json"
    rows, worst, ok = [], 0.0, True
    for k, name in ENDPOINTS.items():
        sub = pool.df[pool.df["k"] == k]
        com = sub[sub["locf"] == 1.0]
        for part, frame in (("twin", com), ("twin_all", sub)):
            for m in ("c95", "c50", "crps"):
                est, _ = pool.raw(frame, "tw_" + m)
                mine, stored = round(float(est), 4), ref[name][part][m]
                d = abs(mine - stored)
                worst = max(worst, d)
                good = d <= 1e-9
                ok &= good
                rows.append({"cell": "%s|all" % name, "set": part, "metric": m, "recomputed": mine,
                             "recomputed_unrounded": float(est), "stored": stored, "pass": good})
        for nm, v in (("n_all", len(sub)), ("n_common", len(com))):
            good = v == ref[name][nm]
            ok &= good
            rows.append({"cell": "%s|all" % name, "set": "count", "metric": nm, "recomputed": v,
                         "stored": ref[name][nm], "pass": good})
    return {"reference": src, "tolerance": "1e-9 after rounding to 4 decimals (the stored values carry 4)",
            "max_abs_diff": worst, "pass": bool(ok), "rows": rows}


def gate_file_vs_embedded(cfg):
    p = cfg.hold / "cv_pooled" / "pooled_scores.json"
    if not p.exists():
        return {"cluster_file": "not found"}
    rj = json.loads(p.read_text())["cells"]
    worst = 0.0
    for name in ENDPOINTS.values():
        for part in ("twin", "twin_all"):
            for m in ("c95", "c50", "crps"):
                worst = max(worst, abs(rj[name + "|all"][part][m][0] - REF[name][part][m]))
    return {"cluster_file_sha256": sha_file(p), "max_abs_diff_vs_embedded": worst, "equal": worst <= 1e-12}


def pool_vs_file(pool, path):
    """Exploratory check: the five-fold pool against cv_pooled_sens/pooled_scores.json, if present."""
    if path is None or not path.exists():
        return "not found"
    rj = json.loads(path.read_text())["cells"]
    worst = 0.0
    for k, name in ENDPOINTS.items():
        sub = pool.df[pool.df["k"] == k]
        com = sub[sub["locf"] == 1.0]
        for part, frame in (("twin", com), ("twin_all", sub)):
            for m in ("c95", "c50", "crps"):
                worst = max(worst, abs(round(float(pool.raw(frame, "tw_" + m)[0]), 4) - rj[name + "|all"][part][m][0]))
    return {"max_abs_diff": worst, "pass": worst <= 1e-9}


# ======================================================================================================== summary
def summary_text(doc):
    """Short text summary built only from the checked JSON. Free text has its digits masked; numbers are decimals."""
    T = lambda x: re.sub(r"\d", "#", str(x))

    def F(x, spec="%.3f"):
        try:
            return spec % x if x is not None and np.isfinite(x) else "n/a"
        except TypeError:
            return "n/a"

    def g0(c, key):
        v = c.get(key) if isinstance(c, dict) else None
        return v[0] if isinstance(v, list) and v else None
    L = ["R1 RESCORE " + T(doc.get("label", "")), "status: " + T(doc.get("status")),
         "job: %s | seconds %s" % (doc.get("job_id"), F(doc.get("seconds"), "%.1f"))]
    g = doc.get("gate")
    if isinstance(g, dict):
        L.append("GATE %s (max abs diff %s; reference %s)" % ("PASS" if g.get("pass") else "FAIL",
                                                              F(g.get("max_abs_diff"), "%.2e"), T(g.get("reference"))))
    reg = doc.get("regression")
    if isinstance(reg, dict):
        for f, r in sorted(reg.items()):
            if isinstance(r, dict):
                L.append("REGRESSION %s target_scores match %s | LMM max abs %s" % (
                    f, r.get("target_scores_match"), F(r.get("lmm_vs_scores_json_max_abs"), "%.2e")))
    for pname, p in doc.get("pools", {}).items():
        if not isinstance(p, dict) or "unavailable" in p:
            L.append("POOL %s %s" % (pname, T(p.get("unavailable") if isinstance(p, dict) else p)))
            continue
        L.append("POOL %s (%s)" % (pname, T(p.get("label", ""))))
        w = p.get("M-42_widths", {}).get("cells", {}) if isinstance(p.get("M-42_widths"), dict) else {}
        for name in ENDPOINTS.values():
            c = w.get("%s|all|all" % name, {})
            tw, lo, lm = c.get("twin_common", {}), c.get("locf", {}), c.get("lmm_common", {})
            L.append("  M-42 %-9s mean w95 twin %s locf %s lmm %s | IS05 twin %s locf %s lmm %s" % (
                name, F(g0(tw, "w95_mean"), "%.2f"), F(g0(lo, "w95_mean"), "%.2f"), F(g0(lm, "w95_mean"), "%.2f"),
                F(g0(tw, "is05_mean"), "%.2f"), F(g0(lo, "is05_mean"), "%.2f"), F(g0(lm, "is05_mean"), "%.2f")))
        dd = p.get("M-31_M-35_discrete")
        if isinstance(dd, dict):
            for fc in ("twin", "lmm"):
                c = dd.get("prodromal_updrs3", {}).get("all", {}).get(fc, {})
                L.append("  M-31 Prodromal UPDRS-III %-4s cov95 continuous %s | rounded interval %s | randomised PIT %s"
                         % (fc, F(g0(c, "c95_continuous")), F(g0(c, "c95_rounded_interval")),
                            F(g0(c, "c95_randomised_pit"))))
        rel = p.get("M-21_release", {}).get("pooled", {}) if isinstance(p.get("M-21_release"), dict) else {}
        for fc in ("twin", "lmm", "locf"):
            parts = []
            for name in ENDPOINTS.values():
                for cname in ("PD", "Prodromal"):
                    c = rel.get("%s|%s|%s|all" % (fc, name, cname), {})
                    parts.append("%s/%s %s" % (name, "PD" if cname == "PD" else "Pro", c.get("verdict", "n/a")))
            L.append("  M-21 %-5s %s" % (fc, "; ".join(parts)))
        lofo = p.get("M-21_release", {}).get("leave_one_fold_out", {}) if isinstance(p.get("M-21_release"), dict) else {}
        for sk, d in sorted(lofo.get("summary", {}).items()):
            if sk.endswith("|all") and sk.split("|")[0] in ("twin", "lmm", "locf"):
                L.append("  M-21 LOFO %-5s " % sk.split("|")[0] + "; ".join(
                    "%s share %s realised cov95 %s" % (v, F(x.get("share_of_class_folds")),
                                                       F(x.get("realised_cov95_target_weighted")))
                    for v, x in sorted(d.items())))
        pw = p.get("M-49_participant_weighted", {}).get("cells", {}) if isinstance(p.get("M-49_participant_weighted"), dict) else {}
        for name in ENDPOINTS.values():
            c = pw.get("%s|all|all" % name, {}).get("twin", {})
            L.append("  M-49 %-9s twin cov95 target-weighted %s participant-weighted %s" % (
                name, F(g0(c, "c95_target_weighted")), F(g0(c, "c95_participant_weighted"))))
        evd = p.get("M-66_M-17_events")
        if isinstance(evd, dict):
            for w in ("2y", "1y"):
                ev = evd.get("cells", {}).get("composite|%s|Prodromal" % w, {})
                if "auc_twin" in ev:
                    L.append("  M-66 composite %s Prodromal AUC twin %s lmm %s | BSS twin vs lmm %s" % (
                        w, F(ev["auc_twin"][0]), F(ev["auc_lmm"][0]), F(ev["bss_twin_vs_lmm"][0], "%+.3f")))
                else:
                    L.append("  M-66 composite %s Prodromal suppressed (fewer than ten)" % w)
            rb = evd.get("regression_vs_bridge_g1_all_subset")
            if isinstance(rb, dict):
                L.append("  M-66 regression vs bridge_g1.json: pass %s" % rb.get("pass"))
        nd = p.get("M-48_narrowest_PD")
        nr = nd.get("cells", {}).get("UPDRS-III|PD|all", {}) if isinstance(nd, dict) else {}
        if "cov95_narrowest" in nr:
            L.append("  M-48 PD UPDRS-III narrowest tenth cov95 %s vs random %s [%s, %s]" % (
                F(nr["cov95_narrowest"]), F(nr["random_cov95_mean"]), F(nr["random_cov95_2_5_97_5"][0]),
                F(nr["random_cov95_2_5_97_5"][1])))
        for item in ("M-42_widths", "M-31_M-35_discrete", "M-36_M-06_pit_histograms", "M-21_release",
                     "M-49_participant_weighted", "M-26_M-53_M-13_strata", "M-66_M-17_events", "M-48_narrowest_PD"):
            if isinstance(p.get(item), str):
                L.append("  %s %s" % (item, T(p[item])))
    m7 = doc.get("M-07_M-37_sbc")
    if m7 is not None:
        L.append("M-07 status: %s" % T(m7.get("status") if isinstance(m7, dict) else m7)[:220])
        if isinstance(m7, dict):
            for cn, c in sorted(m7.get("campaigns", {}).items()):
                ex = c.get("example_record", {}) if isinstance(c, dict) else {}
                L.append("  %s: %s | files %s | example record keys: %s" % (
                    cn, T(c.get("status", "listed"))[:90], T(c.get("files_total")),
                    T(",".join(ex.get("top_level_keys", ex.get("header_columns", [])))[:200])))
    m46 = doc.get("M-46_posterior_correlations")
    if m46 is not None:
        L.append("M-46 status: %s" % T(m46.get("status") if isinstance(m46, dict) else m46)[:220])
        if isinstance(m46, dict) and m46.get("max_abs_offdiag"):
            L.append("  largest |r| %s %s" % (T(m46["max_abs_offdiag"]["pair"]), F(m46["max_abs_offdiag"]["r"])))
    m9 = doc.get("M-09_2000_draws")
    if m9 is not None:
        L.append("M-09 status: %s" % T(m9.get("status") if isinstance(m9, dict) else m9)[:220])
        if isinstance(m9, dict):
            for fk, st in sorted(m9.get("folds", {}).items()):
                L.append("  %s %s" % (fk, T(st.get("status") if isinstance(st, dict) else st)[:160]))
            for name, c in m9.get("pooled", {}).items():
                L.append("  %-9s cov95 400 %s vs 2000 %s | cov50 %s vs %s | fair CRPS %s vs %s" % (
                    name, F(g0(c, "c95_400")), F(g0(c, "c95_2000")), F(g0(c, "c50_400")), F(g0(c, "c50_2000")),
                    F(g0(c, "fair_crps_400")), F(g0(c, "fair_crps_2000"))))
            e = m9.get("ess", {}).get("pooled", {})
            for ndw in ("draws_400", "draws_2000"):
                q = e.get(ndw) or {}
                if q.get("bulk") and q.get("q025") and q.get("q975"):
                    L.append("  ESS %s median bulk %s q025 %s q975 %s | min q025 %s q975 %s" % (
                        ndw, F(q["bulk"]["median"], "%.1f"), F(q["q025"]["median"], "%.1f"),
                        F(q["q975"]["median"], "%.1f"), F(q["q025"]["min"], "%.1f"), F(q["q975"]["min"], "%.1f")))
    return "\n".join(L) + "\n"


# ======================================================================================================== main
def item_state(res):
    if isinstance(res, str):
        return res.split(":")[0]
    if isinstance(res, dict) and isinstance(res.get("status"), str):
        return res["status"].split(":")[0]
    return "done"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock-root", default=None, help="test only: run against a mock tree")
    ap.add_argument("--gate-ref", default=None, help="test only: pooled_scores.json to gate against")
    ap.add_argument("--fullfit-dir", default=None, help="directory of the four whole-cohort chain CSVs")
    ap.add_argument("--items", default="all", help="all, or a comma list of core,M-07,M-09,M-46")
    ap.add_argument("--summarise-only", action="store_true",
                    help="after a stop: rebuild rescore_out.json and the summary from out/item__*.json; reads no data")
    args = ap.parse_args()
    cfg = make_cfg(args)
    t0 = time.time()
    if args.summarise_only:
        wr = Writer(cfg.out, move_old=False)
        prev = wr.dir / "rescore_out.json"
        meta = json.loads(prev.read_text()) if prev.exists() else {}
        for k in [k for k in meta if k in ("pools", "item_files", "item_files_unreadable", "privacy_withheld")
                  or k.startswith("M-")]:
            meta.pop(k)
        meta["status"] = "SUMMARISED from item files; last job status: %s" % meta.get("status", "unknown")
        wr.doc.update(meta)
        wr.write()
        return 0
    if not cfg.mock and not cfg.job:
        print("STOP run through sbatch (no SLURM_JOB_ID); nothing written", flush=True)
        return 2
    wr = Writer(cfg.out)
    doc = wr.doc
    doc.update(label=LABEL, status="running", job_id=cfg.job or "none", mock=cfg.mock,
               started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               python=sys.version.split()[0], numpy=np.__version__, pandas=pd.__version__,
               script_sha256=sha_file(Path(__file__).resolve()),
               item_order="M-42 M-31/35 M-36/06 M-21 M-49 M-26/53/13 M-66/17 M-48 (primary, then five-fold), then M-07/37,"
                          " then M-09, then M-46",
               seeds={"bootstrap": SEED_BOOT, "lmm": SEED_LMM, "pit": SEED_PIT, "narrowest_random": SEED_SEL,
                      "ess_targets": SEED_ESS, "gq": SEED_GQ})

    def fail(msg, code=2):
        doc["status"] = "STOP: " + msg
        doc["seconds"] = round(time.time() - t0, 1)
        try:
            wr.write()
        except Stop as e:
            print("STOP", e, flush=True)
        print("STOP", msg, flush=True)
        return code

    def run_item(name, fn):
        """Run one item, write its own file at once, log one status line with elapsed seconds."""
        ti = time.time()
        try:
            res = fn()
        except (Stop, SystemExit) as e:
            res = "UNAVAILABLE: " + sanitize(e)
        except Exception as e:
            res = "ERROR: %s: %s" % (type(e).__name__, sanitize(e))
        try:
            wr.write_item(name, res)
        except Stop as e:
            wr.write_item(name, "WITHHELD: " + sanitize(e))
        doc["status"] = "running; last item finished: " + name
        wr.write()
        print("ITEM_STATUS %s %s %.1f s" % (name, item_state(res), time.time() - ti), flush=True)
        return res

    try:
        doc["inputs_optional_present"] = preflight(cfg)
        ctx = load_context(cfg)
        doc["paths_module"] = ctx.paths_note
        doc["code_of_record"] = verbatim_check(cfg)
        if not cfg.mock:
            doc["gate_cluster_file"] = gate_file_vs_embedded(cfg)
            if doc["gate_cluster_file"].get("equal") is False:
                return fail("cluster cv_pooled/pooled_scores.json differs from the embedded evidence values")
        folds, notes_load = {}, {}
        for f in PRIMARY:
            tl = time.time()
            fo = load_fold(f, cfg, ctx, "score")
            if not fo["converged"]:
                return fail("primary fold_%d is not converged in fit_record_cv.json" % f)
            folds[f] = fo
            print("LOAD_STATUS fold_%d done %.1f s" % (f, time.time() - tl), flush=True)
        for f in EXPLORATORY:
            tl = time.time()
            root = cfg.hold / ("fold_%02d_ho" % f)
            sd = "score_sens" if (root / "score_sens").exists() else "score"
            try:
                if not (root / sd / "gq_ho.csv").exists():
                    raise Stop("no stored draws")
                folds[f] = load_fold(f, cfg, ctx, sd)
            except (Stop, SystemExit) as e:
                notes_load["fold_%d" % f] = "UNAVAILABLE: " + sanitize(e)
            print("LOAD_STATUS fold_%d %s %.1f s" % (f, "done" if f in folds else "UNAVAILABLE", time.time() - tl),
                  flush=True)
        doc["regression"] = {"fold_%d" % f: fo["reg"] for f, fo in folds.items()}
        for f in PRIMARY:
            if folds[f]["reg"].get("target_scores_match") is False:
                return fail("fold_%d: recomputed per-target scores differ from target_scores.csv" % f)
        rng = np.random.default_rng(SEED_PIT)
        for f in PRIMARY + EXPLORATORY:
            if f in folds:
                folds[f]["df"]["V"] = rng.uniform(size=len(folds[f]["df"]))
                add_pit(folds[f]["df"])
        lab, vis, snotes = strata_tables(cfg, ctx)
        for fo in folds.values():
            attach_strata(fo, lab, vis)
        primary = Pool("primary", [folds[f]["df"] for f in PRIMARY])
        gate = item_gate(cfg, primary, cfg.gate_ref)
        doc["gate"] = gate
        print("GATE", "PASS" if gate["pass"] else "FAIL", "max abs diff", gate["max_abs_diff"], flush=True)
        if not gate["pass"]:
            return fail("reproduction gate failed (see gate rows)")
        doc["status"] = "gate passed; running"
        wr.write()
        pools = {"primary_folds_1_3_4": primary}
        if all(f in folds for f in EXPLORATORY):
            if any(folds[f]["reg"].get("target_scores_match") is False for f in EXPLORATORY):
                wr.write_item("pool__exploratory_five_fold__meta",
                              {"unavailable": "UNAVAILABLE: per-target scores differ from score_sens"})
            else:
                pools["exploratory_five_fold"] = Pool("five", [folds[f]["df"] for f in PRIMARY + EXPLORATORY])
        else:
            wr.write_item("pool__exploratory_five_fold__meta", {"unavailable": "UNAVAILABLE: " + json.dumps(notes_load)})
        # items 1-8 (cheap), primary pool first
        if want(cfg, "core"):
            for pname, pool in pools.items():
                order = PRIMARY if pname.startswith("primary") else PRIMARY + EXPLORATORY
                meta = {"label": "PRIMARY, fold_1 fold_3 fold_4 (converged)" if pname.startswith("primary") else
                        "EXPLORATORY, all five folds; fold_2 and fold_5 did not meet C2 (D-bf sensitivity draws)",
                        "folds": ",".join("fold_%d" % f for f in order), "n_targets": len(pool.df),
                        "n_participants": pool.P}
                if not pname.startswith("primary"):
                    meta["check_vs_cv_pooled_sens"] = pool_vs_file(pool, cfg.hold / "cv_pooled_sens" / "pooled_scores.json")
                    meta["fold_sources"] = {"fold_%d" % f: folds[f]["sdir"].name for f in order}
                wr.write_item("pool__%s__meta" % pname, meta)
                for item, fn in (("M-42_widths", lambda: item_widths(pool)),
                                 ("M-31_M-35_discrete", lambda: item_discrete(pool)),
                                 ("M-36_M-06_pit_histograms", lambda: item_pit_hist(pool)),
                                 ("M-21_release", lambda: item_release(pool, {f: folds[f]["df"] for f in PRIMARY}
                                                                       if pname.startswith("primary") else None)),
                                 ("M-49_participant_weighted", lambda: item_pweight(pool)),
                                 ("M-26_M-53_M-13_strata", lambda: item_strata(pool, snotes)),
                                 ("M-66_M-17_events", lambda: item_events(
                                     pool, order, folds, cfg.hold / "bridge_g1" / "bridge_g1.json"
                                     if pname.startswith("primary") else None)),
                                 ("M-48_narrowest_PD", lambda: item_narrow(pool))):
                    run_item("pool__%s__%s" % (pname, item), fn)
        # item 11, then item 9, then item 10
        if want(cfg, "M-07"):
            run_item("M-07_M-37_sbc", lambda: item_sbc(cfg))
        if want(cfg, "M-09"):
            run_item("M-09_2000_draws", lambda: item_2000(cfg, folds, lambda part: (wr.write_item("M-09_2000_draws", part), wr.write())))
        if want(cfg, "M-46"):
            run_item("M-46_posterior_correlations", lambda: item_corr(cfg))
        doc["status"] = "COMPLETE"
        doc["seconds"] = round(time.time() - t0, 1)
        wr.write()
        print("COMPLETE seconds", doc["seconds"], flush=True)
        return 0
    except Stop as e:
        return fail(str(e))
    except SystemExit as e:
        if isinstance(e.code, str):
            return fail(e.code)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
