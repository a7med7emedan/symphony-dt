"""Quantile recalibration of forecasts on an external cohort, with scores before and after.

Method. The participants of the cohort, never their targets, are split into a calibration subset and an
evaluation subset. On the calibration subset each observation gets a probability integral transform (PIT)
value under its forecast. Ties at a scale floor or ceiling are randomised, so point masses are handled.
The empirical quantile function of these PIT values is the recalibration map, as in the quantile
recalibration of Kuleshov, Fenner and Ermon (2018). A recalibrated forecast takes the quantiles of the
original forecast at the mapped levels. Maps are fitted per endpoint by default.

Forecast distribution. An ensemble alone cannot place a quantile outside its own range, so a forecast
that is too narrow could only be widened up to its most extreme draw. By default each interior draw is
therefore dressed with a Gaussian kernel of Silverman bandwidth, as in Bröcker and Smith (2008). Kernel
mass beyond a scale bound is censored onto that bound, and draws on a bound keep their point mass.
`smoothing="none"` uses the plain ensemble instead. Either way the recalibrated draws stay inside the
scale bounds by construction.

Scores. Central interval coverage and CRPS are computed on the evaluation subset only, before and after,
per endpoint. Intervals come from a participant-cluster bootstrap, as in the scoring code of record.
Endpoints with fewer than `min_cell` participants in either subset are suppressed.

Scope. Recalibration corrects the calibration of the forecast distribution on one cohort. It does not
validate the model on that cohort, and the evaluation subset must be kept apart from the calibration
subset. Results are associational, with no causal, treatment or deployment claim.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy.special import ndtr

from symphony_dt import constants as C
from symphony_dt.calibration.ppc import pit_values
from symphony_dt.evaluate.metrics import bootstrap_mean, cluster_bootstrap_weights, crps_ensemble
from symphony_dt.labels import validation

__all__ = ["RecalibrationMap", "RecalibrationResult", "recalibrate_quantiles", "split_participants"]

#: Forecast distributions the map can be fitted under.
SMOOTHING: tuple[str, str] = ("kernel", "none")
#: Endpoint label of a map shared by all endpoints.
POOLED = "pooled"
#: Window label of a map fitted over all horizons.
ALL_HORIZONS = "all"
DEFAULT_SEED = 20261021
_Y_GRID = 256
_BLOCK = 2_000_000
_EPS = 1e-9
_PIT_BINS = 10
_COLUMNS = (
    "endpoint",
    "k",
    "metric",
    "nominal",
    "suppressed",
    "n_calibration_participants",
    "n_evaluation_participants",
    "n_evaluation_targets",
    "before",
    "before_lo",
    "before_hi",
    "after",
    "after_lo",
    "after_hi",
    "difference",
    "difference_lo",
    "difference_hi",
)

Key = tuple[str, str]


@validation("TESTED")
def split_participants(
    participants: ArrayLike, *, calibration_fraction: float = 0.5, seed: int = DEFAULT_SEED
) -> tuple[NDArray[Any], NDArray[Any]]:
    """Split participant identifiers into a calibration subset and an evaluation subset.

    Duplicates are dropped first, so a per-target column can be passed. The split is a seeded random
    permutation. Each subset holds at least one participant. Returns both subsets, each sorted.

    Validation: TESTED.
    """
    ids = np.unique(np.asarray(participants))
    if ids.size < 2:
        raise ValueError("at least two participants are needed for a split")
    if not 0 < calibration_fraction < 1:
        raise ValueError(f"calibration_fraction must lie in (0, 1), got {calibration_fraction}")
    n_cal = min(max(round(calibration_fraction * ids.size), 1), ids.size - 1)
    order = np.random.default_rng(seed).permutation(ids.size)
    return np.sort(ids[order[:n_cal]]), np.sort(ids[order[n_cal:]])


@validation("TESTED")
@dataclass(frozen=True)
class RecalibrationMap:
    """A recalibration map: the empirical quantile function of calibration PIT values, on a grid.

    `endpoint` is an endpoint name or "pooled" and `window` a horizon window or "all". The map sends a
    nominal level in `levels` to the level in `values` at which the original forecast is read.

    Validation: TESTED.
    """

    endpoint: str
    window: str
    levels: tuple[float, ...]
    values: tuple[float, ...]
    n_participants: int
    n_targets: int

    def __call__(self, p: ArrayLike) -> NDArray[np.float64]:
        """Return the mapped levels for nominal levels `p`, by linear interpolation on the grid.

        Validation: TESTED.
        """
        return np.asarray(np.interp(np.asarray(p, float), self.levels, self.values), float)

    def max_shift(self) -> float:
        """Return the largest distance between the map and the identity, a summary of miscalibration.

        Validation: TESTED.
        """
        return float(np.max(np.abs(np.asarray(self.values) - np.asarray(self.levels))))


@validation("TESTED")
@dataclass(frozen=True)
class RecalibrationResult:
    """Recalibration maps fitted on a calibration subset and scores on a separate evaluation subset.

    `table` has one row per endpoint and metric: interval coverage at each level and mean CRPS. Each row
    holds the score before and after recalibration and the difference after minus before. Every value
    carries a participant-cluster bootstrap interval. Suppressed endpoints hold no counts or scores.
    `pit_histogram` holds PIT densities of the evaluation subset per endpoint, before and after.
    `calibration_ids` and `evaluation_ids` identify participants and must stay where the data are
    governed.

    Validation: TESTED.
    """

    table: pd.DataFrame
    maps: dict[Key, RecalibrationMap]
    pit_histogram: pd.DataFrame
    calibration_ids: tuple[Any, ...]
    evaluation_ids: tuple[Any, ...]
    levels: tuple[float, ...]
    smoothing: str
    pooled: bool
    horizon_edges: tuple[float, ...] | None
    horizon_column: str
    min_cell: int

    def apply(self, draws: ArrayLike, targets: pd.DataFrame, *, strict: bool = True) -> NDArray[np.float64]:
        """Return recalibrated draws of the same shape for new forecasts of the same kind.

        `targets` needs the column `k`, and the horizon column when maps are stratified by horizon.
        A target without a map, such as one of a suppressed endpoint, raises an error. With
        `strict=False` its draws are returned unchanged instead.

        Validation: TESTED.
        """
        x = _check_draws(draws, len(targets))
        frame = _check_targets(targets, need_y=False)
        k = frame["k"].to_numpy(int)
        lo, hi = _bounds(k)
        _check_bounds(x, lo, hi, "draws")
        keys = _keys(frame, self.pooled, self.horizon_edges, self.horizon_column)
        out, mapped = _apply_maps(x, keys, self.maps, lo, hi, self.smoothing)
        if strict and not mapped.all():
            missing = sorted({str(key) for key, m in zip(keys, mapped, strict=True) if not m})
            raise ValueError(f"no recalibration map for {int((~mapped).sum())} targets, groups {missing}")
        return out

    def to_markdown(self) -> str:
        """Return a Markdown table of each score before and after, with bootstrap intervals.

        Validation: TESTED.
        """
        head = ["endpoint", "participants", "metric", "nominal", "before", "after", "after minus before"]
        lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for endpoint, cell in self.table.groupby("endpoint", sort=False):
            first = cell.iloc[0]
            if bool(first["suppressed"]):
                lines.append(
                    "| " + " | ".join([str(endpoint), f"<{self.min_cell}", "", "", *["suppressed"] * 3]) + " |"
                )
                continue
            count = f"{int(first['n_calibration_participants'])} / {int(first['n_evaluation_participants'])}"
            for _, row in cell.iterrows():
                nominal = "" if not np.isfinite(row["nominal"]) else f"{row['nominal']:.2f}"
                vals = [_fmt(row, s) for s in ("before", "after", "difference")]
                lines.append("| " + " | ".join([str(endpoint), count, str(row["metric"]), nominal, *vals]) + " |")
        return "\n".join(lines) + "\n"

    def plot(self, *, endpoint: str | None = None, kind: str = "coverage", ax: Any = None) -> Any:
        """Plot coverage against the nominal level, or PIT histograms; see `plots.plot_recalibration`.

        Validation: TESTED.
        """
        from symphony_dt.plots import plot_recalibration

        return plot_recalibration(self, endpoint=endpoint, kind=kind, ax=ax)


def _fmt(row: pd.Series, stage: str) -> str:
    est, lo, hi = (float(row[stage]), float(row[f"{stage}_lo"]), float(row[f"{stage}_hi"]))
    if not np.isfinite(est):
        return ""
    sign = "+" if stage == "difference" else ""
    return f"{est:{sign}.3f} [{lo:{sign}.3f}, {hi:{sign}.3f}]"


def _check_draws(draws: ArrayLike, n_targets: int) -> NDArray[np.float64]:
    x = np.asarray(draws, float)
    if x.ndim != 2 or x.shape[1] != n_targets:
        raise ValueError(f"draws must be (draws, {n_targets}), got {x.shape}")
    if x.shape[0] < 2:
        raise ValueError("at least two draws per target are needed")
    if not np.all(np.isfinite(x)):
        raise ValueError("non-finite forecast draws")
    return x


def _check_targets(targets: pd.DataFrame, *, need_y: bool) -> pd.DataFrame:
    if not isinstance(targets, pd.DataFrame):
        raise TypeError("targets must be a pandas DataFrame")
    needed = ["i", "k", "y"] if need_y else ["k"]
    missing = [c for c in needed if c not in targets.columns]
    if missing:
        raise ValueError(f"targets need columns {missing}")
    frame = targets.reset_index(drop=True)
    k = frame["k"].to_numpy()
    if not np.isin(k, np.arange(1, len(C.ENDPOINTS) + 1)).all():
        raise ValueError(f"endpoint index k must be 1 to {len(C.ENDPOINTS)}")
    if need_y and not np.all(np.isfinite(frame["y"].to_numpy(float))):
        raise ValueError("observed values y must be finite")
    return frame


def _bounds(k: NDArray[np.int_]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    table = np.array([C.SCALE_BOUNDS[name] for name in C.ENDPOINTS], float)
    return table[k - 1, 0], table[k - 1, 1]


def _check_bounds(values: NDArray[np.float64], lo: NDArray[np.float64], hi: NDArray[np.float64], what: str) -> None:
    if np.any(values < lo - _EPS) or np.any(values > hi + _EPS):
        raise ValueError(f"{what} lie outside the scale bounds of their endpoint")


def _window_labels(edges: Sequence[float]) -> list[str]:
    return [f"{a:g} to {b:g}" for a, b in pairwise(edges)]


def _keys(frame: pd.DataFrame, pooled: bool, edges: Sequence[float] | None, horizon_column: str) -> list[Key | None]:
    """Return the map group of each target, or None when its horizon lies outside every window."""
    k = frame["k"].to_numpy(int)
    names = [POOLED if pooled else C.ENDPOINTS[kk - 1] for kk in k]
    if edges is None:
        return [(name, ALL_HORIZONS) for name in names]
    if horizon_column not in frame.columns:
        raise ValueError(f"targets need the horizon column {horizon_column!r} when horizon_edges is set")
    h = frame[horizon_column].to_numpy(float)
    e = np.asarray(edges, float)
    j = np.searchsorted(e, h, side="right") - 1
    j[h == e[-1]] = e.size - 2
    labels = _window_labels(list(e))
    ok = np.isfinite(h) & (j >= 0) & (j <= e.size - 2)
    return [(name, labels[jj]) if good else None for name, jj, good in zip(names, j, ok, strict=True)]


def _bandwidth(
    x: NDArray[np.float64], lo: NDArray[np.float64], hi: NDArray[np.float64]
) -> tuple[NDArray[np.bool_], NDArray[np.float64]]:
    """Return the interior draws and Silverman's bandwidth per target, zero when it cannot be set."""
    inner = (x > lo) & (x < hi)
    n_in = inner.sum(axis=0)
    h = np.zeros(x.shape[1])
    ok = n_in >= 2
    if ok.any():
        z = np.where(inner[:, ok], x[:, ok], np.nan)
        sd = np.nanstd(z, axis=0, ddof=1)
        q75, q25 = np.nanpercentile(z, [75, 25], axis=0)
        spread = np.minimum(sd, (q75 - q25) / 1.349)
        spread = np.where(spread > 0, spread, sd)
        h[ok] = 0.9 * spread * n_in[ok] ** -0.2
    return inner, h


def _pit(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    lo: NDArray[np.float64],
    hi: NDArray[np.float64],
    u: NDArray[np.float64],
    smoothing: str,
) -> NDArray[np.float64]:
    """Return randomised PIT values F(y-) + u (F(y) - F(y-)) under the chosen forecast distribution."""
    left = (x < y).mean(axis=0)
    right = (x <= y).mean(axis=0)
    if smoothing == "kernel":
        inner, h = _bandwidth(x, lo, hi)
        s = h > 0
        if s.any():
            xs, ins, hs, ys, los, his = x[:, s], inner[:, s], h[s], y[s], lo[s], hi[s]
            m = x.shape[0]
            a_lo = (xs <= los).mean(axis=0)
            f_y = a_lo + (ins * ndtr((ys - xs) / hs)).sum(axis=0) / m
            atom_lo = a_lo + (ins * ndtr((los - xs) / hs)).sum(axis=0) / m
            below_hi = a_lo + (ins * ndtr((his - xs) / hs)).sum(axis=0) / m
            at_lo, at_hi = ys <= los, ys >= his
            left[s] = np.where(at_lo, 0.0, np.where(at_hi, below_hi, f_y))
            right[s] = np.where(at_lo, atom_lo, np.where(at_hi, 1.0, f_y))
    return np.asarray(left + u * (right - left), float)


def _quantiles(
    x: NDArray[np.float64],
    p: NDArray[np.float64],
    lo: NDArray[np.float64],
    hi: NDArray[np.float64],
    smoothing: str,
) -> NDArray[np.float64]:
    """Return the forecast quantiles at levels `p` for every target, shape (levels, targets)."""
    out = np.asarray(np.quantile(x, p, axis=0), float)
    if smoothing == "kernel":
        inner, h = _bandwidth(x, lo, hi)
        idx = np.flatnonzero(h > 0)
        m = x.shape[0]
        unit = np.linspace(0.0, 1.0, _Y_GRID)
        step = max(1, _BLOCK // (_Y_GRID * m))
        for start in range(0, idx.size, step):
            cols = idx[start : start + step]
            xs, ins, hs, los, his = x[:, cols], inner[:, cols], h[cols], lo[cols], hi[cols]
            zmin = np.where(ins, xs, np.inf).min(axis=0)
            zmax = np.where(ins, xs, -np.inf).max(axis=0)
            a = np.maximum(los, zmin - 5 * hs)
            b = np.minimum(his, zmax + 5 * hs)
            grid = a + (b - a) * unit[:, None]
            a_lo = (xs <= los).mean(axis=0)
            cdf = a_lo + (ins[None] * ndtr((grid[:, None, :] - xs[None]) / hs)).sum(axis=1) / m
            atom_lo = a_lo + (ins * ndtr((los - xs) / hs)).sum(axis=0) / m
            atom_hi = (xs >= his).mean(axis=0) + (ins * ndtr((xs - his) / hs)).sum(axis=0) / m
            for j, c in enumerate(cols):
                q = np.interp(p, cdf[:, j], grid[:, j])
                q = np.where((atom_lo[j] > _EPS) & (p <= atom_lo[j]), los[j], q)
                out[:, c] = np.where((atom_hi[j] > _EPS) & (p > 1 - atom_hi[j]), his[j], q)
    return np.asarray(np.clip(out, lo, hi), float)


def _apply_maps(
    x: NDArray[np.float64],
    keys: Sequence[Key | None],
    maps: dict[Key, RecalibrationMap],
    lo: NDArray[np.float64],
    hi: NDArray[np.float64],
    smoothing: str,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Recalibrate the targets that have a map; return the draws and which targets were mapped."""
    out = x.copy()
    mapped = np.zeros(x.shape[1], bool)
    m = x.shape[0]
    tau = (np.arange(1, m + 1) - 0.5) / m
    for key, rmap in maps.items():
        cols = np.array([q for q, kk in enumerate(keys) if kk == key], int)
        if cols.size == 0:
            continue
        out[:, cols] = _quantiles(x[:, cols], rmap(tau), lo[cols], hi[cols], smoothing)
        mapped[cols] = True
    return out, mapped


def _scores(x: NDArray[np.float64], y: NDArray[np.float64], levels: Sequence[float]) -> dict[str, NDArray[np.float64]]:
    """Return per-target coverage at each level and CRPS, as `interval_coverage` and `crps_ensemble`."""
    out: dict[str, NDArray[np.float64]] = {}
    for level in levels:
        tail = (1 - level) / 2
        a, b = np.quantile(x, [tail, 1 - tail], axis=0)
        out[_metric(level)] = ((a <= y) & (y <= b)).astype(float)
    out["crps"] = np.array([crps_ensemble(x[:, q], float(y[q])) for q in range(y.size)])
    return out


def _metric(level: float) -> str:
    return f"coverage_{100 * level:g}"


def _density(pit: NDArray[np.float64]) -> NDArray[np.float64]:
    counts, _ = np.histogram(pit, bins=_PIT_BINS, range=(0.0, 1.0))
    return np.asarray(counts / max(pit.size, 1) * _PIT_BINS, float)


@validation("TESTED")
def recalibrate_quantiles(
    draws: ArrayLike,
    targets: pd.DataFrame,
    *,
    calibration_fraction: float = 0.5,
    calibration_ids: Sequence[Any] | None = None,
    levels: Sequence[float] = (0.5, 0.8, 0.95),
    smoothing: str = "kernel",
    pool_endpoints: bool = False,
    horizon_edges: Sequence[float] | None = None,
    horizon_column: str = "horizon",
    grid_size: int = 201,
    min_cell: int = 10,
    bootstrap_replicates: int = 1000,
    seed: int = DEFAULT_SEED,
) -> RecalibrationResult:
    """Fit quantile recalibration maps on one part of a cohort and score them on the other part.

    `draws` is (draws, targets) on the bounded scale of each endpoint, as `Forecast.draws`. `targets`
    has one row per target with the participant `i`, the endpoint index `k` and the observed value `y`.
    Participants are split by `split_participants`, or `calibration_ids` names the calibration subset.

    One map is fitted per endpoint. `pool_endpoints` fits one map for all endpoints, and `horizon_edges`
    fits one per horizon window, closed below. A map needs `min_cell` calibration participants.
    `grid_size` sets the number of nominal levels the map is stored at. Coverage at each of `levels`
    and CRPS are scored on the evaluation subset, before and after, with a participant-cluster bootstrap.

    Validation: TESTED.
    """
    frame = _check_targets(targets, need_y=True)
    x = _check_draws(draws, len(frame))
    if smoothing not in SMOOTHING:
        raise ValueError(f"smoothing must be one of {SMOOTHING}")
    lv = tuple(float(v) for v in levels)
    if not lv or not all(0 < v < 1 for v in lv):
        raise ValueError("levels must be a non-empty list of values in (0, 1)")
    if min_cell < 1:
        raise ValueError("min_cell must be at least 1")
    if bootstrap_replicates < 1:
        raise ValueError("bootstrap_replicates must be at least 1")
    if grid_size < 3:
        raise ValueError("grid_size must be at least 3")
    edges: tuple[float, ...] | None = None
    if horizon_edges is not None:
        edges = tuple(float(e) for e in horizon_edges)
        if len(edges) < 2 or np.any(np.diff(edges) <= 0) or not np.all(np.isfinite(edges)):
            raise ValueError("horizon_edges must hold at least two finite values that increase strictly")

    i = frame["i"].to_numpy()
    k = frame["k"].to_numpy(int)
    y = frame["y"].to_numpy(float)
    lo, hi = _bounds(k)
    _check_bounds(x, lo, hi, "draws")
    _check_bounds(y, lo, hi, "observed values")
    keys = _keys(frame, pool_endpoints, edges, horizon_column)

    if calibration_ids is None:
        cal, ev = split_participants(i, calibration_fraction=calibration_fraction, seed=seed)
    else:
        cal = np.unique(np.asarray(list(calibration_ids)))
        everyone = np.unique(i)
        unknown = np.setdiff1d(cal, everyone)
        if unknown.size:
            raise ValueError(f"{unknown.size} calibration_ids are not participants of the targets table")
        ev = np.setdiff1d(everyone, cal)
        if cal.size == 0 or ev.size == 0:
            raise ValueError("calibration_ids must leave both subsets non-empty")
    is_cal = np.isin(i, cal)

    rng = np.random.default_rng(seed)
    u = rng.uniform(size=y.size)
    grid = np.linspace(0.0, 1.0, grid_size)
    maps: dict[Key, RecalibrationMap] = {}
    cal_cols = np.flatnonzero(is_cal & np.array([kk is not None for kk in keys]))
    if cal_cols.size:
        pit = _pit(x[:, cal_cols], y[cal_cols], lo[cal_cols], hi[cal_cols], u[cal_cols], smoothing)
        cal_keys = [keys[q] for q in cal_cols]
        for key in dict.fromkeys(cal_keys):
            assert key is not None
            sel = np.array([kk == key for kk in cal_keys])
            n_part = int(np.unique(i[cal_cols][sel]).size)
            if n_part < min_cell:
                continue
            values = np.quantile(pit[sel], grid)
            maps[key] = RecalibrationMap(
                endpoint=key[0],
                window=key[1],
                levels=tuple(float(v) for v in grid),
                values=tuple(float(v) for v in values),
                n_participants=n_part,
                n_targets=int(sel.sum()),
            )

    ev_cols = np.flatnonzero(~is_cal)
    after = x.copy()
    mapped = np.zeros(y.size, bool)
    if ev_cols.size:
        rec, ok = _apply_maps(x[:, ev_cols], [keys[q] for q in ev_cols], maps, lo[ev_cols], hi[ev_cols], smoothing)
        after[:, ev_cols], mapped[ev_cols] = rec, ok

    has_key = np.array([kk is not None for kk in keys])
    rows: list[dict[str, Any]] = []
    hist: list[dict[str, Any]] = []
    metrics = [*(_metric(v) for v in lv), "crps"]
    nominal = {**{_metric(v): v for v in lv}, "crps": np.nan}
    for kk in sorted(set(k.tolist())):
        endpoint = C.ENDPOINTS[kk - 1]
        n_cal = int(np.unique(i[is_cal & has_key & (k == kk)]).size)
        sub = np.flatnonzero(~is_cal & mapped & (k == kk))
        n_ev = int(np.unique(i[sub]).size)
        suppressed = min(n_cal, n_ev) < min_cell
        base: dict[str, Any] = {"endpoint": endpoint, "k": kk, "suppressed": suppressed}
        if suppressed:
            rows.extend({**base, "metric": name, "nominal": nominal[name]} for name in metrics)
            continue
        before_s = _scores(x[:, sub], y[sub], lv)
        after_s = _scores(after[:, sub], y[sub], lv)
        _, cluster = np.unique(i[sub], return_inverse=True)
        W = cluster_bootstrap_weights(n_ev, B=bootstrap_replicates, seed=seed)
        counts = {
            "n_calibration_participants": n_cal,
            "n_evaluation_participants": n_ev,
            "n_evaluation_targets": int(sub.size),
        }
        for name in metrics:
            b = bootstrap_mean(before_s[name], cluster, W)
            a = bootstrap_mean(after_s[name], cluster, W)
            d = bootstrap_mean(after_s[name] - before_s[name], cluster, W)
            rows.append(
                {
                    **base,
                    "metric": name,
                    "nominal": nominal[name],
                    **counts,
                    "before": b[0],
                    "before_lo": b[1],
                    "before_hi": b[2],
                    "after": a[0],
                    "after_lo": a[1],
                    "after_hi": a[2],
                    "difference": d[0],
                    "difference_lo": d[1],
                    "difference_hi": d[2],
                }
            )
        dens_b = _density(pit_values(x[:, sub], y[sub], seed=seed + 1))
        dens_a = _density(pit_values(after[:, sub], y[sub], seed=seed + 1))
        for j in range(_PIT_BINS):
            hist.append(
                {
                    "endpoint": endpoint,
                    "bin_lo": j / _PIT_BINS,
                    "bin_hi": (j + 1) / _PIT_BINS,
                    "before": float(dens_b[j]),
                    "after": float(dens_a[j]),
                }
            )

    return RecalibrationResult(
        table=pd.DataFrame(rows, columns=list(_COLUMNS)),
        maps=maps,
        pit_histogram=pd.DataFrame(hist, columns=["endpoint", "bin_lo", "bin_hi", "before", "after"]),
        calibration_ids=tuple(cal.tolist()),
        evaluation_ids=tuple(ev.tolist()),
        levels=lv,
        smoothing=smoothing,
        pooled=pool_endpoints,
        horizon_edges=edges,
        horizon_column=horizon_column,
        min_cell=min_cell,
    )
