"""Sensitivity to data missing not at random, by delta adjustment of imputed outcomes.

A forecast of an outcome missing after dropout is an imputation under missing at random: it assumes
the unseen outcome follows the same model as the observed ones, given the history. Delta adjustment
shifts every imputed draw by a fixed amount in the direction of worse health and recomputes the cohort
summaries. The method follows Carpenter, Roger and Kenward (2013) and the tutorial of Cro and
colleagues (2020, Statistics in Medicine). It is one of the analyses advised by the National Research
Council (2010).

For each delta, each draw combines the observed outcomes with the shifted and clipped imputations. It
gives the cohort mean score and the share of participants who meet the event rule, per endpoint and
assessment time. A tipping point is the smallest delta at which a summary crosses a chosen reference.

The summaries describe this cohort's outcomes under named departures from missing at random. The
analysis does not estimate the true missingness mechanism. Results are associational, with no causal,
treatment or deployment claim.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from symphony_dt import constants as C
from symphony_dt.evaluate.metrics import EVENT_THRESHOLDS
from symphony_dt.labels import validation

__all__ = ["DEFAULT_DELTAS", "DELTA_SUMMARIES", "WORSE_DIRECTION", "DeltaAdjustment", "delta_adjustment"]

#: Direction of worse health per endpoint index: higher UPDRS-III and SCOPA-AUT, lower MoCA.
WORSE_DIRECTION: Mapping[int, int] = {1: 1, 2: -1, 3: 1}

#: Default delta grid, in points of each endpoint's scale.
DEFAULT_DELTAS: tuple[float, ...] = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0)

#: Summary columns that `DeltaAdjustment.tipping_point` and the plot accept.
DELTA_SUMMARIES: tuple[str, ...] = ("mean", "mean_lo", "mean_hi", "event_share", "event_lo", "event_hi")

_KEY = ("i", "k")
_LAST = "last"


@validation("TESTED")
@dataclass(frozen=True)
class DeltaAdjustment:
    """Cohort summaries per endpoint, assessment time and delta, under delta-adjusted imputations.

    `table` has one row per endpoint, time and delta. It holds the participant counts, the share of
    outcomes that are imputed, the mean score and the share meeting the event rule. Each summary has a
    central interval over imputation draws at `level`. A positive delta is a shift towards worse
    health in points of the endpoint's scale. Delta 0 is the missing at random summary. Suppressed
    cells hold no counts or summaries.

    Validation: TESTED.
    """

    table: pd.DataFrame
    time: str
    level: float
    n_draws: int
    min_cell: int

    def tipping_point(
        self,
        reference: float,
        *,
        endpoint: str,
        time: float,
        summary: str = "mean",
        direction: str = "worse",
    ) -> float | None:
        """Return the smallest delta at which `summary` reaches `reference`, or None in the grid.

        The search starts at delta 0 and moves through the grid towards worse health, or towards
        better health with `direction="better"`. Between neighbouring grid points the summary is
        interpolated linearly. A delta 0 summary equal to the reference returns 0.

        Validation: TESTED.
        """
        if summary not in DELTA_SUMMARIES:
            raise ValueError(f"unknown summary {summary!r}; choose from {list(DELTA_SUMMARIES)}")
        if direction not in ("worse", "better"):
            raise ValueError("direction must be 'worse' or 'better'")
        if not np.isfinite(reference):
            raise ValueError("reference must be finite")
        cell = self.table[
            (self.table["endpoint"] == endpoint) & np.isclose(self.table[self.time].to_numpy(float), time)
        ]
        if cell.empty:
            raise ValueError(f"no cell for endpoint {endpoint!r} at {self.time} {time}")
        if bool(cell["suppressed"].iloc[0]):
            raise ValueError(f"the cell for endpoint {endpoint!r} at {self.time} {time} is suppressed")
        cell = cell.sort_values("delta")
        d = cell["delta"].to_numpy(float)
        v = cell[summary].to_numpy(float)
        if not np.all(np.isfinite(v)):
            raise ValueError(f"summary {summary!r} is not available for endpoint {endpoint!r}")
        keep = d >= 0 if direction == "worse" else d <= 0
        d, v = d[keep], v[keep]
        if direction == "better":
            d, v = d[::-1], v[::-1]
        gap = v - reference
        if gap[0] == 0:
            return 0.0
        for j in range(1, len(d)):
            if gap[j] == 0 or np.sign(gap[j]) != np.sign(gap[0]):
                return float(d[j - 1] + (reference - v[j - 1]) * (d[j] - d[j - 1]) / (v[j] - v[j - 1]))
        return None

    def to_markdown(self, *, endpoint: str | None = None) -> str:
        """Return a Markdown table of the summaries by endpoint, time and delta.

        Validation: TESTED.
        """
        head = ["endpoint", self.time, "delta", "share imputed", "mean", "event share"]
        lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        table = self.table if endpoint is None else self.table[self.table["endpoint"] == endpoint]
        for r in table.to_dict("records"):
            lead = [str(r["endpoint"]), f"{r[self.time]:g}", f"{r['delta']:g}"]
            if bool(r["suppressed"]):
                lines.append("| " + " | ".join([*lead, "suppressed", "", ""]) + " |")
                continue
            mean = f"{r['mean']:.2f} [{r['mean_lo']:.2f}, {r['mean_hi']:.2f}]"
            event = ""
            if np.isfinite(r["event_share"]):
                event = f"{r['event_share']:.3f} [{r['event_lo']:.3f}, {r['event_hi']:.3f}]"
            lines.append("| " + " | ".join([*lead, f"{r['share_imputed']:.3f}", mean, event]) + " |")
        return "\n".join(lines) + "\n"

    def plot(
        self,
        *,
        endpoint: str | None = None,
        summary: str = "mean",
        reference: float | None = None,
        ax: Any = None,
    ) -> Any:
        """Plot a summary against delta, one line per time; see `plots.plot_delta_adjustment`.

        Validation: TESTED.
        """
        from symphony_dt.plots import plot_delta_adjustment

        return plot_delta_adjustment(self, endpoint=endpoint, summary=summary, reference=reference, ax=ax)


def _check_frame(frame: pd.DataFrame, name: str, needed: Sequence[str]) -> pd.DataFrame:
    missing = [c for c in needed if c not in frame.columns]
    if missing:
        raise ValueError(f"{name} needs columns {missing}")
    out = frame.reset_index(drop=True)
    try:
        out = out.astype({"k": int, needed[2]: float})
    except (TypeError, ValueError) as err:
        raise ValueError(f"{name} needs whole endpoint indices and numeric times") from err
    ks = out["k"].to_numpy()
    if not np.isin(ks, list(WORSE_DIRECTION)).all():
        raise ValueError(f"{name} has endpoint indices outside {sorted(WORSE_DIRECTION)}")
    if out.duplicated(subset=[*_KEY, needed[2]]).any():
        raise ValueError(f"{name} has more than one row per participant, endpoint and time")
    return out


def _check_bounds(values: NDArray[np.float64], k: NDArray[np.int_], name: str) -> None:
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must be finite")
    lower = np.array([C.SCALE_BOUNDS[e][0] for e in C.ENDPOINTS])[k - 1]
    upper = np.array([C.SCALE_BOUNDS[e][1] for e in C.ENDPOINTS])[k - 1]
    if np.any(values < lower) or np.any(values > upper):
        raise ValueError(f"{name} must lie within the scale bounds of each endpoint")


def _delta_grids(deltas: Sequence[float] | Mapping[str, Sequence[float]]) -> dict[int, NDArray[np.float64]]:
    if isinstance(deltas, Mapping):
        unknown = [e for e in deltas if e not in C.ENDPOINT_INDEX]
        if unknown:
            raise ValueError(f"unknown endpoints {unknown}; choose from {list(C.ENDPOINTS)}")
        raw = {k: deltas.get(e, (0.0,)) for e, k in C.ENDPOINT_INDEX.items()}
    else:
        raw = dict.fromkeys(C.ENDPOINT_INDEX.values(), deltas)
    grids: dict[int, NDArray[np.float64]] = {}
    for k, grid in raw.items():
        g = np.asarray(grid, float)
        if g.ndim != 1 or g.size == 0 or not np.all(np.isfinite(g)):
            raise ValueError("deltas must be a non-empty list of finite values")
        grids[k] = np.unique(np.append(g, 0.0))
    return grids


def _events(
    values: NDArray[np.float64], last: NDArray[np.float64], k: int, rules: Mapping[int, tuple[str, float]]
) -> NDArray[np.float64]:
    """Return the event rule of endpoint `k` applied elementwise, as in `event_indicator`."""
    direction, thr = rules[k]
    change = values - last if direction == "up" else last - values
    return (change >= thr).astype(float)


@validation("TESTED")
def delta_adjustment(
    observed: pd.DataFrame,
    draws: ArrayLike,
    imputed: pd.DataFrame,
    *,
    deltas: Sequence[float] | Mapping[str, Sequence[float]] = DEFAULT_DELTAS,
    time: str = "horizon",
    level: float = 0.95,
    thresholds: Mapping[int, tuple[str, float]] = EVENT_THRESHOLDS,
    min_cell: int = 10,
) -> DeltaAdjustment:
    """Recompute cohort summaries with imputed outcomes shifted by each delta in a grid.

    `observed` holds the observed outcomes, with columns `i`, `k`, the time column and `y`. `imputed`
    holds one row per outcome missing after dropout, with columns `i`, `k` and the time column.
    `draws` is (draws, imputed rows): forecast draws under missing at random, such as `Forecast.draws`.
    Each cell of endpoint and time pools the observed and imputed rows that share that time.

    For a delta d, every imputed draw of endpoint k moves by d times `WORSE_DIRECTION[k]`. It is then
    clipped to the endpoint's scale bounds. `deltas` is one grid for every endpoint, in points of each
    scale, or a mapping from endpoint name to its own grid. An endpoint left out of a mapping gets
    delta 0 only. Delta 0 is always added to a grid.

    With a column `last` in both frames, the share meeting the event rule is reported for endpoints in
    `thresholds`. An observed outcome follows `event_indicator`. An imputed draw is first rounded to
    the integer scale, as in `event_probability`. Intervals are central over draws at `level`. They
    carry imputation uncertainty only. A cell with fewer than `min_cell` participants is suppressed.

    Validation: TESTED.
    """
    needed_obs = ["i", "k", time, "y"]
    needed_imp = ["i", "k", time]
    obs = _check_frame(observed, "observed", needed_obs)
    imp = _check_frame(imputed, "imputed", needed_imp)
    D = np.asarray(draws, float)
    if len(imp) == 0 and D.size == 0:
        D = np.zeros((1, 0))
    if D.ndim != 2 or D.shape[1] != len(imp):
        raise ValueError(f"draws {D.shape} must be (draws, {len(imp)}) to match the imputed rows")
    if D.shape[0] < 1:
        raise ValueError("draws must hold at least one draw")
    if not 0 < level < 1:
        raise ValueError(f"level must lie in (0, 1), got {level}")
    if min_cell < 1:
        raise ValueError("min_cell must be at least 1")
    obs_k = obs["k"].to_numpy(int)
    imp_k = imp["k"].to_numpy(int)
    _check_bounds(obs["y"].to_numpy(float), obs_k, "observed y")
    _check_bounds(D, np.broadcast_to(imp_k, D.shape), "draws")
    both = obs[[*_KEY, time]].merge(imp[[*_KEY, time]], on=[*_KEY, time])
    if len(both):
        raise ValueError(f"{len(both)} outcomes are both observed and imputed")
    has_last = (_LAST in obs.columns, _LAST in imp.columns)
    if has_last[0] != has_last[1]:
        raise ValueError(f"column {_LAST!r} must be in both frames or in neither")
    grids = _delta_grids(deltas)

    tail = (1 - level) / 2
    rows: list[dict[str, Any]] = []
    times = np.unique(np.concatenate([obs[time].to_numpy(float), imp[time].to_numpy(float)]))
    for k in sorted(WORSE_DIRECTION):
        endpoint = C.ENDPOINTS[k - 1]
        lower, upper = C.SCALE_BOUNDS[endpoint]
        sign = WORSE_DIRECTION[k]
        for t in times:
            o_rows = np.flatnonzero((obs_k == k) & (obs[time].to_numpy(float) == t))
            m_rows = np.flatnonzero((imp_k == k) & (imp[time].to_numpy(float) == t))
            n_obs, n_imp = len(o_rows), len(m_rows)
            n = n_obs + n_imp
            if n == 0:
                continue
            base = {"endpoint": endpoint, "k": k, time: float(t)}
            if n < min_cell:
                rows.extend({**base, "delta": float(d), "suppressed": True} for d in grids[k])
                continue
            y = obs["y"].to_numpy(float)[o_rows]
            x = D[:, m_rows]
            events = all(has_last) and k in thresholds
            if events:
                last_o = obs[_LAST].to_numpy(float)[o_rows]
                last_m = imp[_LAST].to_numpy(float)[m_rows]
                if not (np.all(np.isfinite(last_o)) and np.all(np.isfinite(last_m))):
                    raise ValueError(f"column {_LAST!r} must be finite for endpoint {endpoint!r}")
                obs_events = float(_events(y, last_o, k, thresholds).sum())
            counts = {"n": n, "n_observed": n_obs, "n_imputed": n_imp, "share_imputed": n_imp / n}
            for d in grids[k]:
                shifted = np.clip(x + sign * d, lower, upper)
                means = (y.sum() + shifted.sum(axis=1)) / n
                mlo, mhi = np.quantile(means, [tail, 1 - tail])
                out = {
                    **base,
                    "delta": float(d),
                    "suppressed": False,
                    **counts,
                    "mean": float(means.mean()),
                    "mean_lo": float(mlo),
                    "mean_hi": float(mhi),
                }
                if events:
                    imp_events = _events(np.round(shifted), last_m, k, thresholds).sum(axis=1)
                    shares = (obs_events + imp_events) / n
                    elo, ehi = np.quantile(shares, [tail, 1 - tail])
                    out.update(event_share=float(shares.mean()), event_lo=float(elo), event_hi=float(ehi))
                rows.append(out)
    columns = [
        "endpoint",
        "k",
        time,
        "delta",
        "suppressed",
        "n",
        "n_observed",
        "n_imputed",
        "share_imputed",
        *DELTA_SUMMARIES,
    ]
    table = pd.DataFrame(rows, columns=columns)
    return DeltaAdjustment(table=table, time=time, level=level, n_draws=int(D.shape[0]), min_cell=min_cell)
