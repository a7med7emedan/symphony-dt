"""Prognostic scores per participant and their use for covariate adjustment in a simulated randomised trial.

A prognostic score is a prediction of a participant's outcome made from baseline data only. Here it is the mean
(or median) of the twin's predictive distribution of one endpoint at a fixed horizon after baseline, under the
progression model. Adjusting a randomised comparison for such a score by linear regression (ANCOVA) keeps the
effect estimate unbiased and can shrink its variance. This is prognostic covariate adjustment, as proposed by
Schuler, Walsh, Hall, Walsh and Fisher (Int J Biostat 2022;18(2):329-356, doi:10.1515/ijb-2021-0072). The EMA
qualification opinion for PROCOVA (CHMP, adopted 15 September 2022) describes the same procedure.

With a constant effect and 1:1 allocation, the asymptotic variance of the adjusted estimate is about 1 - rho^2
times that of the unadjusted difference in means. Here rho is the correlation of score and outcome in the control
arm. The sample size needed for the same precision shrinks by the same factor.

`simulate_prognostic_trial` shows this on a cohort simulated from the pd_v2 generative model. Every outcome, the
randomisation and the constant effect added to the treated arm are simulated. The result is a precision gain under
the model. It says nothing about any real trial, treatment or intervention. The score is an associational
prediction under the model; no causal, treatment or deployment claim is made.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy import stats

from symphony_dt import constants as C
from symphony_dt.labels import validation

if TYPE_CHECKING:
    from symphony_dt.data.dataset import TwinDataset
    from symphony_dt.data.stan_data import Standardisation
    from symphony_dt.forecast import Forecast

__all__ = ["PrognosticTrial", "prognostic_scores", "prognostic_trial", "simulate_prognostic_trial"]

_SCORE_COLUMNS = ("participant_id", "endpoint", "horizon_years", "statistic", "score", "predictive_sd", "n_draws")
_TABLE_COLUMNS = (
    "estimator",
    "covariates",
    "estimate",
    "se",
    "ci_lo",
    "ci_hi",
    "df",
    "variance_ratio",
    "rho",
    "r_squared",
    "theoretical_ratio",
    "sample_size_reduction",
    "empirical_mean",
    "empirical_sd",
    "empirical_variance_ratio",
    "bias",
)
_SE_KINDS = ("model", "hc1")


def _from_forecasts(
    forecasts: Sequence[Forecast], horizon_years: float, endpoints: Sequence[str] | None, statistic: str
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for fc in forecasts:
        targets = fc.targets.reset_index(drop=True)
        missing = [c for c in ("participant_id", "horizon") if c not in targets.columns]
        if missing:
            raise ValueError(f"forecast targets need the columns {missing}")
        if "endpoint" in targets.columns:
            names = targets["endpoint"].astype(str).to_numpy()
        elif "k" in targets.columns:
            names = np.asarray([C.ENDPOINTS[int(k) - 1] for k in targets["k"]])
        else:
            raise ValueError("forecast targets need an endpoint or k column")
        at = np.isclose(targets["horizon"].to_numpy(float), horizon_years, atol=1e-6)
        wanted = np.isin(names, list(endpoints)) if endpoints is not None else np.ones(len(names), bool)
        pids = targets["participant_id"].astype(str).to_numpy()
        for q in np.flatnonzero(at & wanted):
            draws = fc.draws[:, q]
            draws = draws[np.isfinite(draws)]
            if draws.size == 0:
                raise ValueError(f"no finite draw for target {q}")
            centre = float(np.mean(draws)) if statistic == "mean" else float(np.median(draws))
            rows.append(
                {
                    "participant_id": str(pids[q]),
                    "endpoint": str(names[q]),
                    "horizon_years": float(horizon_years),
                    "statistic": statistic,
                    "score": centre,
                    "predictive_sd": float(np.std(draws, ddof=1)) if draws.size > 1 else float("nan"),
                    "n_draws": int(draws.size),
                }
            )
    table = pd.DataFrame(rows, columns=list(_SCORE_COLUMNS))
    if table.empty:
        raise ValueError(f"no forecast target lies at horizon {horizon_years} for the requested endpoints")
    if table.duplicated(["participant_id", "endpoint"]).any():
        raise ValueError("more than one target per participant and endpoint at this horizon")
    order = {e: j for j, e in enumerate(C.ENDPOINTS)}
    table["_order"] = table["endpoint"].map(order)
    table = table.sort_values(["participant_id", "_order"], kind="mergesort").drop(columns="_order")
    return table.reset_index(drop=True)


def _baseline_only(dataset: TwinDataset, baseline_days: int) -> TwinDataset:
    from symphony_dt.data.dataset import TwinDataset

    obs = dataset.observations[dataset.observations["time_days"] <= baseline_days]
    visits = None if dataset.visits is None else dataset.visits[dataset.visits["time_days"] <= baseline_days]
    return TwinDataset(dataset.participants, obs, visits, dataset.markers, dataset.instruments, dataset.metadata)


@validation("TESTED")
def prognostic_scores(
    data: Forecast | Sequence[Forecast] | TwinDataset,
    population: Any = None,
    *,
    horizon_years: float,
    endpoints: Sequence[str] | None = None,
    statistic: str = "mean",
    baseline_days: int = 0,
    standardisation: Standardisation | None = None,
    n_particles: int = 1000,
    n_samples: int = 1000,
    seed: int = 0,
    pathway: Sequence[str] = (),
) -> pd.DataFrame:
    """Return one prognostic score per participant and endpoint: the predictive mean or median at a horizon.

    `data` is a Forecast, a list of them, or a TwinDataset. A forecast's targets need `participant_id`,
    `horizon` and `endpoint` or `k`; its horizon must count from baseline. The caller must ensure the
    forecast used baseline data only.

    For a TwinDataset, every visit after `baseline_days` is dropped first. A twin is then built per
    participant on `population` (a PopulationDraws, a FitResult, or one parameter dict). It forecasts
    `horizon_years` after day `baseline_days`. `standardisation` should be the population fit's; when
    None it is fitted on the baseline data alone. So no post-baseline value enters any score.

    The table has one row per participant and endpoint, with the score, the predictive SD and the draw
    count. A score is a prediction under the model, not an outcome.

    Validation: TESTED.
    """
    from symphony_dt.data.dataset import TwinDataset
    from symphony_dt.forecast import Forecast

    if statistic not in ("mean", "median"):
        raise ValueError("statistic must be 'mean' or 'median'")
    if not np.isfinite(horizon_years) or horizon_years <= 0:
        raise ValueError("horizon_years must be positive")
    if endpoints is not None:
        unknown = [e for e in endpoints if e not in C.ENDPOINTS]
        if unknown or not endpoints:
            raise ValueError(f"unknown endpoints {list(unknown)}; choose from {list(C.ENDPOINTS)}")
    if isinstance(data, Forecast):
        return _from_forecasts([data], horizon_years, endpoints, statistic)
    if not isinstance(data, TwinDataset):
        forecasts = list(data)
        if not forecasts or not all(isinstance(f, Forecast) for f in forecasts):
            raise TypeError("data must be a Forecast, a non-empty list of Forecasts or a TwinDataset")
        return _from_forecasts(forecasts, horizon_years, endpoints, statistic)
    if population is None:
        raise ValueError("a population is needed to build twins from a dataset")
    if n_particles < 1 or n_samples < 2:
        raise ValueError("n_particles must be at least 1 and n_samples at least 2")
    if baseline_days < 0:
        raise ValueError("baseline_days must be zero or positive")
    from symphony_dt.data.stan_data import Standardisation
    from symphony_dt.twin import ParticipantTwin, PopulationDraws

    if isinstance(population, Mapping):
        population = PopulationDraws.from_thetas([population], source="theta")
    base = _baseline_only(data, int(baseline_days))
    ids = data.participant_ids
    seen = set(base.observations["participant_id"])
    lacking = [p for p in ids if p not in seen]
    if lacking:
        raise ValueError(f"{len(lacking)} participants have no observation by day {baseline_days}: {lacking[:5]}")
    std = standardisation if standardisation is not None else Standardisation.fit(base, pathway=pathway)
    target_day = int(baseline_days) + int(round(horizon_years * C.DAYS_PER_YEAR))
    forecasts = []
    for i, pid in enumerate(ids):
        history = base.subset([pid])
        twin = ParticipantTwin.create(
            population, history, standardisation=std, n_particles=n_particles, seed=seed + i, pathway=pathway
        )
        ahead = (target_day - int(twin.time_days or 0)) / C.DAYS_PER_YEAR
        fc = twin.forecast([ahead], n_samples=n_samples, seed=seed + i)
        fc.targets["horizon"] = float(horizon_years)
        forecasts.append(fc)
    return _from_forecasts(forecasts, horizon_years, endpoints, statistic)


def _ancova(
    y: NDArray[np.float64], z: NDArray[np.float64], covariates: NDArray[np.float64], se: str
) -> tuple[float, float, int]:
    """Return the treatment coefficient, its standard error and the residual degrees of freedom."""
    n = y.size
    X = np.column_stack([np.ones(n), z, covariates]) if covariates.size else np.column_stack([np.ones(n), z])
    p = X.shape[1]
    coef, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    if rank < p:
        raise ValueError("the design is rank deficient; a covariate is constant or collinear")
    df = n - p
    resid = y - X @ coef
    xtx_inv = np.linalg.inv(X.T @ X)
    if se == "model":
        var = float(resid @ resid) / df * xtx_inv[1, 1]
    else:
        meat = (X * resid[:, None] ** 2).T @ X
        var = float((xtx_inv @ meat @ xtx_inv)[1, 1]) * n / df
    return float(coef[1]), float(np.sqrt(var)), df


def _control_fit(y: NDArray[np.float64], covariates: NDArray[np.float64]) -> tuple[float, float]:
    """Return (rho, R^2) of the outcome on the covariates in the control arm."""
    if covariates.shape[1] == 1:
        rho = float(np.corrcoef(covariates[:, 0], y)[0, 1])
        return rho, rho * rho
    X = np.column_stack([np.ones(y.size), covariates])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    r2 = 1.0 - float(resid @ resid) / float(np.sum((y - y.mean()) ** 2))
    return float(np.sqrt(max(r2, 0.0))), r2


def _assign(n: int, rng: np.random.Generator) -> NDArray[np.float64]:
    z = np.zeros(n)
    z[rng.permutation(n)[: n // 2]] = 1.0
    return z


@validation("TESTED")
@dataclass(frozen=True)
class PrognosticTrial:
    """A simulated two-arm trial analysed with and without adjustment for a prognostic score.

    `table` has one row per estimator: the estimate, its standard error and t interval, and the variance
    ratio against the unadjusted estimate. It adds the control-arm correlation rho and R^2 of outcome and
    covariates, the theoretical ratio 1 - R^2 and the implied sample size reduction R^2. With replicate
    randomisations it also holds the empirical mean, SD, variance ratio and bias of each estimator.
    `participants` holds the arm, outcome and covariates of each participant.

    Validation: TESTED.
    """

    table: pd.DataFrame
    participants: pd.DataFrame
    effect: float
    n_replicates: int
    se: str
    level: float
    replicates: pd.DataFrame = field(default_factory=pd.DataFrame)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_markdown(self) -> str:
        """Return a Markdown table of the estimators, with variance ratios observed and expected.

        Validation: TESTED.
        """
        pct = int(round(100 * self.level))
        head = [
            "estimator",
            "estimate",
            "SE",
            f"{pct}% CI",
            "variance ratio",
            "rho",
            "1 - R^2",
            "sample size reduction",
        ]
        if self.n_replicates:
            head += ["empirical variance ratio", "bias"]
        lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for _, r in self.table.iterrows():
            rho = "" if not np.isfinite(r["rho"]) else f"{r['rho']:.3f}"
            cells = [
                str(r["estimator"]),
                f"{r['estimate']:.3f}",
                f"{r['se']:.3f}",
                f"{r['ci_lo']:.3f} to {r['ci_hi']:.3f}",
                f"{r['variance_ratio']:.3f}",
                rho,
                f"{r['theoretical_ratio']:.3f}",
                f"{100 * r['sample_size_reduction']:.1f}%",
            ]
            if self.n_replicates:
                cells += [f"{r['empirical_variance_ratio']:.3f}", f"{r['bias']:.3f}"]
            lines.append("| " + " | ".join(cells) + " |")
        return "\n".join(lines) + "\n"

    def plot(self, *, ax: Any = None) -> Any:
        """Plot each estimate with its interval against the simulated effect; see `plots.plot_prognostic_trial`.

        Validation: TESTED.
        """
        from symphony_dt.plots import plot_prognostic_trial

        return plot_prognostic_trial(self, ax=ax)


@validation("TESTED")
def prognostic_trial(
    frame: pd.DataFrame,
    *,
    effect: float,
    outcome: str = "outcome",
    adjust: Mapping[str, Sequence[str]] | None = None,
    n_replicates: int = 200,
    se: str = "model",
    level: float = 0.95,
    seed: int = 0,
) -> PrognosticTrial:
    """Randomise the participants of `frame` 1:1, add `effect` to the treated arm and compare estimators.

    `frame` has one row per participant, with `participant_id`, the `outcome` without the effect and
    one column per covariate. `adjust` maps an estimator name to its covariate columns. By default it
    adjusts for `score` and, when present, for `baseline`. The unadjusted difference in means is always
    the reference.

    Each estimate is the treatment coefficient of an ordinary least squares fit with an intercept. Its
    standard error is model based (`se="model"`) or HC1 (`se="hc1"`); intervals use the t distribution.
    `n_replicates` further randomisations of the same participants give empirical variances.

    Validation: TESTED.
    """
    if se not in _SE_KINDS:
        raise ValueError(f"se must be one of {list(_SE_KINDS)}")
    if not 0 < level < 1:
        raise ValueError("level must lie in (0, 1)")
    if not np.isfinite(effect):
        raise ValueError("effect must be finite")
    if n_replicates < 0 or n_replicates == 1:
        raise ValueError("n_replicates must be 0 or at least 2")
    if adjust is None:
        adjust = {"prognostic score": ["score"]}
        if "baseline" in frame.columns:
            adjust = {**adjust, "baseline score": ["baseline"]}
    if "unadjusted" in adjust:
        raise ValueError("'unadjusted' is reserved for the reference estimator")
    if any(not cols for cols in adjust.values()):
        raise ValueError("every adjusted estimator needs at least one covariate column")
    needed = ["participant_id", outcome, *dict.fromkeys(c for cols in adjust.values() for c in cols)]
    missing = [c for c in needed if c not in frame.columns]
    if missing:
        raise ValueError(f"frame needs the columns {missing}")
    data = frame.reset_index(drop=True)
    if data["participant_id"].duplicated().any():
        raise ValueError("participant_id must be unique")
    values = data[needed[1:]].to_numpy(float)
    if not np.all(np.isfinite(values)):
        raise ValueError("outcome and covariates must be finite")
    n = len(data)
    largest = max((len(cols) for cols in adjust.values()), default=0)
    if n // 2 < 2 or n - 2 - largest < 1:
        raise ValueError("too few participants for the number of covariates")

    y0 = data[outcome].to_numpy(float)
    designs = {"unadjusted": np.zeros((n, 0))} | {
        name: data[list(cols)].to_numpy(float) for name, cols in adjust.items()
    }
    rng = np.random.default_rng(seed)

    def analyse(z: NDArray[np.float64]) -> dict[str, tuple[float, float, int]]:
        y = y0 + effect * z
        return {name: _ancova(y, z, X, se) for name, X in designs.items()}

    z = _assign(n, rng)
    primary = analyse(z)
    reps = [analyse(_assign(n, rng)) for _ in range(n_replicates)]
    rep_table = pd.DataFrame(
        [
            {"replicate": b, "estimator": name, "estimate": est[0], "se": est[1]}
            for b, r in enumerate(reps)
            for name, est in r.items()
        ],
        columns=["replicate", "estimator", "estimate", "se"],
    )
    control = z == 0
    base_se = primary["unadjusted"][1]
    base_var = float(np.var([r["unadjusted"][0] for r in reps], ddof=1)) if reps else float("nan")
    rows: list[dict[str, Any]] = []
    for name, X in designs.items():
        est, s, df = primary[name]
        t = float(stats.t.ppf(0.5 + level / 2, df))
        if X.shape[1]:
            rho, r2 = _control_fit(y0[control], X[control])
        else:
            rho, r2 = float("nan"), 0.0
        if reps:
            draws = np.asarray([r[name][0] for r in reps])
            emp_mean, emp_sd = float(draws.mean()), float(draws.std(ddof=1))
            emp_ratio = emp_sd**2 / base_var
        else:
            emp_mean = emp_sd = emp_ratio = float("nan")
        rows.append(
            {
                "estimator": name,
                "covariates": ", ".join(adjust.get(name, [])),
                "estimate": est,
                "se": s,
                "ci_lo": est - t * s,
                "ci_hi": est + t * s,
                "df": df,
                "variance_ratio": (s / base_se) ** 2,
                "rho": rho,
                "r_squared": r2,
                "theoretical_ratio": 1.0 - r2,
                "sample_size_reduction": r2,
                "empirical_mean": emp_mean,
                "empirical_sd": emp_sd,
                "empirical_variance_ratio": emp_ratio,
                "bias": emp_mean - effect,
            }
        )
    participants = data[needed].copy()
    participants.insert(1, "treated", z.astype(int))
    participants["outcome_observed"] = y0 + effect * z
    return PrognosticTrial(
        table=pd.DataFrame(rows, columns=list(_TABLE_COLUMNS)),
        participants=participants,
        effect=float(effect),
        n_replicates=int(n_replicates),
        se=se,
        level=float(level),
        replicates=rep_table,
        metadata={"seed": seed, "outcome": outcome, "n": n},
    )


@validation("TESTED")
def simulate_prognostic_trial(
    n_participants: int = 200,
    *,
    endpoint: str = "updrs3",
    horizon_years: float = 2.0,
    effect: float = -3.0,
    population: Any = None,
    theta: Mapping[str, Any] | None = None,
    standardisation: Standardisation | None = None,
    adjust_baseline: bool = True,
    statistic: str = "mean",
    n_particles: int = 500,
    n_samples: int = 500,
    n_replicates: int = 200,
    se: str = "model",
    level: float = 0.95,
    seed: int = 0,
) -> PrognosticTrial:
    """Simulate a two-arm trial from pd_v2 and compare unadjusted and prognostic-score-adjusted estimates.

    Each participant is seen at baseline and once more at `horizon_years`, both visits scoring every
    endpoint. Parameters are drawn from the prior unless `theta` is given. The prognostic score is the
    twin's predictive `statistic` at the horizon from baseline data only. By default the twin runs on the
    generating parameters (an oracle population) and the generator's own standardisation. Pass a
    `population` from a fit on other data, with its `standardisation`, for a realistic score.

    Participants are randomised 1:1 and `effect` is added to the treated arm's outcome at the horizon,
    without clipping to the scale, so the simulated effect is known exactly. The estimators are the
    difference in means, ANCOVA on the score and, if `adjust_baseline`, ANCOVA on the baseline value.

    Validation: TESTED.
    """
    from symphony_dt.data.simulate import VisitPattern, simulate_cohort
    from symphony_dt.data.stan_data import Standardisation
    from symphony_dt.twin import PopulationDraws

    if endpoint not in C.ENDPOINTS:
        raise ValueError(f"unknown endpoint {endpoint!r}; choose from {list(C.ENDPOINTS)}")
    if not np.isfinite(horizon_years) or horizon_years <= 0:
        raise ValueError("horizon_years must be positive")
    if n_participants < 8:
        raise ValueError("n_participants must be at least 8")
    days = int(round(horizon_years * C.DAYS_PER_YEAR))
    pattern: VisitPattern = {
        "dt_days": np.array([float(days)]),
        "dt_years": np.array([days / C.DAYS_PER_YEAR]),
        "observed": np.ones((2, 3), bool),
    }
    cohort = simulate_cohort(n_participants, seed=seed, patterns=[pattern], theta=theta)
    ds = cohort.dataset
    pop = population if population is not None else PopulationDraws.from_thetas([cohort.theta], source="oracle")
    std = standardisation or Standardisation(stats={"age_baseline_years": (65.0, 10.0), "ledd": (300.0, 200.0)})
    scores = prognostic_scores(
        ds,
        pop,
        horizon_years=days / C.DAYS_PER_YEAR,
        endpoints=[endpoint],
        statistic=statistic,
        standardisation=std,
        n_particles=n_particles,
        n_samples=n_samples,
        seed=seed,
    )
    obs = ds.observations[ds.observations["endpoint"] == endpoint]
    wide = obs.pivot_table(index="participant_id", columns="time_days", values="value", aggfunc="first")
    frame = pd.DataFrame(
        {
            "participant_id": scores["participant_id"].to_numpy(),
            "outcome": wide.loc[scores["participant_id"], days].to_numpy(float),
            "score": scores["score"].to_numpy(float),
            "baseline": wide.loc[scores["participant_id"], 0].to_numpy(float),
        }
    )
    adjust: dict[str, list[str]] = {"prognostic score": ["score"]}
    if adjust_baseline:
        adjust["baseline score"] = ["baseline"]
    trial = prognostic_trial(
        frame, effect=effect, adjust=adjust, n_replicates=n_replicates, se=se, level=level, seed=seed + 1
    )
    meta = {
        **trial.metadata,
        "endpoint": endpoint,
        "horizon_years": float(horizon_years),
        "population": str(getattr(pop, "source", type(pop).__name__)),
        "n_particles": n_particles,
        "n_samples": n_samples,
        "statistic": statistic,
        "simulated": True,
    }
    return replace(trial, metadata=meta)
