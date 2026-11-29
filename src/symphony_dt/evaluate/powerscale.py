"""Prior and likelihood sensitivity by power scaling.

Power scaling raises the prior, or the likelihood, to a power alpha close to one and asks how much
the posterior moves. The perturbed posteriors are reached without refitting, by Pareto smoothed
importance sampling with log ratios (alpha - 1) times the log prior or log likelihood. The change is
measured by the cumulative Jensen-Shannon distance between the original and the reweighted draws.
The method, the default alphas of 0.99 and 1.01 and the 0.05 threshold follow Kallioinen, Paananen,
Bürkner and Vehtari (2024). The distance and the finite difference match the priorsense R package
and ArviZ.

A prior that moves the posterior while the likelihood also does suggests prior-data conflict. A
prior that moves it while the likelihood does not suggests a strong prior or a weak likelihood. The
diagnostic describes the fitted model and says nothing about the effect of any intervention.

pd_v2 is frozen, so its program cannot gain a log prior variable. `pd_v2_log_prior` therefore
computes the log density of the declared priors of the global parameters in Python, from the draws.
Participant-level terms (`s0`, `b_raw`, `eps`) are part of the hierarchy and are not power scaled,
as the paper recommends for hierarchical models.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy import stats

from symphony_dt.evaluate.lfo import _COUPLING, _csv_frame
from symphony_dt.evaluate.loo import PSISResult, fit_log_likelihood, psis
from symphony_dt.labels import validation

__all__ = [
    "PD_V2_PRIOR_BLOCKS",
    "PowerScaleSensitivity",
    "cjs_distance",
    "pd_v2_global_columns",
    "pd_v2_log_prior",
    "pd_v2_powerscale_sensitivity",
    "powerscale_log_weights",
    "powerscale_moments",
    "powerscale_sensitivity",
]

#: The prior blocks of the pd_v2 global parameters, in the order of model.stan.
PD_V2_PRIOR_BLOCKS: tuple[str, ...] = (
    "mu_r",
    "Gamma",
    "Amat",
    "coupling",
    "sigma_r",
    "sigma_xi",
    "a",
    "b",
    "sigma_obs",
    "kappa",
    "lambda_ledd",
)
_DIAGNOSES = ("potential prior-data conflict", "potential strong prior or weak likelihood", "no flag")


@validation("TESTED")
def cjs_distance(draws: ArrayLike, weights: ArrayLike) -> float:
    """Return the cumulative Jensen-Shannon distance between equally weighted and weighted draws.

    The distance compares the empirical CDF of the draws with the weighted empirical CDF of the same
    draws. It follows Nowozin and colleagues (2017) and is normalised by the summed integrals of the
    two CDFs, so it lies in 0 to 1. The formula matches priorsense and ArviZ.

    Validation: TESTED.
    """
    x = np.asarray(draws, float).ravel()
    w = np.asarray(weights, float).ravel()
    if x.shape != w.shape or len(x) < 2:
        raise ValueError("draws and weights need the same length, at least 2")
    if np.any(w < 0) or not np.all(np.isfinite(w)) or w.sum() <= 0:
        raise ValueError("weights must be finite, non-negative and not all zero")
    order = np.argsort(x, kind="stable")
    x, w = x[order], w[order]
    width = np.diff(x)
    n = len(x)
    cdf_p = np.arange(1, n) / n
    cdf_q = np.cumsum(w / w.sum())[:-1]
    int_p, int_q = float(cdf_p @ width), float(cdf_q @ width)
    bound = int_p + int_q
    if bound <= 0:
        return 0.0
    mid = 0.5 * (cdf_p + cdf_q)
    log_p, log_q, log_mid = (np.log2(v, out=np.zeros_like(v), where=v > 0) for v in (cdf_p, cdf_q, mid))
    half_ln2 = 0.5 / np.log(2)
    cjs_pq = float(np.sum(width * cdf_p * (log_p - log_mid))) + half_ln2 * (int_q - int_p)
    cjs_qp = float(np.sum(width * cdf_q * (log_q - log_mid))) + half_ln2 * (int_p - int_q)
    return float(np.sqrt((max(cjs_pq, 0.0) + max(cjs_qp, 0.0)) / bound))


def _sum_component(values: ArrayLike, n_draw: int | None = None) -> NDArray[np.float64]:
    """Return one value per draw, summing any further axes of a (draws, ...) array."""
    arr = np.asarray(values, float)
    if arr.ndim == 0:
        raise ValueError("a log component needs one value per draw")
    out = arr.reshape(arr.shape[0], -1).sum(axis=1)
    if n_draw is not None and len(out) != n_draw:
        raise ValueError(f"a log component has {len(out)} draws, the posterior has {n_draw}")
    if not np.all(np.isfinite(out)):
        raise ValueError("log components must be finite")
    return np.asarray(out, float)


@validation("TESTED")
def powerscale_log_weights(log_component: ArrayLike, alpha: float, r_eff: float = 1.0) -> PSISResult:
    """Return Pareto smoothed log weights that power scale one component of the posterior by alpha.

    `log_component` is the log prior or log likelihood of each draw. A (draws, observations)
    array is summed over observations first. The raw log ratios are (alpha - 1) times the
    component, and `psis` smooths them. The result's `pareto_k` says whether the perturbed
    posterior can be trusted. See Kallioinen and colleagues (2024).

    Validation: TESTED.
    """
    if not alpha > 0:
        raise ValueError("alpha must be positive")
    lc = _sum_component(log_component)
    return psis((alpha - 1.0) * lc, r_eff=r_eff)


def _draw_frame(draws: Any) -> pd.DataFrame:
    if isinstance(draws, pd.DataFrame):
        frame = draws
    elif isinstance(draws, Mapping):
        frame = pd.DataFrame({k: np.asarray(v, float).ravel() for k, v in draws.items()})
    else:
        arr = np.asarray(draws, float)
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.ndim != 2:
            raise ValueError("draws must be (draws,) or (draws, variables)")
        frame = pd.DataFrame(arr, columns=[f"x.{j + 1}" for j in range(arr.shape[1])])
    if frame.empty:
        raise ValueError("draws hold no values")
    return frame.astype(float)


def _sensitivity(
    x: NDArray[np.float64], lower_w: NDArray[np.float64], upper_w: NDArray[np.float64], alphas: tuple[float, float]
) -> float:
    """Finite difference of the distance in log2 alpha; a reflected copy catches either tail."""
    lower = max(cjs_distance(x, lower_w), cjs_distance(-x, lower_w))
    upper = max(cjs_distance(x, upper_w), cjs_distance(-x, upper_w))
    return float((lower / -np.log2(alphas[0]) + upper / np.log2(alphas[1])) / 2)


def _diagnose(prior: float, likelihood: float, threshold: float) -> str:
    if not (np.isfinite(prior) and np.isfinite(likelihood)):
        return ""
    if prior >= threshold and likelihood >= threshold:
        return _DIAGNOSES[0]
    if prior >= threshold > likelihood:
        return _DIAGNOSES[1]
    return _DIAGNOSES[2]


@validation("TESTED")
@dataclass(frozen=True)
class PowerScaleSensitivity:
    """Power-scaling sensitivity of each variable to the prior and to the likelihood.

    `table` has one row per variable with `prior` and `likelihood` sensitivity and a `diagnosis`.
    A missing component gives nan and an empty diagnosis. `pareto_k` has one row per component and
    alpha, with the Pareto k of its weights and whether that k is at most `k_threshold`. Values above
    `threshold` count as sensitive.

    Validation: TESTED.
    """

    table: pd.DataFrame
    pareto_k: pd.DataFrame
    alphas: tuple[float, float]
    threshold: float
    k_threshold: float
    n_draws: int

    @property
    def flagged(self) -> pd.DataFrame:
        """Return the rows whose diagnosis names a potential problem.

        Validation: TESTED.
        """
        return self.table[self.table["diagnosis"].str.startswith("potential")]

    @property
    def reliable(self) -> bool:
        """Return True when every set of weights has a Pareto k at most the threshold.

        Validation: TESTED.
        """
        return bool(self.pareto_k["reliable"].all())

    def to_markdown(self) -> str:
        """Return the sensitivity table and the Pareto k checks as Markdown.

        Validation: TESTED.
        """
        lo, hi = self.alphas
        lines = [
            f"Power scaling by alpha {lo} and {hi} over {self.n_draws} draws; threshold {self.threshold}.",
            "",
            "| variable | prior | likelihood | diagnosis |",
            "|---|---|---|---|",
        ]
        for name, row in self.table.iterrows():
            lines.append(f"| {name} | {row['prior']:.3f} | {row['likelihood']:.3f} | {row['diagnosis']} |")
        lines += ["", "| component | alpha | Pareto k | reliable |", "|---|---|---|---|"]
        for rec in self.pareto_k.to_dict("records"):
            lines.append(f"| {rec['component']} | {rec['alpha']} | {rec['pareto_k']:.2f} | {rec['reliable']} |")
        return "\n".join(lines) + "\n"


@validation("TESTED")
def powerscale_sensitivity(
    draws: Any,
    log_prior: ArrayLike | None = None,
    log_lik: ArrayLike | None = None,
    *,
    alphas: tuple[float, float] = (0.99, 1.01),
    threshold: float = 0.05,
    r_eff: float = 1.0,
) -> PowerScaleSensitivity:
    """Diagnose the prior and likelihood sensitivity of each variable by power scaling.

    `draws` is a (draws, variables) frame, a mapping of name to draws, or an array. `log_prior` and
    `log_lik` give one value per draw, or a (draws, ...) array that is summed per draw. Give the log
    prior of only the priors to perturb. Each sensitivity is the mean over the two alphas of the
    distance divided by the absolute log2 alpha, as in Kallioinen and colleagues (2024).

    Validation: TESTED.
    """
    if log_prior is None and log_lik is None:
        raise ValueError("give log_prior, log_lik or both")
    lo, hi = float(alphas[0]), float(alphas[1])
    if not 0 < lo < 1 < hi:
        raise ValueError("alphas must be (lower, upper) with 0 < lower < 1 < upper")
    frame = _draw_frame(draws)
    n_draw = len(frame)
    values: dict[str, NDArray[np.float64]] = {}
    k_rows = []
    k_threshold = float("nan")
    for name, comp in (("prior", log_prior), ("likelihood", log_lik)):
        if comp is None:
            values[name] = np.full(frame.shape[1], np.nan)
            continue
        lc = _sum_component(comp, n_draw)
        res = {a: powerscale_log_weights(lc, a, r_eff=r_eff) for a in (lo, hi)}
        w = {a: res[a].weights[:, 0] for a in (lo, hi)}
        values[name] = np.array([_sensitivity(frame[c].to_numpy(float), w[lo], w[hi], (lo, hi)) for c in frame.columns])
        for a in (lo, hi):
            k = float(res[a].pareto_k[0])
            k_threshold = res[a].k_threshold
            k_rows.append({"component": name, "alpha": a, "pareto_k": k, "reliable": bool(k <= k_threshold)})
    table = pd.DataFrame({"prior": values["prior"], "likelihood": values["likelihood"]}, index=list(frame.columns))
    table.index.name = "variable"
    table["diagnosis"] = [_diagnose(p, q, threshold) for p, q in zip(table["prior"], table["likelihood"])]
    return PowerScaleSensitivity(
        table=table,
        pareto_k=pd.DataFrame(k_rows),
        alphas=(lo, hi),
        threshold=float(threshold),
        k_threshold=k_threshold,
        n_draws=n_draw,
    )


@validation("TESTED")
def powerscale_moments(
    draws: Any,
    log_component: ArrayLike,
    alphas: Sequence[float] = (0.5, 0.8, 0.9, 1.0, 1.1, 1.25, 2.0),
    r_eff: float = 1.0,
) -> pd.DataFrame:
    """Return the weighted mean and sd of each variable as one component is power scaled.

    The table has one row per alpha and variable, with `mean`, `sd`, the Pareto k of the weights and
    `reliable`. It shows the direction and size of a shift that `powerscale_sensitivity` flags.
    Alphas far from one need well behaved weights, which the k column checks.

    Validation: TESTED.
    """
    frame = _draw_frame(draws)
    lc = _sum_component(log_component, len(frame))
    x = frame.to_numpy(float)
    rows = []
    for a in alphas:
        res = powerscale_log_weights(lc, float(a), r_eff=r_eff)
        w = res.weights[:, 0]
        mean = w @ x
        sd = np.sqrt(np.maximum(w @ (x - mean) ** 2, 0.0))
        k = float(res.pareto_k[0])
        for j, name in enumerate(frame.columns):
            rows.append(
                {
                    "alpha": float(a),
                    "variable": name,
                    "mean": float(mean[j]),
                    "sd": float(sd[j]),
                    "pareto_k": k,
                    "reliable": bool(k <= res.k_threshold),
                }
            )
    return pd.DataFrame(rows)


def _stan_dict(data: Any) -> dict[str, Any]:
    return dict(data.data if hasattr(data, "data") else data)


def _block_columns(block: str, n_pathway: int) -> list[str]:
    if block in ("mu_r", "sigma_r", "sigma_xi", "a", "b", "sigma_obs", "kappa"):
        return [f"{block}.{j + 1}" for j in range(3)]
    if block == "Gamma":
        return [f"Gamma.{r + 1}.{c + 1}" for c in range(3) for r in range(3)]
    if block == "Amat":
        return [f"Amat.{r + 1}.{c + 1}" for c in range(n_pathway) for r in range(3)]
    if block == "coupling":
        return list(_COUPLING.values())
    if block == "lambda_ledd":
        return ["lambda_ledd"]
    raise KeyError(f"unknown prior block {block!r}; blocks are {list(PD_V2_PRIOR_BLOCKS)}")


def _blocks(blocks: Sequence[str] | None) -> list[str]:
    chosen = list(PD_V2_PRIOR_BLOCKS if blocks is None else blocks)
    for b in chosen:
        _block_columns(b, 0)
    return chosen


@validation("TESTED")
def pd_v2_global_columns(data: Any, blocks: Sequence[str] | None = None) -> list[str]:
    """Return the CmdStan column names of the pd_v2 global parameters in the named prior blocks.

    `data` is the StanData or mapping of the fit, which fixes the number of pathway columns.
    `blocks` defaults to all of `PD_V2_PRIOR_BLOCKS`.

    Validation: TESTED.
    """
    p = int(_stan_dict(data)["P"])
    return [c for b in _blocks(blocks) for c in _block_columns(b, p)]


def _normal(x: NDArray[np.float64], loc: Any, scale: Any) -> NDArray[np.float64]:
    return np.asarray(stats.norm.logpdf(x, loc, scale), float)


def _half_normal(x: NDArray[np.float64], scale: Any) -> NDArray[np.float64]:
    if np.any(x < 0):
        raise ValueError("a half-normal parameter has a negative draw")
    return np.asarray(stats.halfnorm.logpdf(x, scale=scale), float)


@validation("TESTED")
def pd_v2_log_prior(
    fitted_params: str | Path | pd.DataFrame, data: Any, blocks: Sequence[str] | None = None
) -> NDArray[np.float64]:
    """Return the log density of the declared pd_v2 priors of the global parameters, per draw.

    `fitted_params` is a CmdStan CSV of a pd_v2 fit, or that file read as a frame. `data` is the
    StanData or mapping it was fitted to, which carries the prior means and scales. The densities
    are those of model.stan, normalised, with half-normals for the positive scales. `blocks`
    picks the priors to include and defaults to all of `PD_V2_PRIOR_BLOCKS`. The latent
    terms `s0`, `b_raw` and `eps` are never included.

    Validation: TESTED.
    """
    d = _stan_dict(data)
    frame = fitted_params if isinstance(fitted_params, pd.DataFrame) else _csv_frame(fitted_params)
    p = int(d["P"])
    span = np.asarray(d["Uk"], float) - np.asarray(d["Lk"], float)
    total = np.zeros(len(frame))
    for block in _blocks(blocks):
        cols = _block_columns(block, p)
        if not cols:
            continue
        missing = [c for c in cols if c not in frame.columns]
        if missing:
            raise KeyError(f"fitted_params lack columns {missing[:3]}")
        x = frame[cols].to_numpy(float)
        if block == "mu_r":
            lp = _normal(x, float(d["mu_r_prior_mean"]), float(d["mu_r_prior_sd"]))
        elif block == "a":
            lp = _normal(x, np.asarray(d["a_prior_mean"], float), float(d["a_prior_sd"]))
        elif block in ("Gamma", "kappa", "lambda_ledd"):
            lp = _normal(x, 0.0, 0.5)
        elif block in ("Amat", "coupling"):
            lp = _normal(x, 0.0, 0.25)
        elif block == "sigma_r":
            lp = _half_normal(x, 0.5)
        elif block == "sigma_xi":
            lp = _half_normal(x, 0.15)
        elif block == "sigma_obs":
            lp = _half_normal(x, 0.1 * span)
        else:  # b
            lp = np.asarray(stats.lognorm.logpdf(x, 0.5), float)
        total += lp.sum(axis=1)
    return total


@validation("TESTED")
def pd_v2_powerscale_sensitivity(
    fitted_params: str | Path | pd.DataFrame,
    data: Any,
    *,
    variables: Sequence[str] | None = None,
    prior_blocks: Sequence[str] | None = None,
    alphas: tuple[float, float] = (0.99, 1.01),
    threshold: float = 0.05,
    r_eff: float = 1.0,
) -> PowerScaleSensitivity:
    """Diagnose the prior and likelihood sensitivity of the pd_v2 global parameters.

    The log prior comes from `pd_v2_log_prior` over `prior_blocks`, and the log likelihood from
    `fit_log_likelihood` summed over observations. `variables` lists the columns to report and
    defaults to every global parameter. Concatenate the chains of a multi-chain fit first.

    Validation: TESTED.
    """
    frame = fitted_params if isinstance(fitted_params, pd.DataFrame) else _csv_frame(fitted_params)
    cols = list(variables) if variables is not None else pd_v2_global_columns(data)
    log_prior = pd_v2_log_prior(frame, data, blocks=prior_blocks)
    log_lik, _ = fit_log_likelihood(frame, data)
    return powerscale_sensitivity(frame[cols], log_prior, log_lik, alphas=alphas, threshold=threshold, r_eff=r_eff)
