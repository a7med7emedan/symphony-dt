"""Fits and forecasts as ArviZ InferenceData, for ArviZ 0.x and 1.x alike.

A fit becomes a `posterior` group with chain and draw dimensions, a `sample_stats` group under
ArviZ's names, and, when the fit's data are given, `observed_data`, `posterior_predictive` and
`log_likelihood` groups. Replicated data are drawn from the model's own truncated or censored
observation density. The log likelihood is the one `fit_log_likelihood` returns.

A forecast becomes a `posterior_predictive` group over targets, with `observed_data` when the
targets carry observed values and `constant_data` holding each target's participant, endpoint,
time and horizon.

ArviZ 0.x returns an `InferenceData`; ArviZ 1.x returns an xarray `DataTree`. Both write to
netCDF with `write_posterior`.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr
from numpy.typing import NDArray

from symphony_dt import constants as C
from symphony_dt.labels import validation

__all__ = ["fit_to_inference_data", "forecast_to_inference_data"]

#: CmdStan sampler columns and their ArviZ names.
SAMPLE_STATS: Mapping[str, str] = {
    "lp__": "lp",
    "accept_stat__": "acceptance_rate",
    "stepsize__": "step_size",
    "treedepth__": "tree_depth",
    "n_leapfrog__": "n_steps",
    "divergent__": "diverging",
    "energy__": "energy",
}
#: Per-participant blocks left out of the posterior when `globals_only` is set.
PARTICIPANT_BLOCKS: tuple[str, ...] = ("s0", "b_raw", "eps", "bmat")


def _arviz_major() -> int:
    import arviz as az

    return int(str(az.__version__).split(".")[0])


def _assemble(groups: Mapping[str, xr.Dataset]) -> Any:
    """Return an InferenceData (ArviZ 0.x) or a DataTree (ArviZ 1.x) holding the groups."""
    if _arviz_major() >= 1:
        return xr.DataTree.from_dict({f"/{name}": ds for name, ds in groups.items()})
    import arviz as az

    return az.InferenceData(**dict(groups))


def _read_chains(csv_files: Sequence[Any]) -> list[pd.DataFrame]:
    frames = [pd.read_csv(f, comment="#") for f in csv_files]
    if not frames:
        raise ValueError("the fit has no chain files")
    lengths = {len(f) for f in frames}
    if len(lengths) != 1:
        raise ValueError(f"chains hold different numbers of draws: {sorted(lengths)}")
    return frames


def _stan_variables(frames: Sequence[pd.DataFrame], columns: Sequence[str]) -> dict[str, xr.DataArray]:
    """Group CmdStan columns such as `Gamma.2.3` into arrays shaped (chain, draw, ...)."""
    by_name: dict[str, list[tuple[tuple[int, ...], str]]] = {}
    for col in columns:
        base, *index = col.split(".")
        by_name.setdefault(base, []).append((tuple(int(j) - 1 for j in index), col))
    stacked = np.stack([f[list(columns)].to_numpy(float) for f in frames])
    position = {c: j for j, c in enumerate(columns)}
    out: dict[str, xr.DataArray] = {}
    for base, entries in by_name.items():
        shape = tuple(max(idx[d] for idx, _ in entries) + 1 for d in range(len(entries[0][0])))
        values = np.full((*stacked.shape[:2], *shape), np.nan)
        for idx, col in entries:
            key: tuple[Any, ...] = (Ellipsis, *idx)
            values[key] = stacked[:, :, position[col]]
        dims = ["chain", "draw", *[f"{base}_dim_{d}" for d in range(len(shape))]]
        out[base] = xr.DataArray(values, dims=dims)
    return out


def _coords(n_chain: int, n_draw: int) -> dict[str, NDArray[np.int64]]:
    return {"chain": np.arange(n_chain), "draw": np.arange(n_draw)}


def _observation_coords(table: pd.DataFrame) -> dict[str, Any]:
    return {
        "obs": np.arange(len(table)),
        "obs_participant": ("obs", table["i"].to_numpy(int)),
        "obs_endpoint": ("obs", table["endpoint"].to_numpy(str)),
    }


def _replicate(
    mu: NDArray[np.float64], sigma: NDArray[np.float64], k: NDArray[np.int64], d: Mapping[str, Any], seed: int
) -> NDArray[np.float64]:
    """Draw replicated observations from the model's observation density, endpoint by endpoint."""
    from symphony_dt.forecast import _endpoint_rng

    rng = np.random.default_rng(seed)
    lower, upper = np.asarray(d["Lk"], float), np.asarray(d["Uk"], float)
    censored = np.asarray(d["censored"], int)
    y_rep = np.empty_like(mu)
    for j in np.unique(k):
        cols = k == j
        y_rep[:, cols] = _endpoint_rng(mu[:, cols], sigma[:, cols], lower[j - 1], upper[j - 1], censored[j - 1], rng)
    return y_rep


@validation("TESTED")
def fit_to_inference_data(
    result: Any,
    data: Any = None,
    *,
    globals_only: bool = True,
    posterior_predictive: bool = True,
    log_likelihood: bool = True,
    seed: int = 0,
) -> Any:
    """Return a fit as ArviZ InferenceData with posterior and sample statistics groups.

    `result` is a `FitResult`. With `globals_only`, the per-participant latent blocks are left out
    of the posterior. When `data`, the StanData the model was fitted to, is given, the result also
    holds `observed_data` and, unless switched off, `posterior_predictive` and `log_likelihood`.
    Those two groups rebuild each draw's latent path, so they need the per-participant blocks in
    the chain files whatever `globals_only` says. Every chain must hold the same number of draws.

    Validation: TESTED.
    """
    frames = _read_chains(result.csv_files)
    n_chain, n_draw = len(frames), len(frames[0])
    columns = [c for c in frames[0].columns if not c.endswith("__")]
    if globals_only:
        pattern = re.compile(r"^(%s)(\.|$)" % "|".join(PARTICIPANT_BLOCKS))
        columns = [c for c in columns if not pattern.match(c)]
    coords = _coords(n_chain, n_draw)
    groups: dict[str, xr.Dataset] = {
        "posterior": xr.Dataset(_stan_variables(frames, columns), coords=coords),
    }
    stats = {
        name: xr.DataArray(
            np.stack([f[col].to_numpy() for f in frames]).astype(bool if name == "diverging" else float),
            dims=["chain", "draw"],
        )
        for col, name in SAMPLE_STATS.items()
        if col in frames[0].columns
    }
    groups["sample_stats"] = xr.Dataset(stats, coords=coords)

    if data is not None:
        from symphony_dt.evaluate.lfo import observation_draws
        from symphony_dt.evaluate.loo import fit_log_likelihood

        d = dict(data.data if hasattr(data, "data") else data)
        joined = pd.concat(frames, ignore_index=True)
        ll, table = fit_log_likelihood(joined, d)
        obs_coords = _observation_coords(table)
        groups["observed_data"] = xr.Dataset({"y": (("obs",), table["y"].to_numpy(float))}, coords=obs_coords)
        both = {**coords, **obs_coords}
        dims = ("chain", "draw", "obs")
        if log_likelihood:
            groups["log_likelihood"] = xr.Dataset({"y": (dims, ll.reshape(n_chain, n_draw, -1))}, coords=both)
        if posterior_predictive:
            mu, sigma = observation_draws(joined, d)
            y_rep = _replicate(mu, sigma, table["k"].to_numpy(int), d, seed)
            groups["posterior_predictive"] = xr.Dataset({"y": (dims, y_rep.reshape(n_chain, n_draw, -1))}, coords=both)
    for ds in groups.values():
        ds.attrs.update({"inference_library": "cmdstan", "producer": "symphony-dt"})
    return _assemble(groups)


@validation("TESTED")
def forecast_to_inference_data(forecast: Any) -> Any:
    """Return a forecast as ArviZ InferenceData with a posterior predictive group over targets.

    `forecast` is a `Forecast`. Its draws are pooled across chains, so the chain dimension has
    length one. Targets with an observed value `y` give `observed_data`; a missing value stays
    NaN. Each target's participant, endpoint, time and horizon go to `constant_data`.

    Validation: TESTED.
    """
    draws = np.asarray(forecast.draws, float)
    targets = forecast.targets.reset_index(drop=True)
    n_draw, n_target = draws.shape
    target_coords: dict[str, Any] = {"target": np.arange(n_target)}
    if "k" in targets.columns:
        target_coords["target_endpoint"] = ("target", [C.ENDPOINTS[int(k) - 1] for k in targets["k"]])
    coords = {**_coords(1, n_draw), **target_coords}
    groups: dict[str, xr.Dataset] = {
        "posterior_predictive": xr.Dataset({"y": (("chain", "draw", "target"), draws[None, :, :])}, coords=coords)
    }
    if "y" in targets.columns:
        groups["observed_data"] = xr.Dataset({"y": (("target",), targets["y"].to_numpy(float))}, coords=target_coords)
    constant = {
        col: (("target",), targets[col].to_numpy(float)) for col in ("i", "k", "t", "horizon") if col in targets.columns
    }
    if constant:
        groups["constant_data"] = xr.Dataset(constant, coords=target_coords)
    for ds in groups.values():
        ds.attrs.update({"producer": "symphony-dt", "forecast_method": str(forecast.method)})
    return _assemble(groups)
