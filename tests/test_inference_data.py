"""ArviZ InferenceData export: groups, shapes, names, the model's likelihood and a netCDF round trip."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from symphony_dt import constants as C
from symphony_dt.data import simulate_cohort
from symphony_dt.data.simulate import draw_prior
from symphony_dt.evaluate import fit_log_likelihood
from symphony_dt.fit import FitResult
from symphony_dt.forecast import Forecast
from symphony_dt.io import fit_to_inference_data, forecast_to_inference_data, read_posterior, write_posterior

N_CHAIN, N_DRAW = 2, 6


def _groups(idata) -> set[str]:
    if hasattr(idata, "children"):  # ArviZ 1.x DataTree
        return set(idata.children)
    return set(idata.groups())


def _ds(idata, name):
    node = idata[name]
    return node.to_dataset() if hasattr(node, "to_dataset") else node


def _fake_fit(tmp_path: Path, cohort, n_chain: int = N_CHAIN, n_draw: int = N_DRAW) -> FitResult:
    """Write CmdStan-style chain CSVs around the true parameters, with small jitter per draw."""
    th, lat = cohort.theta, cohort.latents
    row: dict[str, float] = {}
    for name, value in {**th, **{k: lat[k] for k in ("s0", "b_raw", "eps")}}.items():
        arr = np.asarray(value, float)
        if arr.ndim == 0:
            row[name] = float(arr)
        elif arr.ndim == 1:
            row.update({f"{name}.{j + 1}": float(v) for j, v in enumerate(arr)})
        else:
            for r in range(arr.shape[0]):
                row.update({f"{name}.{r + 1}.{c + 1}": float(arr[r, c]) for c in range(arr.shape[1])})
    rng = np.random.default_rng(0)
    files = []
    for chain in range(n_chain):
        frame = pd.DataFrame([row] * n_draw)
        frame["mu_r.1"] = frame["mu_r.1"] + rng.normal(0, 0.01, n_draw)
        sampler = pd.DataFrame(
            {
                "lp__": rng.normal(-100, 1, n_draw),
                "accept_stat__": rng.uniform(0.8, 1, n_draw),
                "stepsize__": 0.1,
                "treedepth__": 5,
                "n_leapfrog__": 31,
                "divergent__": [0] * (n_draw - 1) + [chain],
                "energy__": rng.normal(110, 1, n_draw),
            }
        )
        path = tmp_path / f"chain_{chain + 1}.csv"
        with path.open("w") as handle:
            handle.write("# model = pd_v2\n")
            pd.concat([sampler, frame], axis=1).to_csv(handle, index=False)
        files.append(str(path))
    return FitResult(csv_files=files, output_dir=tmp_path, settings={})


@pytest.fixture(scope="module")
def cohort():
    return simulate_cohort(8, seed=3)


def test_fit_export_has_every_group_with_chain_and_draw(tmp_path, cohort):
    fit = _fake_fit(tmp_path, cohort)
    idata = fit_to_inference_data(fit, cohort.stan_data)
    assert _groups(idata) >= {"posterior", "sample_stats", "observed_data", "posterior_predictive", "log_likelihood"}
    post = _ds(idata, "posterior")
    assert post["mu_r"].shape == (N_CHAIN, N_DRAW, 3)
    assert post["Gamma"].shape == (N_CHAIN, N_DRAW, 3, 3)
    assert "s0" not in post and "eps" not in post
    frame = pd.read_csv(fit.csv_files[1], comment="#")
    np.testing.assert_allclose(post["Gamma"].values[1, :, 1, 2], frame["Gamma.2.3"])
    np.testing.assert_allclose(post["mu_r"].values[1, :, 0], frame["mu_r.1"])
    stats = _ds(idata, "sample_stats")
    assert set(stats.data_vars) == {
        "lp",
        "acceptance_rate",
        "step_size",
        "tree_depth",
        "n_steps",
        "diverging",
        "energy",
    }
    assert stats["diverging"].dtype == bool and int(stats["diverging"].values.sum()) == 1


def test_fit_export_uses_the_models_likelihood_and_bounds(tmp_path, cohort):
    fit = _fake_fit(tmp_path, cohort)
    idata = fit_to_inference_data(fit, cohort.stan_data)
    joined = pd.concat([pd.read_csv(f, comment="#") for f in fit.csv_files], ignore_index=True)
    ll, table = fit_log_likelihood(joined, cohort.stan_data)
    np.testing.assert_allclose(_ds(idata, "log_likelihood")["y"].values.reshape(-1, len(table)), ll)
    observed = _ds(idata, "observed_data")
    np.testing.assert_allclose(observed["y"].values, table["y"])
    assert list(observed["obs_participant"].values) == list(table["i"])
    y_rep = _ds(idata, "posterior_predictive")["y"].values
    assert y_rep.shape == (N_CHAIN, N_DRAW, len(table))
    d = cohort.stan_data.data
    k = np.asarray(d["obs_k"]) - 1
    lo, hi = np.asarray(d["Lk"], float)[k], np.asarray(d["Uk"], float)[k]
    assert np.all((y_rep >= lo - 1e-9) & (y_rep <= hi + 1e-9))


def test_fit_export_options(tmp_path, cohort):
    fit = _fake_fit(tmp_path, cohort)
    bare = fit_to_inference_data(fit)
    assert _groups(bare) == {"posterior", "sample_stats"}
    full = fit_to_inference_data(fit, globals_only=False)
    assert _ds(full, "posterior")["s0"].shape[:2] == (N_CHAIN, N_DRAW)
    some = fit_to_inference_data(fit, cohort.stan_data, posterior_predictive=False, log_likelihood=False)
    assert _groups(some) == {"posterior", "sample_stats", "observed_data"}
    seeded = [fit_to_inference_data(fit, cohort.stan_data, seed=4) for _ in range(2)]
    np.testing.assert_array_equal(*(_ds(s, "posterior_predictive")["y"].values for s in seeded))


def test_fit_export_rejects_ragged_chains(tmp_path, cohort):
    fit = _fake_fit(tmp_path, cohort)
    sub = tmp_path / "short"
    sub.mkdir()
    short = _fake_fit(sub, cohort, n_draw=3)
    ragged = FitResult(csv_files=[fit.csv_files[0], short.csv_files[0]], output_dir=tmp_path, settings={})
    with pytest.raises(ValueError, match="different numbers of draws"):
        fit_to_inference_data(ragged)


def test_forecast_export_and_netcdf_round_trip(tmp_path):
    pytest.importorskip("h5netcdf")
    targets = pd.DataFrame(
        {"i": [0, 0, 1], "k": [1, 2, 1], "t": [2.0, 2.0, 3.0], "horizon": [1.0, 1.0, 2.0], "y": [30.0, np.nan, 25.0]}
    )
    draws = np.random.default_rng(1).normal(28, 3, (50, 3))
    idata = forecast_to_inference_data(Forecast(draws=draws, targets=targets))
    assert _groups(idata) == {"posterior_predictive", "observed_data", "constant_data"}
    pp = _ds(idata, "posterior_predictive")
    assert pp["y"].shape == (1, 50, 3)
    assert list(pp["target_endpoint"].values) == ["updrs3", "moca", "updrs3"]
    assert np.isnan(_ds(idata, "observed_data")["y"].values[1])
    path = write_posterior(idata, tmp_path / "forecast.nc")
    back = read_posterior(path)
    np.testing.assert_allclose(_ds(back, "posterior_predictive")["y"].values, pp["y"].values)
    np.testing.assert_allclose(_ds(back, "constant_data")["horizon"].values, targets["horizon"])


def test_replicates_sit_on_the_data_when_noise_vanishes(tmp_path):
    """With almost no observation noise, each interior replicate equals its own observation."""
    rng = np.random.default_rng(5)
    theta = draw_prior(rng, 0)
    span = np.array([b - a for a, b in (C.SCALE_BOUNDS[k] for k in C.ENDPOINTS)])
    theta["sigma_obs"] = 1e-5 * span
    quiet = simulate_cohort(10, seed=6, theta=theta)
    idata = fit_to_inference_data(_fake_fit(tmp_path, quiet), quiet.stan_data)
    y = _ds(idata, "observed_data")["y"].values
    y_rep = _ds(idata, "posterior_predictive")["y"].values
    d = quiet.stan_data.data
    k = np.asarray(d["obs_k"]) - 1
    lo, hi = np.asarray(d["Lk"], float)[k], np.asarray(d["Uk"], float)[k]
    inside = (y > lo + 1e-3) & (y < hi - 1e-3)
    assert inside.sum() > 10
    np.testing.assert_allclose(y_rep[0, 0, inside], y[inside], atol=0.05)
