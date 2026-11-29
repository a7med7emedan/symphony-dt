"""Power-scaling sensitivity: distance, weights, known conjugate answers, ArviZ and pd_v2 priors."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from symphony_dt import constants as C
from symphony_dt.data import draw_prior, simulate_cohort
from symphony_dt.evaluate import (
    PD_V2_PRIOR_BLOCKS,
    cjs_distance,
    fit_log_likelihood,
    pd_v2_global_columns,
    pd_v2_log_prior,
    pd_v2_powerscale_sensitivity,
    powerscale_log_weights,
    powerscale_moments,
    powerscale_sensitivity,
)
from tests.test_lfo import _params_frame


def _conjugate(n_obs: int, prior_mean: float, prior_sd: float, data_mean: float, n_draw: int = 4000, seed: int = 0):
    """Exact posterior draws of a normal mean with unit noise, with their log prior and log likelihood."""
    rng = np.random.default_rng(seed)
    y = data_mean + rng.standard_normal(n_obs)
    y = y - y.mean() + data_mean
    prec = 1 / prior_sd**2 + n_obs
    mean = (prior_mean / prior_sd**2 + y.sum()) / prec
    theta = mean + rng.standard_normal(n_draw) / np.sqrt(prec)
    log_prior = stats.norm.logpdf(theta, prior_mean, prior_sd)
    log_lik = stats.norm.logpdf(y[None, :], theta[:, None], 1.0)
    return theta, log_prior, log_lik, y


def test_cjs_distance_is_zero_for_equal_weights_and_grows_with_the_shift():
    x = np.random.default_rng(1).standard_normal(2000)
    assert cjs_distance(x, np.ones_like(x)) == pytest.approx(0.0, abs=1e-7)
    shifts = [cjs_distance(x, np.exp(t * x)) for t in (0.05, 0.2, 0.5, 1.0)]
    assert all(0 < a < b <= 1 for a, b in itertools.pairwise(shifts))


def test_cjs_distance_rejects_bad_input():
    with pytest.raises(ValueError, match="same length"):
        cjs_distance([1.0, 2.0], [1.0])
    with pytest.raises(ValueError, match="non-negative"):
        cjs_distance([1.0, 2.0], [1.0, -1.0])


def test_power_scaled_weights_at_alpha_one_are_equal():
    res = powerscale_log_weights(np.random.default_rng(2).standard_normal(400), 1.0)
    np.testing.assert_allclose(res.weights[:, 0], 1 / 400)
    with pytest.raises(ValueError, match="positive"):
        powerscale_log_weights(np.zeros(100), 0.0)


@pytest.mark.parametrize("alpha", [0.5, 2.0])
def test_moments_match_the_exact_power_scaled_conjugate_posterior(alpha):
    """Scaling a N(m, s^2) prior by alpha gives N(m, s^2 / alpha); scaling n unit-noise terms gives n alpha."""
    n, m, s = 10, 1.0, 0.5
    theta, log_prior, log_lik, y = _conjugate(n, m, s, data_mean=0.0, n_draw=20000)
    for comp, prior_prec, data_prec in (
        (log_prior, alpha / s**2, n),
        (log_lik, 1 / s**2, alpha * n),
    ):
        table = powerscale_moments({"theta": theta}, comp, alphas=[alpha])
        prec = prior_prec + data_prec
        mean = (prior_prec * m + data_prec * y.mean()) / prec
        row = table.iloc[0]
        assert row["reliable"]
        assert row["mean"] == pytest.approx(mean, abs=0.01)
        assert row["sd"] == pytest.approx(1 / np.sqrt(prec), rel=0.03)


def test_sensitivity_diagnoses_the_three_textbook_cases():
    """A vague prior with much data, a strong prior with little data, and a strong prior far from the data."""
    vague = powerscale_sensitivity({"theta": _conjugate(100, 0.0, 10.0, 0.0)[0]}, *_conjugate(100, 0.0, 10.0, 0.0)[1:3])
    strong = powerscale_sensitivity({"theta": _conjugate(1, 0.0, 0.1, 0.0)[0]}, *_conjugate(1, 0.0, 0.1, 0.0)[1:3])
    conflict = powerscale_sensitivity({"theta": _conjugate(10, 0.0, 0.3, 4.0)[0]}, *_conjugate(10, 0.0, 0.3, 4.0)[1:3])
    assert vague.table.loc["theta", "prior"] < 0.05 < vague.table.loc["theta", "likelihood"]
    assert vague.table.loc["theta", "diagnosis"] == "no flag"
    assert strong.table.loc["theta", "diagnosis"] == "potential strong prior or weak likelihood"
    assert conflict.table.loc["theta", "diagnosis"] == "potential prior-data conflict"
    assert vague.flagged.empty and len(conflict.flagged) == 1
    assert vague.reliable and len(vague.pareto_k) == 4
    assert "| theta |" in conflict.to_markdown()


def test_sensitivity_with_one_component_and_bad_input():
    theta, log_prior, _, _ = _conjugate(5, 0.0, 1.0, 0.0)
    only = powerscale_sensitivity(theta, log_prior=log_prior)
    assert np.isnan(only.table["likelihood"]).all()
    assert only.table["diagnosis"].tolist() == [""]
    with pytest.raises(ValueError, match="log_prior, log_lik or both"):
        powerscale_sensitivity(theta)
    with pytest.raises(ValueError, match="alphas"):
        powerscale_sensitivity(theta, log_prior, alphas=(1.01, 0.99))
    with pytest.raises(ValueError, match="draws"):
        powerscale_sensitivity(theta, log_prior[:10])


def test_sensitivity_matches_arviz_on_eight_schools():
    az = pytest.importorskip("arviz")
    azs = pytest.importorskip("arviz_stats")
    xr = pytest.importorskip("xarray")
    data = az.load_arviz_data("centered_eight")
    mu, tau = data.posterior["mu"], data.posterior["tau"]
    log_prior = xr.Dataset(
        {
            "mu": xr.apply_ufunc(lambda v: stats.norm.logpdf(v, 0, 5), mu),
            "tau": xr.apply_ufunc(lambda v: stats.halfcauchy.logpdf(v, scale=5), tau),
        }
    )
    data["log_prior"] = xr.DataTree(log_prior)
    ref = azs.psense_summary(data, var_names=["mu", "tau"], round_to=6)
    ours = powerscale_sensitivity(
        {"mu": mu.to_numpy().ravel(), "tau": tau.to_numpy().ravel()},
        (log_prior["mu"] + log_prior["tau"]).to_numpy().ravel(),
        data.log_likelihood["obs"].to_numpy().reshape(-1, 8),
    )
    # ArviZ smooths both tails of the weights with a tail-ESS relative efficiency; the rest is identical.
    np.testing.assert_allclose(ours.table[["prior", "likelihood"]], ref[["prior", "likelihood"]], atol=2e-3)
    assert ours.table.loc["mu", "diagnosis"] == "potential prior-data conflict"
    assert ours.table.loc["tau", "diagnosis"] == "potential strong prior or weak likelihood"


def _prior_frame(cohort, n_draw: int, seed: int) -> pd.DataFrame:
    """Global parameters drawn from the pd_v2 prior, with the cohort's true latents in every row."""
    rng = np.random.default_rng(seed)
    base = _params_frame(cohort, copies=n_draw)
    for s in range(n_draw):
        theta = draw_prior(rng, 1)
        theta["sigma_obs"] = np.asarray(cohort.theta["sigma_obs"], float) * (1 + 0.1 * rng.random(3))
        row = _params_frame(type("Cohort", (), {"theta": theta, "latents": cohort.latents})(), copies=1)
        cols = [c for c in row.columns if c in pd_v2_global_columns(cohort.stan_data)]
        base.loc[s, cols] = row.loc[0, cols].to_numpy(float)
    return base


@pytest.fixture(scope="module")
def pd_cohort():
    return simulate_cohort(8, seed=3, n_pathway=1)


def test_pd_v2_log_prior_matches_the_declared_densities(pd_cohort):
    d = pd_cohort.stan_data.data
    frame = _params_frame(pd_cohort, copies=2)
    th = pd_cohort.theta
    span = np.array([C.SCALE_BOUNDS[k][1] - C.SCALE_BOUNDS[k][0] for k in C.ENDPOINTS], float)
    expected = (
        stats.norm.logpdf(th["mu_r"], d["mu_r_prior_mean"], d["mu_r_prior_sd"]).sum()
        + stats.norm.logpdf(th["Gamma"], 0, 0.5).sum()
        + stats.norm.logpdf(th["Amat"], 0, 0.25).sum()
        + sum(stats.norm.logpdf(th[c], 0, 0.25) for c in ("c_MM", "c_CM", "c_CC", "c_CN", "c_NM", "c_NN"))
        + stats.halfnorm.logpdf(th["sigma_r"], scale=0.5).sum()
        + stats.halfnorm.logpdf(th["sigma_xi"], scale=0.15).sum()
        + stats.norm.logpdf(th["a"], d["a_prior_mean"], d["a_prior_sd"]).sum()
        + stats.lognorm.logpdf(th["b"], 0.5).sum()
        + stats.halfnorm.logpdf(th["sigma_obs"], scale=0.1 * span).sum()
        + stats.norm.logpdf(th["kappa"], 0, 0.5).sum()
        + stats.norm.logpdf(th["lambda_ledd"], 0, 0.5)
    )
    np.testing.assert_allclose(pd_v2_log_prior(frame, pd_cohort.stan_data), expected)
    parts = sum(pd_v2_log_prior(frame, d, blocks=[b]) for b in PD_V2_PRIOR_BLOCKS)
    np.testing.assert_allclose(parts, expected)
    assert len(pd_v2_global_columns(d)) == 7 * 3 + 9 + 3 + 6 + 1
    assert len(pd_v2_global_columns(d, blocks=["sigma_xi"])) == 3
    with pytest.raises(KeyError, match="unknown prior block"):
        pd_v2_log_prior(frame, d, blocks=["s0"])
    with pytest.raises(KeyError, match="lack columns"):
        pd_v2_log_prior(frame.drop(columns="kappa.2"), d)


def test_pd_v2_sensitivity_joins_the_prior_and_the_likelihood(pd_cohort):
    frame = _prior_frame(pd_cohort, 200, seed=7)
    d = pd_cohort.stan_data
    result = pd_v2_powerscale_sensitivity(frame, d, prior_blocks=["sigma_xi"], variables=["sigma_xi.1", "mu_r.1"])
    log_lik, _ = fit_log_likelihood(frame, d)
    direct = powerscale_sensitivity(
        frame[["sigma_xi.1", "mu_r.1"]], pd_v2_log_prior(frame, d, blocks=["sigma_xi"]), log_lik.sum(axis=1)
    )
    pd.testing.assert_frame_equal(result.table, direct.table)
    full = pd_v2_powerscale_sensitivity(frame, d)
    assert list(full.table.index) == pd_v2_global_columns(d)
    assert np.isfinite(full.table["prior"]).all()
