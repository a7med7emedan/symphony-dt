"""pd_kf, the pd_v2 dynamics with innovations integrated out: known answers, Monte Carlo and Stan runs."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest
from scipy.special import expit
from scipy.stats import multivariate_normal

from symphony_dt.calibration import (
    MarginalComparison,
    marginal_comparison,
    pd_kf_prior_design,
    run_sbc,
    sampled_dimension,
)
from symphony_dt.data import (
    conditional_log_likelihood,
    coupling_matrix,
    draw_prior,
    kalman_log_likelihood,
    marginal_step_moments,
    monte_carlo_log_likelihood,
    participant_rates,
    pd_kf_log_likelihood,
    simulate_cohort,
)
from symphony_dt.models import get_model, list_models, model_card, pd_kf, pd_v2


def _cohort(n: int = 8, seed: int = 3):
    return simulate_cohort(n, seed=seed)


def test_kalman_log_likelihood_matches_the_joint_gaussian():
    rng = np.random.default_rng(0)
    F = np.array([[0.9, 0.1], [0.0, 0.8]])
    Q = np.array([[0.2, 0.05], [0.05, 0.1]])
    H = np.array([[1.0, 0.0], [0.5, 1.0]])
    R = np.diag([0.3, 0.4])
    m0 = np.array([0.5, -1.0])
    P0 = np.array([[1.0, 0.2], [0.2, 0.5]])
    T = 4
    # Stack the states, then the observations, as one joint Gaussian.
    mean_x = [m0]
    cov = {(0, 0): P0}
    for t in range(1, T):
        mean_x.append(F @ mean_x[-1])
        cov[(t, t)] = F @ cov[(t - 1, t - 1)] @ F.T + Q
    for t in range(T):
        for s in range(t):
            cov[(t, s)] = np.linalg.matrix_power(F, t - s) @ cov[(s, s)]
            cov[(s, t)] = cov[(t, s)].T
    Sx = np.block([[cov[(t, s)] for s in range(T)] for t in range(T)])
    Hb = np.kron(np.eye(T), H)
    mean_y = Hb @ np.concatenate(mean_x)
    Sy = Hb @ Sx @ Hb.T + np.kron(np.eye(T), R)
    y = rng.multivariate_normal(mean_y, Sy).reshape(T, 2)
    exact = multivariate_normal(mean_y, Sy).logpdf(y.ravel())
    assert kalman_log_likelihood(y, F, Q, H, R, m0, P0) == pytest.approx(exact, rel=1e-10)

    y_missing = y.copy()
    y_missing[1, 0] = np.nan
    y_missing[2] = np.nan
    seen = ~np.isnan(y_missing.ravel())
    exact_missing = multivariate_normal(mean_y[seen], Sy[np.ix_(seen, seen)]).logpdf(y_missing.ravel()[seen])
    assert kalman_log_likelihood(y_missing, F, Q, H, R, m0, P0) == pytest.approx(exact_missing, rel=1e-10)
    with pytest.raises(ValueError, match="observation"):
        kalman_log_likelihood(y, F, Q, H[:, :1], R, m0, P0)


def test_step_moments_are_exact_from_a_known_state():
    rng = np.random.default_rng(1)
    m = np.array([-0.5, 0.2, 1.0])
    r = np.array([0.3, -1.0, 0.1])
    theta = {"c_MM": 0.2, "c_CM": -0.1, "c_CC": 0.3, "c_CN": 0.1, "c_NM": 0.2, "c_NN": -0.2}
    Cm = coupling_matrix(theta)
    sigma_xi = np.array([0.4, 0.2, 0.3])
    dt = 0.5
    mean, cov = marginal_step_moments(m, np.zeros((3, 3)), dt, r, Cm, sigma_xi)
    drive = np.logaddexp(0.0, r + Cm @ expit(m))
    assert mean == pytest.approx(m + dt * drive)
    assert np.diag(cov) == pytest.approx((dt * drive) ** 2 * np.expm1(dt * sigma_xi**2))
    eps = rng.normal(size=(200_000, 3))
    draws = m + dt * drive * np.exp(-0.5 * dt * sigma_xi**2 + np.sqrt(dt) * sigma_xi * eps)
    assert draws.mean(axis=0) == pytest.approx(mean, abs=1e-3)
    assert np.cov(draws.T) == pytest.approx(cov, abs=2e-4)
    with pytest.raises(ValueError, match="non-negative"):
        marginal_step_moments(m, np.zeros((3, 3)), -1.0, r, Cm, sigma_xi)


def test_step_covariance_propagates_like_a_linearised_map():
    rng = np.random.default_rng(2)
    m = np.array([0.0, 0.5, -0.5])
    P = np.diag([0.01, 0.02, 0.015])
    r = np.array([0.5, 0.0, -0.3])
    Cm = coupling_matrix({"c_MM": 0.5, "c_CM": 0.3, "c_CC": -0.2, "c_CN": 0.2, "c_NM": 0.4, "c_NN": 0.1})
    dt = 0.5
    mean, cov = marginal_step_moments(m, P, dt, r, Cm, np.zeros(3))
    s = rng.multivariate_normal(m, P, size=200_000)
    moved = s + dt * np.logaddexp(0.0, r + expit(s) @ Cm.T)
    assert moved.mean(axis=0) == pytest.approx(mean, abs=2e-3)
    assert np.cov(moved.T) == pytest.approx(cov, abs=5e-4)


def test_participant_rates_follow_pd_v2():
    cohort = _cohort()
    data, theta = cohort.stan_data.data, cohort.theta
    rates = participant_rates(data, theta, cohort.latents["b_raw"])
    i = 2
    d = np.asarray(data["dmat"], float)[:, i]
    expected = theta["mu_r"] + theta["Gamma"] @ d + theta["sigma_r"] * cohort.latents["b_raw"][:, i]
    assert rates[:, i] == pytest.approx(expected)
    with pytest.raises(ValueError, match="b_raw"):
        participant_rates(data, theta, np.zeros((3, 2)))


def test_filter_equals_pd_v2_without_process_noise():
    cohort = _cohort()
    theta = {**cohort.theta, "sigma_xi": np.zeros(3)}
    lat = cohort.latents
    data = cohort.stan_data.data
    kf = pd_kf_log_likelihood(data, theta, lat["s0"], lat["b_raw"])
    exact = conditional_log_likelihood(data, theta, lat["s0"], lat["b_raw"], lat["eps"])
    assert kf == pytest.approx(exact, abs=1e-10)
    assert np.all(np.isfinite(kf))


def test_conditional_likelihood_ignores_innovations_without_process_noise():
    cohort = _cohort()
    lat = cohort.latents
    data = cohort.stan_data.data
    eps = np.stack([lat["eps"], lat["eps"] + 3.0])
    still = {**cohort.theta, "sigma_xi": np.zeros(3)}
    lp = conditional_log_likelihood(data, still, lat["s0"], lat["b_raw"], eps)
    assert lp.shape == (2, data["N"])
    assert lp[0] == pytest.approx(lp[1])
    moving = {**cohort.theta, "sigma_xi": np.full(3, 0.5)}
    lp = conditional_log_likelihood(data, moving, lat["s0"], lat["b_raw"], eps)
    assert not np.allclose(lp[0], lp[1])
    one = conditional_log_likelihood(data, moving, lat["s0"], lat["b_raw"], lat["eps"])
    assert one == pytest.approx(lp[0])


@pytest.mark.parametrize(("sigma", "tolerance"), [(0.15, 0.05), (0.4, 0.25)])
def test_filter_matches_the_monte_carlo_marginal(sigma, tolerance):
    theta = draw_prior(np.random.default_rng(9), 0)
    theta.update(sigma_xi=np.full(3, sigma), mu_r=np.array([-0.5, -1.0, -1.0]), sigma_obs=np.array([8.0, 2.5, 5.0]))
    cohort = simulate_cohort(8, seed=5, theta=theta)
    lat = cohort.latents
    data = cohort.stan_data.data
    kf = pd_kf_log_likelihood(data, theta, lat["s0"], lat["b_raw"])
    mc = monte_carlo_log_likelihood(data, theta, lat["s0"], lat["b_raw"], np.random.default_rng(0), n_draws=8000)
    assert np.max(np.abs(kf - mc)) < tolerance


def test_filter_rejects_unsorted_scores():
    cohort = _cohort(n=3)
    data = dict(cohort.stan_data.data)
    i = next(j for j in range(3) if data["obs_count"][j] > 3 and data["K"][j] > 0)
    start = data["obs_start"][i]
    nodes = list(data["obs_node"])
    span = slice(start, start + data["obs_count"][i])
    nodes[span] = nodes[span][::-1]
    data["obs_node"] = nodes
    with pytest.raises(ValueError, match="sorted by node"):
        pd_kf_log_likelihood(data, cohort.theta, cohort.latents["s0"], cohort.latents["b_raw"])


def test_sampled_dimension_counts_the_innovations():
    data = _cohort(n=5).stan_data.data
    kf = sampled_dimension(data, "pd_kf")
    assert kf == 37 + 6 * 5
    assert sampled_dimension(data, "pd_v2") == kf + 3 * data["n_steps"]
    with pytest.raises(ValueError, match="pd_v2 or pd_kf"):
        sampled_dimension(data, "pd_bb")


def test_comparison_markdown_has_one_row_per_model():
    import pandas as pd

    summary = pd.DataFrame(
        [["pd_v2", 100, 2.0, 50.0, 25.0, 1.01, 0, 30, 0.9], ["pd_kf", 60, 1.0, 80.0, 80.0, 1.0, 0, 30, 0.87]],
        columns=[
            "model",
            "sampled_dimension",
            "wall_seconds",
            "min_ess_bulk",
            "min_ess_bulk_per_second",
            "max_rhat",
            "divergences",
            "n_globals",
            "coverage",
        ],
    )
    text = MarginalComparison(summary=summary, parameters=pd.DataFrame()).to_markdown()
    assert text.count("\n") == 4 and "pd_kf" in text


def test_pd_kf_is_registered_beside_an_unchanged_pd_v2():
    assert {"pd_v2", "pd_kf"} <= set(list_models())
    spec = get_model("pd_kf")
    assert spec.validation == "EXPERIMENTAL"
    assert hashlib.sha256(spec.program().read_bytes()).hexdigest() == pd_kf.MODEL_SHA256
    assert "EXPERIMENTAL" in model_card("pd_kf")
    assert pd_v2.verify()["model.stan"] == pd_v2.MODEL_SHA256
    text = spec.program().read_text()
    assert "matrix[3, n_steps] eps" not in text


def test_sbc_design_draws_truth_and_data():
    design = pd_kf_prior_design(n_participants=6)
    data, truth = design.generator(np.random.default_rng(0))
    assert {"mu_r.1", "sigma_xi.3", "c_NN"} <= set(truth)
    assert data.data["N"] == 6


def _log_prob(model, data: dict, params: dict, path) -> float:
    path.write_text(json.dumps(data))
    return float(model.log_prob(params=params, data=str(path), jacobian=False)["lp__"].iloc[0])


@pytest.mark.slow
def test_stan_filter_matches_python(tmp_path):
    from symphony_dt.models import compile_model

    model = compile_model("pd_kf")
    cohort = _cohort(n=6, seed=4)
    data = dict(cohort.stan_data.data)
    params = {k: np.asarray(v).tolist() for k, v in cohort.theta.items()}
    params["s0"] = cohort.latents["s0"].tolist()
    params["b_raw"] = cohort.latents["b_raw"].tolist()
    full = _log_prob(model, {**data, "prior_only": 0}, params, tmp_path / "full.json")
    prior = _log_prob(model, {**data, "prior_only": 1}, params, tmp_path / "prior.json")
    expected = pd_kf_log_likelihood(data, cohort.theta, cohort.latents["s0"], cohort.latents["b_raw"]).sum()
    assert full - prior == pytest.approx(expected, rel=1e-6)


@pytest.mark.slow
def test_marginal_comparison_runs_both_models(tmp_path):
    cohort = _cohort(n=15, seed=8)
    result = marginal_comparison(
        cohort.stan_data, cohort.truth(), chains=2, iter_warmup=150, iter_sampling=100, seed=3, output_root=tmp_path
    )
    table = result.summary.set_index("model")
    assert list(table.index) == ["pd_v2", "pd_kf"]
    assert table.loc["pd_kf", "sampled_dimension"] < table.loc["pd_v2", "sampled_dimension"]
    assert (table["n_globals"] > 20).all()
    assert table["coverage"].between(0, 1).all()
    assert set(result.parameters["model"]) == {"pd_v2", "pd_kf"}


@pytest.mark.slow
def test_pd_kf_sbc_smoke(tmp_path):
    design = pd_kf_prior_design(
        n_participants=10,
        chains=2,
        iter_warmup=150,
        iter_sampling=100,
        require_gates=False,
        output_root=str(tmp_path),
    )
    result = run_sbc(design, n_replicates=3, seed=5)
    assert result.failed == []
    assert len(result.ranks) == 3
    values = result.ranks.drop(columns="replicate").to_numpy()
    assert np.all((values >= 0) & (values <= design.rank_draws))
