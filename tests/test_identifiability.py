"""Identifiability report: conjugate known answers, z-scores, the pd_v2 prior, flags and outputs."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from symphony_dt.calibration import (
    identifiability_report,
    pd_v2_prior_draws,
    posterior_contraction,
    posterior_z_score,
)


def _conjugate(n_obs, tau=1.0, sigma=2.0, draws=40000, seed=0):
    """Normal prior and likelihood with known variance: the exact posterior and its contraction."""
    rng = np.random.default_rng(seed)
    post_var = 1.0 / (1.0 / tau**2 + n_obs / sigma**2)
    prior = rng.normal(0.0, tau, draws)
    post = rng.normal(0.3, np.sqrt(post_var), draws)
    return prior, post, 1.0 - post_var / tau**2


@pytest.mark.parametrize("n_obs", [0, 1, 4, 100])
def test_contraction_matches_the_conjugate_answer(n_obs):
    prior, post, expected = _conjugate(n_obs)
    assert posterior_contraction(prior, post) == pytest.approx(expected, abs=0.03)


def test_contraction_edge_cases():
    assert np.isnan(posterior_contraction(np.ones(10), np.arange(10.0)))
    assert posterior_contraction([0.0, 1.0], [0.0, 2.0]) == pytest.approx(-3.0)
    with pytest.raises(ValueError, match="two"):
        posterior_contraction([1.0], [1.0, 2.0])


def test_z_score_known_answer():
    rng = np.random.default_rng(2)
    post = rng.normal(5.0, 0.5, 50000)
    assert posterior_z_score(post, 4.0) == pytest.approx(2.0, abs=0.05)
    assert posterior_z_score(post.reshape(-1, 4), 5.0) == pytest.approx(0.0, abs=0.05)
    assert np.isnan(posterior_z_score(np.full(5, 1.0), 1.0))


def test_pd_v2_prior_draws_follow_the_stan_priors():
    prior = pd_v2_prior_draws(20000, seed=3)
    assert len(prior) == 37
    assert {"mu_r[1]", "Gamma[2,3]", "c_MM", "sigma_xi[3]", "lambda_ledd"} <= set(prior)
    assert not any(name.startswith("Amat") for name in prior)
    assert np.std(prior["Gamma[1,2]"]) == pytest.approx(0.5, rel=0.03)
    # A half-normal with scale s has sd s * sqrt(1 - 2 / pi).
    assert np.std(prior["sigma_xi[1]"]) == pytest.approx(0.15 * np.sqrt(1 - 2 / np.pi), rel=0.03)
    assert (prior["sigma_xi[2]"] >= 0).all()
    with pytest.raises(ValueError, match="n_draws"):
        pd_v2_prior_draws(1)


def test_report_flags_weak_and_off_truth_parameters():
    rng = np.random.default_rng(4)
    prior = {"strong": rng.normal(0, 1, 4000), "weak": rng.normal(0, 1, 4000), "biased": rng.normal(0, 1, 4000)}
    posterior = {
        "strong": rng.normal(0.0, 0.1, 4000),
        "weak": rng.normal(0.0, 0.98, 4000),
        "biased": rng.normal(1.0, 0.1, 4000),
    }
    truth = {"strong": 0.02, "weak": 0.0, "biased": 0.0}
    report = identifiability_report(posterior, prior, truth)
    flags = report.table.set_index("parameter")["flag"]
    assert flags["strong"] == ""
    assert flags["weak"] == "weak"
    assert flags["biased"] == "off truth"
    assert list(report.flagged()["parameter"]) == ["weak", "biased"]
    both = identifiability_report({"x": rng.normal(5, 0.99, 4000)}, {"x": rng.normal(0, 1, 4000)}, {"x": 0.0})
    assert both.table["flag"].iloc[0] == "weak; off truth"


def test_report_reads_a_fit_result_by_csv_name():
    rng = np.random.default_rng(5)

    class FakeFit:
        def draws(self, name):
            assert name == "Gamma.2.3"
            return rng.normal(0, 0.05, (1000, 4))

    report = identifiability_report(FakeFit(), {"Gamma[2,3]": rng.normal(0, 0.5, 4000)})
    row = report.table.iloc[0]
    assert row["contraction"] == pytest.approx(1 - 0.05**2 / 0.5**2, abs=0.01)
    assert np.isnan(row["z"])


def test_bad_input():
    prior = {"a": np.arange(10.0)}
    with pytest.raises(ValueError, match="no posterior draws"):
        identifiability_report({}, prior)
    with pytest.raises(ValueError, match="weak"):
        identifiability_report({"a": np.arange(10.0)}, prior, weak=1.5)
    with pytest.raises(ValueError, match="z_limit"):
        identifiability_report({"a": np.arange(10.0)}, prior, z_limit=0)
    with pytest.raises(ValueError, match="no parameters"):
        identifiability_report({}, {})


def test_markdown_and_plots():
    rng = np.random.default_rng(6)
    prior = {"a": rng.normal(0, 1, 2000), "b": rng.normal(0, 1, 2000)}
    post = {"a": rng.normal(0, 0.2, 2000), "b": rng.normal(0, 0.99, 2000)}
    report = identifiability_report(post, prior)
    md = report.to_markdown()
    assert md.splitlines()[0] == "| parameter | prior sd | posterior sd | contraction | z | flag |"
    assert "| b |" in md and "weak" in md
    ax = report.plot()
    assert ax.get_xlabel() == "Contraction"
    with_truth = identifiability_report(post, prior, {"a": 0.0, "b": 0.0})
    ax = with_truth.plot()
    assert ax.get_ylabel() == "Posterior z-score"
