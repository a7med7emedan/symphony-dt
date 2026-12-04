"""pd_grm, the item-level motor model: known answers, simulated truth, registry and a Stan smoke run."""

from __future__ import annotations

import hashlib
import re

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.special import expit

from symphony_dt.calibration import pd_grm_prior_design, run_sbc
from symphony_dt.data import (
    PD_GRM_PRIOR,
    UPDRS3_CATEGORIES,
    UPDRS3_ITEMS,
    StanData,
    draw_grm_prior,
    draw_item_prior,
    grm_category_probabilities,
    grm_expected_score,
    grm_item_information,
    grm_item_parameters,
    grm_sum_score_pmf,
    item_stan_data,
    simulate_discrete_cohort,
    simulate_item_cohort,
)
from symphony_dt.models import get_model, list_models, model_card, pd_grm, pd_v2

THRESHOLDS = np.array([[-1.5, -0.2, 0.9, 2.4], [-0.5, 0.0, 0.5, 1.0], [0.3, 1.1, 2.0, 3.7]])
ALPHA = np.array([0.7, 1.4, 2.2])


def test_two_categories_reduce_to_the_two_parameter_logistic():
    eta = np.linspace(-3, 3, 13)
    probs = grm_category_probabilities(eta, 1.7, [0.4])
    assert probs.shape == (13, 2)
    assert probs[:, 1] == pytest.approx(expit(1.7 * (eta - 0.4)))
    info = grm_item_information(eta, 1.7, [0.4])
    p = expit(1.7 * (eta - 0.4))
    assert info == pytest.approx(1.7**2 * p * (1 - p))


def test_category_probabilities_known_answers():
    eta = np.array([-2.0, 0.0, 0.9, 4.0])
    probs = grm_category_probabilities(eta, ALPHA, THRESHOLDS)
    assert probs.shape == (4, 3, 5)
    assert probs.sum(axis=-1) == pytest.approx(np.ones((4, 3)))
    assert np.all(probs >= 0)
    # At eta equal to a threshold, the chance of reaching that category is one half.
    at = grm_category_probabilities(0.9, ALPHA[0], THRESHOLDS[0])
    assert at[3:].sum() == pytest.approx(0.5)
    cum = expit(ALPHA[:, None] * (eta[:, None, None] - THRESHOLDS))
    assert grm_expected_score(eta, ALPHA, THRESHOLDS) == pytest.approx(cum.sum(axis=-1))
    with pytest.raises(ValueError, match="increasing"):
        grm_category_probabilities(0.0, 1.0, [0.5, 0.2])
    with pytest.raises(ValueError, match="alpha"):
        grm_category_probabilities(0.0, -1.0, [0.5, 1.0])


def test_item_information_matches_the_numerical_fisher_information():
    eta = np.linspace(-3, 5, 17)
    info = grm_item_information(eta, ALPHA, THRESHOLDS)
    step = 1e-5
    up = grm_category_probabilities(eta + step, ALPHA, THRESHOLDS)
    down = grm_category_probabilities(eta - step, ALPHA, THRESHOLDS)
    mid = grm_category_probabilities(eta, ALPHA, THRESHOLDS)
    dprob = (up - down) / (2 * step)
    numeric = np.sum(dprob**2 / mid, axis=-1)
    assert info == pytest.approx(numeric, rel=1e-5)
    # The information also equals minus the expected second derivative of the log probability.
    d2 = (np.log(up) - 2 * np.log(mid) + np.log(down)) / step**2
    assert info == pytest.approx(-np.sum(mid * d2, axis=-1), rel=1e-3, abs=1e-6)


def test_sum_score_pmf_known_answers():
    thr = np.zeros((6, 1))
    pmf = grm_sum_score_pmf(0.8, 1.3, thr)
    assert pmf == pytest.approx(stats.binom(6, expit(1.3 * 0.8)).pmf(np.arange(7)))
    pmf = grm_sum_score_pmf(0.5, ALPHA, THRESHOLDS)
    assert len(pmf) == 3 * 4 + 1
    assert pmf.sum() == pytest.approx(1.0)
    assert pmf @ np.arange(13) == pytest.approx(grm_expected_score(0.5, ALPHA, THRESHOLDS).sum())
    rng = np.random.default_rng(1)
    probs = grm_category_probabilities(0.5, ALPHA, THRESHOLDS)
    draws = np.stack([rng.choice(5, size=40_000, p=row) for row in probs]).sum(axis=0)
    freq = np.bincount(draws, minlength=13) / len(draws)
    assert np.abs(freq - pmf).max() < 0.01
    with pytest.raises(ValueError, match="single"):
        grm_sum_score_pmf(np.array([0.0, 1.0]), ALPHA, THRESHOLDS)


def test_item_parameters_transform():
    delta = np.array([0.5, -0.5])
    gaps = np.array([[1.0, 2.0, 1.0], [0.5, 0.5, 0.5]])
    alpha, thr = grm_item_parameters(delta, [0.0, np.log(2.0)], gaps)
    assert alpha == pytest.approx([1.0, 2.0])
    assert thr.mean(axis=1) == pytest.approx(delta)
    assert np.diff(thr, axis=1) == pytest.approx(gaps)
    with pytest.raises(ValueError, match="positive"):
        grm_item_parameters(delta, [0.0, 0.0], -gaps)
    with pytest.raises(ValueError, match="same number"):
        grm_item_parameters(delta, [0.0], gaps)


def test_item_prior_sums_to_zero_with_the_stan_marginal_spread():
    rng = np.random.default_rng(4)
    draws = [draw_item_prior(rng, 8, 5) for _ in range(4000)]
    delta = np.array([d["delta"] for d in draws])
    assert np.abs(delta.sum(axis=1)).max() < 1e-12
    # A sum_to_zero_vector with a normal(0, s) prior has marginal variance s^2 (1 - 1 / J).
    assert delta[:, 0].var() == pytest.approx(PD_GRM_PRIOR["delta_sd"] ** 2 * (1 - 1 / 8), rel=0.08)
    assert draws[0]["beta_gap"].shape == (8, 3) and np.all(draws[0]["beta_gap"] > 0)
    theta = draw_grm_prior(rng)
    assert theta["phi"].shape == (2,) and theta["delta"].shape == (UPDRS3_ITEMS,)
    with pytest.raises(ValueError, match="at least"):
        draw_item_prior(rng, 1, 5)


def _stan_data_names(path) -> set[str]:
    text = path.read_text()
    block = text.split("\ndata {", 1)[1].split("\n}", 1)[0]
    names = set()
    for line in block.splitlines():
        code = line.split("//")[0].strip()
        if code.endswith(";"):
            names.add(re.findall(r"(\w+)\s*;", code)[0])
    return names


def test_simulated_block_matches_the_stan_data_block():
    cohort = simulate_item_cohort(25, seed=4, share_missing=0.3)
    data = cohort.stan_data.data
    assert set(data) == _stan_data_names(pd_grm.HERE / "model.stan")
    k = np.asarray(data["obs_k"])
    counts = np.asarray(data["obs_item_count"])
    assert np.all(counts[k != 1] == 0) and np.all(counts[k == 1] >= 1) and np.any(counts[k == 1] < UPDRS3_ITEMS)
    assert counts.sum() == data["n_item_obs"] == len(data["item_y"])
    assert data["obs_item_start"] == np.concatenate([[0], np.cumsum(counts)[:-1]]).tolist()
    table = cohort.item_table()
    sums = table.groupby("obs")["score"].sum()
    assert np.asarray(data["y"])[sums.index] == pytest.approx(sums.to_numpy())
    assert table["score"].between(0, UPDRS3_CATEGORIES - 1).all()
    assert 0.2 < 1 - len(table) / (int((k == 1).sum()) * UPDRS3_ITEMS) < 0.4
    assert {"delta[1]", "log_alpha[33]", "beta_gap[2,3]", "phi[2]"} <= set(cohort.truth())


def test_simulated_items_follow_the_graded_response_model():
    theta = draw_grm_prior(np.random.default_rng(8), n_items=6)
    cohort = simulate_item_cohort(500, seed=9, theta=theta)
    alpha, thr = grm_item_parameters(theta["delta"], theta["log_alpha"], theta["beta_gap"])
    eta = cohort.latents["motor_eta"]
    scores = cohort.latents["item_scores"]
    probs = grm_category_probabilities(eta, alpha, thr)
    expected = probs.sum(axis=0)
    observed = np.stack([np.bincount(scores[:, j], minlength=5) for j in range(6)])
    keep = expected > 5
    chi2 = float((((observed - expected) ** 2)[keep] / expected[keep]).sum())
    dof = int(keep.sum()) - 6
    assert stats.chi2(dof).sf(chi2) > 1e-3


def test_item_stan_data_checks_its_input():
    block = simulate_discrete_cohort(5, seed=2).stan_data
    k = np.asarray(block.data["obs_k"])
    motor = np.flatnonzero(k == 1)
    items = pd.DataFrame({"obs": np.repeat(motor, 3), "item": np.tile([1, 2, 3], len(motor)), "score": 1})
    out = item_stan_data(block, items, n_items=3, n_cat=5)
    assert set(out.data) == _stan_data_names(pd_grm.HERE / "model.stan")
    assert out.data["Uk"][0] == 12 and np.all(np.asarray(out.data["y"])[motor] == 3)
    assert out.audit["pd_grm"]["share_missing"] == 0.0
    assert out.data["delta_prior_sd"] == PD_GRM_PRIOR["delta_sd"]
    with pytest.raises(ValueError, match="motor rows have no"):
        item_stan_data(block, items.iloc[3:], n_items=3)
    with pytest.raises(ValueError, match="only attach to motor"):
        item_stan_data(block, pd.concat([items, items.iloc[:1].assign(obs=int(np.flatnonzero(k != 1)[0]))]), n_items=3)
    with pytest.raises(ValueError, match="scored twice"):
        item_stan_data(block, pd.concat([items, items.iloc[:1]]), n_items=3)
    with pytest.raises(ValueError, match="scores must"):
        item_stan_data(block, items.assign(score=5), n_items=3)
    with pytest.raises(ValueError, match="item numbers"):
        item_stan_data(block, items.assign(item=4), n_items=3)
    with pytest.raises(ValueError, match="lacks columns"):
        item_stan_data(block, items.drop(columns="score"))
    with pytest.raises(ValueError, match="outside"):
        item_stan_data(StanData(block.data), items.assign(obs=10_000), n_items=3)


def test_pd_grm_is_registered_beside_an_unchanged_pd_v2():
    assert {"pd_v2", "pd_grm"} <= set(list_models())
    spec = get_model("pd_grm")
    assert spec.validation == "EXPERIMENTAL"
    assert hashlib.sha256(spec.program().read_bytes()).hexdigest() == pd_grm.MODEL_SHA256
    assert "EXPERIMENTAL" in model_card("pd_grm") and "Samejima" in model_card("pd_grm")
    assert pd_v2.verify()["model.stan"] == pd_v2.MODEL_SHA256


def test_sbc_design_draws_truth_and_data():
    design = pd_grm_prior_design(n_participants=10, n_items=4, share_missing=0.2)
    data, truth = design.generator(np.random.default_rng(0))
    assert {"delta.4", "log_alpha.1", "beta_gap.4.3", "phi.2", "mu_r.2"} <= set(truth)
    assert data.data["N"] == 10 and data.data["J"] == 4


@pytest.mark.slow
def test_pd_grm_compiles_and_fits(tmp_path):
    from symphony_dt.fit import fit
    from symphony_dt.models import compile_model

    assert compile_model("pd_grm").exe_file
    cohort = simulate_item_cohort(20, seed=11, n_items=8, share_missing=0.25)
    result = fit(
        cohort.stan_data, model="pd_grm", chains=2, iter_warmup=150, iter_sampling=100, seed=3, output_dir=tmp_path
    )
    assert {"delta.8", "alpha.1", "beta.8.4", "phi.2"} <= set(result.columns())
    assert np.all(np.isfinite(result.draws("lp__")))
    delta = np.column_stack([np.ravel(result.draws(f"delta.{j}")) for j in range(1, 9)])
    assert np.abs(delta.sum(axis=1)).max() < 1e-6
    beta = np.column_stack([np.ravel(result.draws(f"beta.3.{c}")) for c in range(1, 5)])
    assert np.all(np.diff(beta, axis=1) > 0)


@pytest.mark.slow
def test_pd_grm_sbc_smoke(tmp_path):
    design = pd_grm_prior_design(
        n_participants=10,
        n_items=5,
        share_missing=0.2,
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
    assert {"delta.1", "log_alpha.5", "beta_gap.2.1"} <= set(result.ranks.columns)
