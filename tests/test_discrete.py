"""pd_bb, the discrete observation model: known answers, simulated truth, registry and a Stan smoke run."""

from __future__ import annotations

import hashlib
import re

import numpy as np
import pytest
from scipy import stats
from scipy.special import expit

from symphony_dt import constants as C
from symphony_dt.calibration import pd_bb_prior_design, run_sbc
from symphony_dt.data import (
    PD_BB_PRIOR,
    StanData,
    beta_binomial_moments,
    discrete_stan_data,
    draw_discrete_prior,
    practice_weights,
    simulate_cohort,
    simulate_discrete_cohort,
)
from symphony_dt.models import get_model, list_models, model_card, pd_bb, pd_v2


def _toy_block() -> dict:
    # One participant, three visits at 0, 0.5 and 1.5 years. MoCA at all three, UPDRS-III at the first.
    return {
        "N": 1,
        "K": [2],
        "step_start": [0],
        "h": [0.5, 1.0],
        "obs_start": [0],
        "obs_count": [4],
        "obs_node": [1, 1, 2, 3],
        "obs_k": [1, 2, 2, 2],
    }


def test_beta_binomial_moments_match_scipy():
    for p, phi, n in [(0.2, 5.0, 30), (0.7, 40.0, 132), (0.05, 0.8, 69)]:
        mean, var = beta_binomial_moments(p, phi, n)
        ref = stats.betabinom(n, p * phi, (1 - p) * phi)
        assert mean == pytest.approx(ref.mean())
        assert var == pytest.approx(ref.var())


def test_beta_binomial_tends_to_binomial_as_precision_grows():
    _, var = beta_binomial_moments(0.3, 1e9, 30)
    assert var == pytest.approx(30 * 0.3 * 0.7, rel=1e-6)
    with pytest.raises(ValueError, match="phi"):
        beta_binomial_moments(0.3, 0.0, 30)
    with pytest.raises(ValueError, match="p must"):
        beta_binomial_moments(1.2, 1.0, 30)


def test_practice_weights_known_answer():
    w = practice_weights(_toy_block(), tau_years=1.0)
    assert w == pytest.approx([0.0, 0.0, np.exp(-0.5), np.exp(-1.0)])
    w2 = practice_weights(_toy_block(), tau_years=2.0)
    assert w2[2] == pytest.approx(np.exp(-0.25)) and w2[3] == pytest.approx(np.exp(-0.5))
    with pytest.raises(ValueError, match="tau_years"):
        practice_weights(_toy_block(), tau_years=0.0)


def test_practice_weights_zero_for_a_single_test_and_ignore_order():
    block = _toy_block()
    block.update({"obs_count": [2], "obs_node": [1, 2], "obs_k": [2, 1]})
    assert practice_weights(block).tolist() == [0.0, 0.0]
    shuffled = _toy_block()
    shuffled["obs_node"] = [1, 3, 1, 2]
    shuffled["obs_k"] = [1, 2, 2, 2]
    w = practice_weights(shuffled)
    assert w[2] == 0.0 and w[3] == pytest.approx(np.exp(-0.5)) and w[1] == pytest.approx(np.exp(-1.0))


def test_prior_draw_replaces_gaussian_noise():
    theta = draw_discrete_prior(np.random.default_rng(3))
    assert "sigma_obs" not in theta and "kappa" not in theta
    assert np.all(theta["phi"] > 0) and isinstance(theta["gamma_practice"], float)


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
    cohort = simulate_discrete_cohort(30, seed=4)
    data = cohort.stan_data.data
    assert set(data) == _stan_data_names(pd_bb.HERE / "model.stan")
    y = np.asarray(data["y"])
    k = np.asarray(data["obs_k"])
    upper = np.array([C.SCALE_BOUNDS[e][1] for e in C.ENDPOINTS])
    assert y.dtype.kind == "i" and np.all(y >= 0) and np.all(y <= upper[k - 1])
    w = np.asarray(data["obs_practice"])
    assert np.all((w >= 0) & (w <= 1)) and np.all(w[k != 2] == 0)
    first_moca = [
        next(s + o for o in range(c) if k[s + o] == 2)
        for s, c in zip(data["obs_start"], data["obs_count"], strict=True)
        if any(k[s + o] == 2 for o in range(c))
    ]
    assert np.all(w[first_moca] == 0) and np.any(w > 0)
    assert "phi[1]" in cohort.truth() and "gamma_practice" in cohort.truth()


def test_simulated_scores_have_the_beta_binomial_moments():
    theta = draw_discrete_prior(np.random.default_rng(8))
    theta.update({"phi": np.array([20.0, 15.0, 30.0]), "gamma_practice": 0.8, "lambda_ledd": 0.0})
    cohort = simulate_discrete_cohort(600, seed=9, theta=theta)
    data = cohort.stan_data.data
    k = np.asarray(data["obs_k"])
    y = np.asarray(data["y"], float)
    w = np.asarray(data["obs_practice"])
    state = cohort.latents["obs_state"]
    a, b = np.asarray(theta["a"]), np.asarray(theta["b"])
    lin = a[k - 1] + b[k - 1] * state
    p = np.where(k == 2, expit(-lin + 0.8 * w), expit(lin)).clip(1e-9, 1 - 1e-9)
    n = np.array([132, 30, 69])[k - 1]
    mean, var = beta_binomial_moments(p, theta["phi"][k - 1], n)
    z = (y - mean) / np.sqrt(var)
    assert abs(z.mean()) < 4 / np.sqrt(len(z))
    assert z.var() == pytest.approx(1.0, abs=0.08)
    moca = k == 2
    no_practice = np.where(moca, expit(-lin), p).clip(1e-9, 1 - 1e-9)
    gain = (y[moca & (w > 0)] - 30 * no_practice[moca & (w > 0)]).mean()
    assert gain > 0


def test_conversion_from_a_pd_v2_block():
    block = simulate_cohort(20, seed=2).stan_data
    with pytest.raises(ValueError, match="whole numbers"):
        discrete_stan_data(block)
    out = discrete_stan_data(block, round_scores=True, practice_tau_years=2.0)
    assert set(out.data) == _stan_data_names(pd_bb.HERE / "model.stan")
    assert out.audit["pd_bb"]["scores_rounded"] > 0
    assert out.data["phi_prior_log_mean"] == PD_BB_PRIOR["phi_log_mean"]
    assert out.data["obs_practice"] == practice_weights(block.data, tau_years=2.0).tolist()
    bad = StanData({**block.data, "y": [999.0] * len(block.data["y"])})
    with pytest.raises(ValueError, match="scale bounds"):
        discrete_stan_data(bad)


def test_pd_bb_is_registered_beside_an_unchanged_pd_v2():
    assert {"pd_v2", "pd_bb"} <= set(list_models())
    spec = get_model("pd_bb")
    assert spec.validation == "EXPERIMENTAL"
    assert hashlib.sha256(spec.program().read_bytes()).hexdigest() == pd_bb.MODEL_SHA256
    assert "EXPERIMENTAL" in model_card("pd_bb")
    assert pd_v2.verify()["model.stan"] == pd_v2.MODEL_SHA256
    with pytest.raises(KeyError):
        spec.program("forecast_gq")


def test_sbc_design_draws_truth_and_data():
    design = pd_bb_prior_design(n_participants=10)
    data, truth = design.generator(np.random.default_rng(0))
    assert {"phi.1", "phi.3", "gamma_practice", "mu_r.2"} <= set(truth)
    assert data.data["N"] == 10


@pytest.mark.slow
def test_pd_bb_compiles_and_fits(tmp_path):
    from symphony_dt.fit import fit
    from symphony_dt.models import compile_model

    assert compile_model("pd_bb").exe_file
    cohort = simulate_discrete_cohort(25, seed=11)
    result = fit(
        cohort.stan_data, model="pd_bb", chains=2, iter_warmup=150, iter_sampling=100, seed=3, output_dir=tmp_path
    )
    assert {"phi.1", "phi.2", "phi.3", "gamma_practice"} <= set(result.columns())
    assert np.all(np.isfinite(result.draws("lp__")))
    assert np.all(result.draws("phi.2") > 0)


@pytest.mark.slow
def test_pd_bb_sbc_smoke(tmp_path):
    design = pd_bb_prior_design(
        n_participants=12,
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
    assert {"phi.1", "gamma_practice"} <= set(result.ranks.columns)
