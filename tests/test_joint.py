"""pd_jm, the joint model of scores, dropout and death: known answers, simulated truth, registry and Stan runs."""

from __future__ import annotations

import hashlib
import re

import numpy as np
import pytest
from scipy.special import expit

from symphony_dt import constants as C
from symphony_dt.calibration import pd_jm_prior_design, run_sbc
from symphony_dt.data import (
    PD_JM_PRIOR,
    cumulative_incidence,
    draw_joint_prior,
    exit_hazards,
    exit_log_likelihood,
    exit_summary,
    joint_stan_data,
    simulate_cohort,
    simulate_joint_cohort,
)
from symphony_dt.models import get_model, list_models, model_card, pd_jm, pd_v2

ALPHA0 = np.array([-2.0, -3.0])


def _stan_data_names(path) -> set[str]:
    text = path.read_text()
    block = text.split("\ndata {", 1)[1].split("\n}", 1)[0]
    names = set()
    for line in block.splitlines():
        code = line.split("//")[0].strip()
        if code.endswith(";"):
            names.add(re.findall(r"(\w+)\s*;", code)[0])
    return names


def _single_pattern(days: float, visits: int = 2) -> list:
    dt_days = np.full(visits - 1, float(days))
    return [{"dt_days": dt_days, "dt_years": dt_days / C.DAYS_PER_YEAR, "observed": np.ones((visits, 3), bool)}]


def test_exit_hazards_known_answer():
    alpha = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 2.0]])
    s = np.array([0.0, 5.0, np.log(3.0)])
    rates = exit_hazards(ALPHA0, alpha, s)
    assert rates == pytest.approx([np.exp(-2.0 + 0.5), np.exp(-3.0 + 2 * 0.75)])
    many = exit_hazards(ALPHA0, np.zeros((2, 3)), np.zeros((4, 3)))
    assert many.shape == (4, 2) and many == pytest.approx(np.tile(np.exp(ALPHA0), (4, 1)))
    with pytest.raises(ValueError, match="shape"):
        exit_hazards([0.0], alpha, s)


def test_exit_log_likelihood_known_answer():
    alpha = np.array([[0.4, 0.0, 0.0], [0.0, 0.0, 0.0]])
    states = np.array([[0.0, 1.0, 2.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    h = [0.5, 1.0]
    lam1 = np.exp(-2.0 + 0.4 * expit(np.array([0.0, 1.0])))
    lam2 = np.exp(-3.0)
    survive = -(0.5 * (lam1[0] + lam2) + 1.0 * (lam1[1] + lam2))
    assert exit_log_likelihood(h, states, 0, ALPHA0, alpha) == pytest.approx(survive)
    assert exit_log_likelihood(h, states, 1, ALPHA0, alpha) == pytest.approx(survive + np.log(lam1[1]))
    assert exit_log_likelihood(h, states, 2, ALPHA0, alpha) == pytest.approx(survive - 3.0)
    assert exit_log_likelihood([], np.zeros((3, 1)), 0, ALPHA0, alpha) == 0.0
    with pytest.raises(ValueError, match="at least one"):
        exit_log_likelihood([], np.zeros((3, 1)), 1, ALPHA0, alpha)
    with pytest.raises(ValueError, match="status"):
        exit_log_likelihood(h, states, 3, ALPHA0, alpha)


def test_cumulative_incidence_known_answer():
    alpha = np.zeros((2, 3))
    lam = np.exp(ALPHA0)
    total = lam.sum()
    f = cumulative_incidence(ALPHA0, alpha, np.zeros(3), [0.0, 2.0, 1e6])
    assert f.shape == (3, 2)
    assert f[0] == pytest.approx([0.0, 0.0])
    assert f[1] == pytest.approx(lam / total * (1 - np.exp(-2.0 * total)))
    assert f[2].sum() == pytest.approx(1.0)
    with pytest.raises(ValueError, match="non-negative"):
        cumulative_incidence(ALPHA0, alpha, np.zeros(3), -1.0)


def test_simulator_matches_the_competing_risks_incidence():
    # Constant hazards over ten years on one long interval: exits must follow the analytic incidence.
    theta = draw_joint_prior(np.random.default_rng(1))
    theta.update({"alpha0": ALPHA0, "alpha": np.zeros((2, 3))})
    n = 4000
    cohort = simulate_joint_cohort(n, seed=2, theta=theta, patterns=_single_pattern(3650))
    data = cohort.stan_data.data
    status = np.asarray(data["exit_status"])
    horizon = 3650 / C.DAYS_PER_YEAR
    expected = cumulative_incidence(ALPHA0, np.zeros((2, 3)), np.zeros(3), horizon)
    for cause in (1, 2):
        share = float(np.mean(status == cause))
        se = np.sqrt(expected[cause - 1] * (1 - expected[cause - 1]) / n)
        assert abs(share - expected[cause - 1]) < 4 * se
    follow = np.array([sum(data["h"][s : s + k]) for s, k in zip(data["step_start"], data["K"], strict=True)])
    assert np.allclose(follow[status == 0], horizon)
    assert np.all(follow[status > 0] < horizon)
    # Exit times given an exit are exponential truncated at the horizon.
    total = np.exp(ALPHA0).sum()
    mean_truncated = 1 / total - horizon * np.exp(-total * horizon) / (1 - np.exp(-total * horizon))
    exited = follow[status > 0]
    assert abs(exited.mean() - mean_truncated) < 4 * exited.std() / np.sqrt(exited.size)


def test_dropout_is_informative_when_the_state_drives_the_hazard():
    theta = draw_joint_prior(np.random.default_rng(5))
    theta.update({"mu_r": np.array([-1.0, -1.0, -1.0]), "sigma_r": np.array([0.8, 0.8, 0.8])})
    gaps = {}
    for label, strength in (("none", 0.0), ("strong", 4.0)):
        alpha = np.zeros((2, 3))
        alpha[0, 0] = strength
        theta.update({"alpha0": np.array([-3.5, -6.0]), "alpha": alpha})
        cohort = simulate_joint_cohort(1500, seed=6, theta=theta, patterns=_single_pattern(365, visits=8))
        status = np.asarray(cohort.stan_data.data["exit_status"])
        motor_rate = cohort.latents["r"][0]
        gaps[label] = motor_rate[status == 1].mean() - motor_rate[status == 0].mean()
        summary = exit_summary(cohort.stan_data.data)
        assert summary["n"].sum() == 1500
    assert abs(gaps["none"]) < 0.15
    assert gaps["strong"] > 0.3


def test_simulated_block_matches_the_stan_data_block():
    cohort = simulate_joint_cohort(40, seed=4)
    data = cohort.stan_data.data
    assert set(data) == _stan_data_names(pd_jm.HERE / "model.stan")
    assert sum(data["K"]) == data["n_steps"] == len(data["h"])
    status = np.asarray(data["exit_status"])
    assert np.all(np.asarray(data["K"])[status > 0] >= 1)
    assert data["alpha0_prior_mean"] == [PD_JM_PRIOR["alpha0_dropout_mean"], PD_JM_PRIOR["alpha0_death_mean"]]
    truth = cohort.truth()
    assert {"alpha0[1]", "alpha0[2]", "alpha[2,3]", "sigma_obs[1]"} <= set(truth)
    # Every observation sits on a node of the participant's grid.
    for i in range(data["N"]):
        start, count = data["obs_start"][i], data["obs_count"][i]
        nodes = data["obs_node"][start : start + count]
        assert all(1 <= v <= data["K"][i] + 1 for v in nodes)


def test_conversion_from_a_pd_v2_block():
    block = simulate_cohort(6, seed=2).stan_data
    status = [0, 1, 2, 0, 1, 0]
    gaps = [0, 200, 30, 400, 0, 0]
    out = joint_stan_data(block, status, gaps)
    assert set(out.data) == _stan_data_names(pd_jm.HERE / "model.stan")
    k_old = np.asarray(block.data["K"])
    k_new = np.asarray(out.data["K"])
    # Half a year at most per step: 200 days takes two steps, 30 days one and 400 days three.
    assert np.all(k_new - k_old == [0, 2, 1, 3, 0, 0])
    assert sum(out.data["h"]) == pytest.approx(sum(block.data["h"]) + sum(gaps) / C.DAYS_PER_YEAR)
    assert out.audit["pd_jm"] == {"dropouts": 2, "deaths": 1, "appended_steps": 6}
    i = 1
    head = out.data["h"][out.data["step_start"][i] : out.data["step_start"][i] + k_old[i]]
    old = block.data["h"][block.data["step_start"][i] : block.data["step_start"][i] + k_old[i]]
    assert head == old
    off = joint_stan_data(block, [0] * 6, exit_in_likelihood=0)
    assert off.data["exit_in_likelihood"] == 0 and off.data["h"] == list(block.data["h"])
    with pytest.raises(ValueError, match="one entry"):
        joint_stan_data(block, [0, 1])
    with pytest.raises(ValueError, match="0, 1 or 2"):
        joint_stan_data(block, [3, 0, 0, 0, 0, 0])
    lone = int(np.argmin(k_old))
    if k_old[lone] == 0:
        bad = [0] * 6
        bad[lone] = 1
        with pytest.raises(ValueError, match="no follow-up step"):
            joint_stan_data(block, bad)


def test_pd_jm_is_registered_beside_an_unchanged_pd_v2():
    assert {"pd_v2", "pd_bb", "pd_jm"} <= set(list_models())
    spec = get_model("pd_jm")
    assert spec.validation == "EXPERIMENTAL"
    assert hashlib.sha256(spec.program().read_bytes()).hexdigest() == pd_jm.MODEL_SHA256
    assert "EXPERIMENTAL" in model_card("pd_jm")
    assert pd_v2.verify()["model.stan"] == pd_v2.MODEL_SHA256


def test_sbc_design_draws_truth_and_data():
    design = pd_jm_prior_design(n_participants=10)
    data, truth = design.generator(np.random.default_rng(0))
    assert {"alpha0.1", "alpha0.2", "alpha.1.1", "alpha.2.3", "mu_r.2"} <= set(truth)
    assert data.data["N"] == 10 and len(data.data["exit_status"]) == 10


@pytest.mark.slow
def test_pd_jm_compiles_and_fits(tmp_path):
    from symphony_dt.fit import fit
    from symphony_dt.models import compile_model

    assert compile_model("pd_jm").exe_file
    cohort = simulate_joint_cohort(25, seed=11)
    result = fit(
        cohort.stan_data, model="pd_jm", chains=2, iter_warmup=150, iter_sampling=100, seed=3, output_dir=tmp_path
    )
    assert {"alpha0.1", "alpha0.2", "alpha.1.1", "alpha.2.3"} <= set(result.columns())
    assert np.all(np.isfinite(result.draws("lp__")))


@pytest.mark.slow
def test_pd_jm_sbc_smoke(tmp_path):
    design = pd_jm_prior_design(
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
    assert {"alpha0.1", "alpha.1.1"} <= set(result.ranks.columns)
