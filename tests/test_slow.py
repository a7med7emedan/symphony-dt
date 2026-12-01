"""Slow suite: compile pd_v2, fit a tiny synthetic cohort, resume, forecast both ways.

Run with `pytest --run-slow`. Needs CmdStan. The short chains do not converge, which is expected
and tested: the gates must say so.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from symphony_dt.calibration import identifiability_report, pd_v2_prior_draws
from symphony_dt.cli import app
from symphony_dt.data import Standardisation, simulate_cohort
from symphony_dt.diagnostics import GateOverride, GateOverrideWarning
from symphony_dt.evaluate import (
    ScoringSpec,
    anchor_draws,
    fit_log_likelihood,
    freeze_spec,
    leave_future_out,
    pd_v2_log_prior,
    pd_v2_powerscale_sensitivity,
    psis_loo,
    score_fold,
)
from symphony_dt.fit import chain_is_complete, fit, load_fit
from symphony_dt.forecast import forecast_exact, forecast_fast, read_gq_csv, split_at_anchor
from symphony_dt.io import fit_to_inference_data
from symphony_dt.models import compile_model

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    out = tmp_path_factory.mktemp("fit")
    cohort = simulate_cohort(40, seed=21)
    ids = cohort.dataset.participant_ids
    part = cohort.dataset.participants.set_index("participant_id").loc[ids]
    tests = list(range(0, 40, 4))
    split = split_at_anchor(cohort.stan_data, tests, cohort=part["cohort"].tolist(), sex=part["sex"].tolist())
    result = fit(split.fit, chains=4, iter_warmup=150, iter_sampling=100, seed=5, output_dir=out)
    return cohort, split, result, tests


def test_fit_writes_chains_and_manifest(fitted):
    _, split, result, _ = fitted
    assert len(result.csv_files) == 4
    assert all(chain_is_complete(f, 100) for f in result.csv_files)
    m = json.loads((result.output_dir / "fit_manifest.json").read_text())
    assert m["model_sha256"].startswith("061c1a77") and m["data_sha256"] == split.fit.sha256()
    assert result.draws("lp__").shape == (100, 4)
    assert "mu_r.1" in result.columns()


def test_gates_report_short_chains_honestly(fitted):
    report = fitted[2].gates()
    assert report.chain_exclusion["n_chains"] == 4
    assert report.converged == (report.meets_c2 and report.meets_c3 and report.meets_min_retained)
    with pytest.warns(GateOverrideWarning):
        loose = fitted[2].gates(override=GateOverride("smoke test", "CI", c2_max_rhat=10.0, c3_min_ess_bulk=1.0))
    assert loose.override is not None


def test_resume_reuses_complete_chains(fitted):
    _, split, result, _ = fitted
    again = fit(
        split.fit,
        chains=4,
        iter_warmup=150,
        iter_sampling=100,
        seed=5,
        output_dir=result.output_dir,
        resume=True,
    )
    assert again.manifest["settings"]["reused_chains"] == [1, 2, 3, 4]
    assert again.csv_files == result.csv_files
    with pytest.raises(FileExistsError):
        fit(split.fit, chains=4, iter_warmup=10, iter_sampling=10, output_dir=result.output_dir)
    loaded = load_fit(result.output_dir)
    assert loaded.csv_files == result.csv_files


def test_split_chains_equal_a_joint_run(tmp_path):
    """One chain per call, as in a Slurm array, gives labelled files and the same draws as one joint run."""
    stan_data = simulate_cohort(12, seed=3).stan_data
    kwargs = {"iter_warmup": 30, "iter_sampling": 20, "seed": 9}
    joint = fit(stan_data, chains=2, output_dir=tmp_path / "joint", **kwargs)
    first = fit(stan_data, chain_ids=[2], output_dir=tmp_path / "split", resume=True, **kwargs)
    assert first.csv_files[0].endswith("_2.csv")
    second = fit(stan_data, chain_ids=[1], output_dir=tmp_path / "split", resume=True, **kwargs)
    assert second.csv_files[0].endswith("_1.csv")
    split = load_fit(tmp_path / "split")
    assert [f.rsplit("_", 1)[1] for f in split.csv_files] == ["1.csv", "2.csv"]
    np.testing.assert_array_equal(split.draws("lp__"), joint.draws("lp__"))
    report = split.gates()
    assert report.chain_exclusion["n_chains"] == 2


def test_inference_data(fitted):
    idata = fitted[2].to_inference_data()
    assert "mu_r" in idata.posterior and "eps" not in idata.posterior


def test_exact_and_fast_routes_agree_on_synthetic_data(fitted, tmp_path):
    cohort, split, result, tests = fitted
    exact = forecast_exact(result, split, total_keep=400, output_dir=tmp_path / "fc")
    assert exact.draws.shape == (400, len(split.meta))
    spec = ScoringSpec.default()
    scores = score_fold(
        split.fit.data,
        split.targets.data,
        split.meta,
        exact.draws,
        tests,
        spec=spec,
        frozen=freeze_spec(spec),
    )
    assert scores.scores["n_targets"] == len(split.meta)
    std = Standardisation.fit(cohort.dataset)
    i = int(split.meta["i"].iloc[0])
    rows = split.meta[(split.meta["i"] == i)]
    pid = cohort.dataset.participant_ids[i]
    hist = cohort.dataset.subset([pid])
    keep = hist.observations["time_days"] <= 2 * 365.25
    hist.observations = hist.observations[keep]
    hist.visits = hist.visits[hist.visits["time_days"] <= 2 * 365.25]
    first = rows.iloc[0]
    fast = forecast_fast(
        result, hist, [float(first["horizon"])], standardisation=std, n_particles=1500, n_draws=200, seed=2
    )
    k = int(first["k"])
    exact_draws = exact.draws[:, rows.index[0]]
    fast_draws = fast.draws[:, k - 1]
    width = np.subtract(*np.quantile(exact_draws, [0.95, 0.05]))
    assert abs(np.median(fast_draws) - np.median(exact_draws)) < max(width, 5.0)


def test_leave_future_out_rebuilds_the_programs_mean(fitted, tmp_path):
    _, split, result, _ = fitted
    exact = forecast_exact(result, split, total_keep=400, output_dir=tmp_path / "lfo")
    draws = anchor_draws(exact, split)
    mu_c = read_gq_csv(exact.metadata["gq_csv"], len(split.meta), prefix="mu_c")
    np.testing.assert_allclose(draws.mu, mu_c, rtol=1e-4, atol=1e-4)
    scores = leave_future_out({split.anchor_years: draws})
    assert len(scores.pointwise) == len(split.meta)
    assert np.isfinite(scores.pointwise["elpd"]).all()
    assert scores.joint["i"].nunique() == split.meta["i"].nunique()


def test_psis_loo_scores_a_fit_by_visit_and_by_participant(fitted):
    _, split, result, _ = fitted
    draws = pd.concat([pd.read_csv(f, comment="#") for f in result.csv_files], ignore_index=True)
    log_lik, obs = fit_log_likelihood(draws, split.fit)
    assert log_lik.shape == (len(draws), int(split.fit.data["n_obs"]))
    by_visit = psis_loo(log_lik)
    by_participant = psis_loo(log_lik, groups=obs["i"])
    assert np.isfinite(by_visit.elpd_loo) and np.isfinite(by_participant.elpd_loo)
    assert len(by_participant.pointwise) == obs["i"].nunique()


_PARAMETERS = (
    "mu_r", "Gamma", "Amat", "c_MM", "c_CM", "c_CC", "c_CN", "c_NM", "c_NN", "sigma_r", "sigma_xi",
    "a", "b", "sigma_obs", "kappa", "lambda_ledd", "s0", "b_raw", "eps",
)  # fmt: skip


def _constrained(row: pd.Series, name: str, shape: tuple[int, ...]) -> object:
    if not shape:
        return float(row[name])
    out = np.zeros(shape)
    for idx in np.ndindex(*shape):
        out[idx] = row[name + "." + ".".join(str(j + 1) for j in idx)]
    return out.tolist()


def test_python_log_prior_and_likelihood_match_stan_log_prob(fitted):
    """Differences of Stan's log density without Jacobian equal the Python prior, latent and likelihood terms."""
    _, split, result, _ = fitted
    draws = pd.concat([pd.read_csv(f, comment="#") for f in result.csv_files], ignore_index=True).iloc[[0, 150, 399]]
    d = split.fit.data
    n, p, n_steps = int(d["N"]), int(d["P"]), int(d["n_steps"])
    shapes = {"mu_r": (3,), "Gamma": (3, 3), "Amat": (3, p), "s0": (3, n), "b_raw": (3, n), "eps": (3, n_steps)}
    shapes.update(dict.fromkeys(("sigma_r", "sigma_xi", "a", "b", "sigma_obs", "kappa"), (3,)))
    model = compile_model()
    stan_lp = []
    for _, row in draws.iterrows():
        params = {v: _constrained(row, v, shapes.get(v, ())) for v in _PARAMETERS}
        stan_lp.append(float(model.log_prob(params, data=dict(d), jacobian=False)["lp__"].iloc[0]))
    latent_cols = [c for c in draws.columns if c.split(".")[0] in ("s0", "b_raw", "eps")]
    latent = -0.5 * (draws[latent_cols].to_numpy(float) ** 2).sum(axis=1)
    log_lik, _ = fit_log_likelihood(draws, split.fit)
    ours = pd_v2_log_prior(draws, split.fit) + latent + log_lik.sum(axis=1)
    np.testing.assert_allclose(np.diff(stan_lp), np.diff(ours), rtol=1e-6, atol=1e-4)


def test_powerscale_sensitivity_of_a_fit(fitted):
    _, split, result, _ = fitted
    draws = pd.concat([pd.read_csv(f, comment="#") for f in result.csv_files], ignore_index=True)
    sens = pd_v2_powerscale_sensitivity(draws, split.fit)
    assert sens.n_draws == 400 and len(sens.pareto_k) == 4
    assert np.isfinite(sens.table[["prior", "likelihood"]].to_numpy()).all()


def test_cli_fit_gates_and_ppc(tmp_path):
    runner = CliRunner()
    sim = tmp_path / "sim"
    assert runner.invoke(app, ["simulate", "--n", "20", "--out", str(sim)]).exit_code == 0
    res = runner.invoke(
        app,
        [
            "fit",
            str(sim / "stan_data.json"),
            "--out",
            str(tmp_path / "f"),
            "--warmup",
            "100",
            "--draws",
            "100",
        ],
    )
    assert res.exit_code == 0, res.output
    assert "CONVERGED" in res.output
    assert runner.invoke(app, ["gates", str(tmp_path / "f"), "--json"]).exit_code in (0, 2)
    res = runner.invoke(app, ["ppc", str(tmp_path / "f"), "--out", str(tmp_path / "ppc"), "--keep", "400"])
    assert res.exit_code == 0, res.output
    assert (tmp_path / "ppc" / "ppc_summary.json").exists()
    assert runner.invoke(app, ["check", "--compile"]).exit_code == 0


def test_full_study_run(tmp_path):
    from symphony_dt.study import StudyConfig, run_study

    cfg = StudyConfig(
        output_dir=str(tmp_path / "study"),
        data={"simulate_n": 40},
        sampler={"chains": 4, "warmup": 100, "draws": 100},
        split={"test_fraction": 0.25, "anchor_years": 2.0},
        gate_override={
            "reason": "short smoke-test chains",
            "author": "CI",
            "c2_max_rhat": 10.0,
            "c3_min_ess_bulk": 1.0,
        },
        outputs={"tables": ["csv"], "figures": ["png"]},
    )
    with pytest.warns(GateOverrideWarning, match="short smoke-test chains"):
        result = run_study(cfg)
    assert set(result.summary().values()) == {"ran"}
    root = tmp_path / "study"
    for path in (
        "05_fit/run/fit_manifest.json",
        "06_gates/gates.json",
        "06_gates/posterior_summary.csv",
        "07_forecast/forecasts.csv",
        "08_evaluate/scores.csv",
        "09_report/report.html",
    ):
        assert (root / path).exists(), path
    again = run_study(cfg)
    assert set(again.summary().values()) == {"skipped (complete)"}


def test_identifiability_report_covers_every_global_parameter_of_a_fit(fitted):
    cohort, _, result, _ = fitted
    prior = pd_v2_prior_draws(4000, seed=1)
    truth = {k: v for k, v in cohort.truth().items() if k in prior}
    report = identifiability_report(result, prior, truth)
    assert len(report.table) == len(prior) == 37
    assert np.isfinite(report.table["contraction"]).all()
    assert np.isfinite(report.table["z"]).all()
    assert (report.table["contraction"] <= 1).all()


def test_fit_exports_every_arviz_group(fitted):
    _, split, result, _ = fitted
    idata = fit_to_inference_data(result, split.fit)
    groups = set(idata.children) if hasattr(idata, "children") else set(idata.groups())
    assert groups >= {"posterior", "sample_stats", "observed_data", "posterior_predictive", "log_likelihood"}
    ll = idata["log_likelihood"]["y"]
    assert ll.shape == (4, 100, int(split.fit.data["n_obs"]))
    assert np.isfinite(ll.values).all()


def test_benchmark_runs_the_twin_on_an_estimated_population(tmp_path):
    from symphony_dt.bench import run_benchmark

    options = {"chains": 2, "iter_warmup": 150, "iter_sampling": 100, "n_draws": 100, "output_dir": tmp_path}
    table = run_benchmark(
        ["sparse"], n=30, n_test=8, population="estimated", fit_options=options, n_particles=100, n_samples=100
    )
    assert set(table["population_kind"]) == {"estimated"} and set(table["population"]) == {"estimated:sparse"}
    assert {"twin", "locf", "lmm"} <= set(table["method"]) and np.isfinite(table["estimate"]).all()
    assert len(list((tmp_path / "sparse" / "chains").glob("*.csv"))) == 2
