"""Prognostic scores and covariate adjustment: closed forms, known variance ratios, baseline-only scores and outputs."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from symphony_dt import constants as C
from symphony_dt.data.simulate import simulate_cohort
from symphony_dt.evaluate import PrognosticTrial, prognostic_scores, prognostic_trial, simulate_prognostic_trial
from symphony_dt.forecast import Forecast


def _frame(n: int, seed: int, *, signal: float = 2.0, noise_score: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    mean = signal * x
    y = mean + rng.normal(size=n)
    score = rng.normal(size=n) if noise_score else mean
    return pd.DataFrame({"participant_id": [f"p{i:04d}" for i in range(n)], "outcome": y, "score": score})


def test_unadjusted_and_ancova_match_closed_forms():
    frame = _frame(12, 1)
    frame["score"] = frame["score"] + np.random.default_rng(2).normal(size=12)
    for se in ("model", "hc1"):
        res = prognostic_trial(frame, effect=2.0, n_replicates=0, se=se, seed=3)
        part = res.participants
        z = part["treated"].to_numpy(float)
        y = part["outcome_observed"].to_numpy(float)
        assert int(z.sum()) == 6 and np.allclose(y - part["outcome"], 2.0 * z)
        t1, t0 = y[z == 1], y[z == 0]
        un = res.table.set_index("estimator").loc["unadjusted"]
        assert un["estimate"] == pytest.approx(t1.mean() - t0.mean())
        if se == "model":
            pooled = (((t1 - t1.mean()) ** 2).sum() + ((t0 - t0.mean()) ** 2).sum()) / 10
            assert un["se"] == pytest.approx(np.sqrt(pooled * (1 / 6 + 1 / 6)))
            half = stats.t.ppf(0.975, 10) * un["se"]
            assert un["ci_hi"] - un["estimate"] == pytest.approx(half)
        # ANCOVA by the normal equations, with the sandwich summed row by row for HC1.
        X = np.column_stack([np.ones(12), z, part["score"].to_numpy(float)])
        inv = np.linalg.inv(X.T @ X)
        beta = np.linalg.solve(X.T @ X, X.T @ y)
        e = y - X @ beta
        if se == "model":
            var = (e @ e) / 9 * inv[1, 1]
        else:
            meat = sum(np.outer(X[i], X[i]) * e[i] ** 2 for i in range(12))
            var = (inv @ meat @ inv)[1, 1] * 12 / 9
        adj = res.table.set_index("estimator").loc["prognostic score"]
        assert adj["estimate"] == pytest.approx(beta[1])
        assert adj["se"] == pytest.approx(np.sqrt(var))
        assert adj["df"] == 9
        assert adj["variance_ratio"] == pytest.approx((adj["se"] / un["se"]) ** 2)
        rho = np.corrcoef(part["score"][z == 0], part["outcome"][z == 0])[0, 1]
        assert adj["rho"] == pytest.approx(rho)
        assert adj["theoretical_ratio"] == pytest.approx(1 - rho**2)
        assert adj["sample_size_reduction"] == pytest.approx(rho**2)


def test_noise_free_mean_score_reaches_one_minus_rho_squared_without_bias():
    frame = _frame(400, 4)
    res = prognostic_trial(frame, effect=1.5, n_replicates=400, seed=5)
    rho_all = np.corrcoef(frame["score"], frame["outcome"])[0, 1]
    assert rho_all**2 == pytest.approx(0.8, abs=0.03)  # signal variance 4 over total variance 5
    tab = res.table.set_index("estimator")
    adj, un = tab.loc["prognostic score"], tab.loc["unadjusted"]
    assert adj["empirical_variance_ratio"] == pytest.approx(1 - rho_all**2, abs=0.04)
    assert adj["variance_ratio"] == pytest.approx(adj["theoretical_ratio"], abs=0.04)
    assert un["theoretical_ratio"] == 1.0 and np.isnan(un["rho"])
    for row in (adj, un):
        assert abs(row["bias"]) < 3 * row["empirical_sd"] / np.sqrt(400)
    assert len(res.replicates) == 2 * 400


def test_pure_noise_score_does_no_harm_on_average():
    frame = _frame(300, 6, noise_score=True)
    res = prognostic_trial(frame, effect=-1.0, n_replicates=400, seed=7)
    adj = res.table.set_index("estimator").loc["prognostic score"]
    assert 0.9 < adj["empirical_variance_ratio"] < 1.1
    assert adj["theoretical_ratio"] > 0.95
    reps = res.replicates.pivot(index="replicate", columns="estimator", values="se")
    ratio = float((reps["prognostic score"] ** 2).mean() / (reps["unadjusted"] ** 2).mean())
    assert ratio == pytest.approx(1.0, abs=0.03)


def test_scores_from_forecasts_by_hand():
    rng = np.random.default_rng(0)
    draws = rng.normal(10.0, 2.0, size=(200, 4))
    targets = pd.DataFrame(
        {
            "participant_id": ["a", "a", "b", "a"],
            "endpoint": ["updrs3", "moca", "updrs3", "updrs3"],
            "horizon": [2.0, 2.0, 2.0, 1.0],
        }
    )
    fc = Forecast(draws=draws, targets=targets, method="twin")
    out = prognostic_scores(fc, horizon_years=2.0)
    assert list(out["participant_id"]) == ["a", "a", "b"] and list(out["endpoint"]) == ["updrs3", "moca", "updrs3"]
    assert np.allclose(out["score"], draws[:, :3].mean(axis=0))
    assert np.allclose(out["predictive_sd"], draws[:, :3].std(axis=0, ddof=1))
    med = prognostic_scores([fc], horizon_years=2.0, endpoints=["updrs3"], statistic="median")
    assert np.allclose(med["score"], np.median(draws[:, [0, 2]], axis=0))
    assert set(med["statistic"]) == {"median"}
    by_k = Forecast(draws=draws[:, :1], targets=pd.DataFrame({"participant_id": ["c"], "k": [2], "horizon": [2.0]}))
    assert prognostic_scores(by_k, horizon_years=2.0)["endpoint"].tolist() == ["moca"]


def _perturb_after_baseline(ds, rng):
    obs = ds.observations.copy()
    late = obs["time_days"] > 0
    lo = obs["endpoint"].map(lambda e: C.SCALE_BOUNDS[e][0])
    hi = obs["endpoint"].map(lambda e: C.SCALE_BOUNDS[e][1])
    obs.loc[late, "value"] = (lo + (hi - lo) * rng.uniform(size=len(obs)))[late]
    visits = ds.visits.copy()
    visits.loc[visits["time_days"] > 0, "ledd"] = 1500.0
    return type(ds)(ds.participants, obs, visits, ds.markers)


def test_scores_use_no_post_baseline_data():
    cohort = simulate_cohort(5, seed=11)
    ds = cohort.dataset
    kwargs = {"horizon_years": 2.0, "n_particles": 80, "n_samples": 60, "seed": 3}
    first = prognostic_scores(ds, cohort.theta, **kwargs)
    assert len(first) == 15 and first["n_draws"].eq(60).all()
    changed = _perturb_after_baseline(ds, np.random.default_rng(0))
    assert not changed.observations["value"].equals(ds.observations["value"])
    pd.testing.assert_frame_equal(first, prognostic_scores(changed, cohort.theta, **kwargs))
    obs = ds.observations.copy()
    obs.loc[(obs["time_days"] == 0) & (obs["endpoint"] == "updrs3"), "value"] += 15.0
    moved = prognostic_scores(type(ds)(ds.participants, obs, ds.visits, ds.markers), cohort.theta, **kwargs)
    assert not np.allclose(moved["score"], first["score"])


def test_simulated_trial_shows_a_precision_gain_under_the_model():
    res = simulate_prognostic_trial(40, seed=4, n_particles=100, n_samples=100, n_replicates=30)
    assert isinstance(res, PrognosticTrial)
    tab = res.table.set_index("estimator")
    assert list(tab.index) == ["unadjusted", "prognostic score", "baseline score"]
    adj = tab.loc["prognostic score"]
    assert adj["rho"] > 0.8 and adj["variance_ratio"] < 0.5
    assert adj["theoretical_ratio"] == pytest.approx(1 - adj["rho"] ** 2)
    assert adj["ci_lo"] < adj["estimate"] < adj["ci_hi"]
    assert res.metadata["simulated"] and res.metadata["population"] == "oracle"
    assert set(res.participants.columns) >= {"participant_id", "treated", "outcome", "score", "baseline"}
    assert res.participants["treated"].sum() == 20
    md = res.to_markdown()
    assert "prognostic score" in md and "empirical variance ratio" in md and len(md.splitlines()) == 5
    assert res.plot() is not None
    small = simulate_prognostic_trial(
        10, endpoint="moca", adjust_baseline=False, n_particles=30, n_samples=30, n_replicates=0, se="hc1"
    )
    assert list(small.table["estimator"]) == ["unadjusted", "prognostic score"]
    assert "empirical" not in small.to_markdown() and np.isnan(small.table["empirical_sd"]).all()


def test_bad_inputs_raise():
    frame = _frame(20, 0)
    fc = Forecast(
        draws=np.zeros((5, 1)),
        targets=pd.DataFrame({"participant_id": ["a"], "endpoint": ["updrs3"], "horizon": [1.0]}),
    )
    with pytest.raises(ValueError, match="statistic"):
        prognostic_scores(fc, horizon_years=1.0, statistic="mode")
    with pytest.raises(ValueError, match="horizon_years"):
        prognostic_scores(fc, horizon_years=0.0)
    with pytest.raises(ValueError, match="unknown endpoints"):
        prognostic_scores(fc, horizon_years=1.0, endpoints=["gait"])
    with pytest.raises(ValueError, match="no forecast target"):
        prognostic_scores(fc, horizon_years=2.0)
    with pytest.raises(TypeError):
        prognostic_scores([], horizon_years=1.0)
    with pytest.raises(ValueError, match="columns"):
        prognostic_scores(Forecast(draws=np.zeros((5, 1)), targets=pd.DataFrame({"k": [1]})), horizon_years=1.0)
    with pytest.raises(ValueError, match="endpoint or k"):
        prognostic_scores(
            Forecast(draws=np.zeros((5, 1)), targets=pd.DataFrame({"participant_id": ["a"], "horizon": [1.0]})),
            horizon_years=1.0,
        )
    with pytest.raises(ValueError, match="more than one"):
        prognostic_scores([fc, fc], horizon_years=1.0)
    nan_fc = Forecast(draws=np.full((5, 1), np.nan), targets=fc.targets)
    with pytest.raises(ValueError, match="finite"):
        prognostic_scores(nan_fc, horizon_years=1.0)
    cohort = simulate_cohort(3, seed=1)
    with pytest.raises(ValueError, match="population"):
        prognostic_scores(cohort.dataset, horizon_years=1.0)
    with pytest.raises(ValueError, match="n_particles"):
        prognostic_scores(cohort.dataset, cohort.theta, horizon_years=1.0, n_samples=1)
    with pytest.raises(ValueError, match="baseline_days"):
        prognostic_scores(cohort.dataset, cohort.theta, horizon_years=1.0, baseline_days=-1)
    ds = cohort.dataset
    obs = ds.observations[~((ds.observations["participant_id"] == "00002") & (ds.observations["time_days"] == 0))]
    unscored = type(ds)(ds.participants, obs, ds.visits, ds.markers)
    with pytest.raises(ValueError, match="no observation by day 0"):
        prognostic_scores(unscored, cohort.theta, horizon_years=1.0)

    with pytest.raises(ValueError, match="se must"):
        prognostic_trial(frame, effect=1.0, se="hc3")
    with pytest.raises(ValueError, match="level"):
        prognostic_trial(frame, effect=1.0, level=1.0)
    with pytest.raises(ValueError, match="effect"):
        prognostic_trial(frame, effect=float("nan"))
    with pytest.raises(ValueError, match="n_replicates"):
        prognostic_trial(frame, effect=1.0, n_replicates=1)
    with pytest.raises(ValueError, match="reserved"):
        prognostic_trial(frame, effect=1.0, adjust={"unadjusted": ["score"]})
    with pytest.raises(ValueError, match="at least one covariate"):
        prognostic_trial(frame, effect=1.0, adjust={"empty": []})
    with pytest.raises(ValueError, match="columns"):
        prognostic_trial(frame.drop(columns="score"), effect=1.0)
    with pytest.raises(ValueError, match="unique"):
        prognostic_trial(frame.assign(participant_id="same"), effect=1.0)
    with pytest.raises(ValueError, match="finite"):
        prognostic_trial(frame.assign(score=np.nan), effect=1.0)
    with pytest.raises(ValueError, match="too few"):
        prognostic_trial(frame.head(3), effect=1.0)
    with pytest.raises(ValueError, match="rank deficient"):
        prognostic_trial(frame.assign(score=1.0), effect=1.0, n_replicates=0)
    with pytest.raises(ValueError, match="endpoint"):
        simulate_prognostic_trial(10, endpoint="gait")
    with pytest.raises(ValueError, match="horizon_years"):
        simulate_prognostic_trial(10, horizon_years=-1.0)
    with pytest.raises(ValueError, match="at least 8"):
        simulate_prognostic_trial(4)


def test_multiple_covariates_use_the_control_arm_r_squared():
    frame = _frame(60, 9)
    frame["extra"] = np.random.default_rng(10).normal(size=60)
    res = prognostic_trial(frame, effect=0.5, adjust={"both": ["score", "extra"]}, n_replicates=0, seed=1)
    part = res.participants
    ctrl = part[part["treated"] == 0]
    X = np.column_stack([np.ones(len(ctrl)), ctrl[["score", "extra"]].to_numpy(float)])
    beta, *_ = np.linalg.lstsq(X, ctrl["outcome"].to_numpy(float), rcond=None)
    resid = ctrl["outcome"].to_numpy(float) - X @ beta
    r2 = 1 - resid @ resid / ((ctrl["outcome"] - ctrl["outcome"].mean()) ** 2).sum()
    row = res.table.set_index("estimator").loc["both"]
    assert row["r_squared"] == pytest.approx(r2) and row["rho"] == pytest.approx(np.sqrt(r2))
    assert row["covariates"] == "score, extra" and row["df"] == 56
