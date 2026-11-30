"""Covariate-shift diagnostics: analytic differences, features, the domain classifier and the report."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
from scipy import optimize

from symphony_dt.data import (
    TwinDataset,
    covariate_shift,
    domain_classifier_auc,
    participant_features,
    simulate_cohort,
    standardised_differences,
)
from symphony_dt.data.shift import _align, _ridge_logistic


@pytest.fixture(scope="module")
def development():
    return simulate_cohort(300, seed=11)


def _same_population(development, seed, n=300):
    return simulate_cohort(n, seed=seed, theta=development.theta).dataset


def test_standardised_difference_matches_the_formula():
    rng = np.random.default_rng(1)
    d = pd.DataFrame({"x": rng.normal(0, 1, 50), "b": (rng.random(50) < 0.3).astype(float)})
    e = pd.DataFrame({"x": rng.normal(1, 2, 40), "b": (rng.random(40) < 0.6).astype(float)})
    table = standardised_differences(d, e).set_index("feature")
    pooled = np.sqrt((d["x"].var() + e["x"].var()) / 2)
    assert table.loc["x", "smd"] == pytest.approx((e["x"].mean() - d["x"].mean()) / pooled)
    assert table.loc["x", "variance_ratio"] == pytest.approx(e["x"].var() / d["x"].var())
    pd_, pe = d["b"].mean(), e["b"].mean()
    n_d, n_e = len(d), len(e)
    vd, ve = pd_ * (1 - pd_) * n_d / (n_d - 1), pe * (1 - pe) * n_e / (n_e - 1)
    assert table.loc["b", "smd"] == pytest.approx((pe - pd_) / np.sqrt((vd + ve) / 2))
    assert bool(table.loc["x", "flag"]) and bool(table.loc["b", "flag"])


def test_standardised_difference_suppresses_small_cells_and_counts_missing():
    d = pd.DataFrame({"x": [1.0, 2.0, 3.0, np.nan] * 5, "y": [1.0] * 3 + [np.nan] * 17})
    e = pd.DataFrame({"x": [2.0, 3.0, 4.0, 5.0] * 5, "y": [2.0] * 20})
    table = standardised_differences(d, e, min_cell=10).set_index("feature")
    assert table.loc["x", "missing_development"] == pytest.approx(0.25)
    assert not bool(table.loc["x", "suppressed"])
    assert bool(table.loc["y", "suppressed"]) and np.isnan(table.loc["y", "smd"])
    with pytest.raises(ValueError, match="threshold"):
        standardised_differences(d, e, threshold=0)


def test_constant_features_give_zero_or_infinite_difference():
    d = pd.DataFrame({"same": [1.0] * 12, "moved": [1.0] * 12})
    e = pd.DataFrame({"same": [1.0] * 12, "moved": [2.0] * 12})
    table = standardised_differences(d, e).set_index("feature")
    assert table.loc["same", "smd"] == 0.0
    assert np.isposinf(table.loc["moved", "smd"])


def _tiny_dataset() -> TwinDataset:
    participants = pd.DataFrame(
        {"participant_id": ["a", "b"], "cohort": ["PD", "Prodromal"], "age_baseline_years": [60.0, 70.0]}
    )
    observations = pd.DataFrame(
        {
            "participant_id": ["a", "a", "a", "b", "b"],
            "time_days": [0, 0, 365, 30, 400],
            "endpoint": ["updrs3", "moca", "updrs3", "updrs3", "moca"],
            "value": [20.0, 27.0, 24.0, 10.0, 28.0],
        }
    )
    visits = pd.DataFrame(
        {
            "participant_id": ["a", "a", "a", "b", "b", "b"],
            "time_days": [0, 365, 1095, 0, 30, 400],
            "ledd": [300.0] * 6,
        }
    )
    return TwinDataset(participants, observations, visits)


def test_participant_features_on_a_hand_made_dataset():
    f = participant_features(_tiny_dataset())
    assert f.loc["a", "cohort=PD"] == 1.0 and f.loc["b", "cohort=PD"] == 0.0
    assert f.loc["a", "baseline_updrs3"] == 20.0
    assert f.loc["b", "baseline_updrs3"] == 10.0
    assert np.isnan(f.loc["b", "baseline_moca"])
    assert np.isnan(f.loc["a", "baseline_scopa_aut"])
    assert f.loc["a", "n_visits"] == 3.0
    assert f.loc["a", "follow_up_years"] == pytest.approx(1095 / 365.25)
    assert f.loc["a", "median_interval_years"] == pytest.approx(547.5 / 365.25)
    assert f.loc["b", "baseline_ledd"] == 300.0
    assert f.loc["b", "follow_up_years"] == pytest.approx(400 / 365.25)
    wide = participant_features(_tiny_dataset(), baseline_window_days=400)
    assert wide.loc["b", "baseline_moca"] == 28.0
    only_age = participant_features(_tiny_dataset(), covariates=["age_baseline_years"])
    assert "cohort=PD" not in only_age.columns
    with pytest.raises(ValueError, match="no participant columns"):
        participant_features(_tiny_dataset(), covariates=["height"])


def test_alignment_sets_an_absent_level_to_zero():
    d = pd.DataFrame({"cohort=PD": [1.0, 0.0], "cohort=Prodromal": [0.0, 1.0], "age": [60.0, 70.0]})
    e = pd.DataFrame({"cohort=PD": [1.0, 1.0], "age": [50.0, np.nan]})
    _, e2 = _align(d, e)
    assert e2["cohort=Prodromal"].tolist() == [0.0, 0.0]
    assert np.isnan(e2["age"].iloc[1])


def test_ridge_logistic_matches_a_direct_optimiser():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(200, 3))
    y = (rng.random(200) < 1 / (1 + np.exp(-(0.5 + x @ [1.0, -2.0, 0.0])))).astype(float)
    lam = 2.0

    def objective(beta):
        eta = beta[0] + x @ beta[1:]
        return -np.sum(y * eta - np.logaddexp(0, eta)) + 0.5 * lam * np.sum(beta[1:] ** 2)

    ref = optimize.minimize(objective, np.zeros(4), method="BFGS", options={"gtol": 1e-10}).x
    np.testing.assert_allclose(_ridge_logistic(x, y, lam), ref, atol=1e-5)


def test_classifier_finds_no_shift_between_draws_of_one_population(development):
    aucs = []
    for seed in (21, 22, 23):
        external = _same_population(development, seed)
        fd, fe = participant_features(development.dataset), participant_features(external)
        res = domain_classifier_auc(fd, fe, bootstrap_replicates=200, seed=seed)
        assert res.auc_lo <= res.auc <= res.auc_hi
        aucs.append(res.auc)
    assert abs(np.mean(aucs) - 0.5) < 0.06


def test_classifier_and_differences_detect_an_age_shift(development):
    external = _same_population(development, 24)
    external.participants["age_baseline_years"] += 10.0
    report = covariate_shift(development.dataset, external, bootstrap_replicates=200)
    assert report.classifier.auc > 0.75
    assert report.classifier.auc_lo > 0.5
    assert "age_baseline_years" in report.flagged
    assert report.classifier.coefficients.index[0] == "age_baseline_years"
    age = report.differences.set_index("feature").loc["age_baseline_years", "smd"]
    assert age > 0.5
    inside = report.overlap.set_index("feature").loc["age_baseline_years", "share_inside"]
    assert inside < 0.9


def test_report_flags_new_envelope_codes_and_serialises(development):
    external = _same_population(development, 25, n=120)
    external.participants.loc[external.participants.index[:30], "cohort"] = "Healthy control"
    report = covariate_shift(development.dataset, external, bootstrap_replicates=100)
    assert "ENV003" in report.envelope_new
    assert "ENV003" not in report.envelope_development
    assert report.n_external == 120
    text = report.to_markdown()
    assert "domain classifier AUC" in text and "ENV003" in text
    payload = json.loads(json.dumps(report.to_dict()))
    assert payload["classifier"]["folds"] == 5
    assert any(r["feature"] == "cohort=Healthy control" for r in payload["differences"])
    ax = report.plot()
    assert "AUC" in ax.get_title()


def test_report_is_reproducible_under_a_seed(development):
    external = _same_population(development, 26, n=100)
    a = covariate_shift(development.dataset, external, bootstrap_replicates=50, seed=5)
    b = covariate_shift(development.dataset, external, bootstrap_replicates=50, seed=5)
    assert a.classifier.auc == b.classifier.auc and a.classifier.auc_lo == b.classifier.auc_lo


def test_input_checks(development):
    small = development.dataset.subset(development.dataset.participant_ids[:5])
    with pytest.raises(ValueError, match="at least 10 participants"):
        covariate_shift(development.dataset, small)
    with pytest.raises(ValueError, match="coverage"):
        covariate_shift(development.dataset, development.dataset, coverage=1.0)
    fd = participant_features(development.dataset)
    with pytest.raises(ValueError, match="folds"):
        domain_classifier_auc(fd, fd, folds=1)
    with pytest.raises(ValueError, match="penalty"):
        domain_classifier_auc(fd, fd, penalty=0)
    flat = pd.DataFrame({"x": [1.0] * 10})
    with pytest.raises(ValueError, match="no feature varies"):
        domain_classifier_auc(flat, flat)
