"""The benchmark's reusable parts: scenarios, held-out targets, external predictions and population routes."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from symphony_dt import constants as C
from symphony_dt.bench import (
    PREDICTION_COLUMNS,
    benchmark_scenario,
    benchmark_targets,
    run_benchmark,
    score_predictions,
    twin_predictions,
)
from symphony_dt.twin import PopulationDraws

SMALL = {"n": 40, "n_test": 12}


@pytest.fixture(scope="module")
def scenario():
    return benchmark_scenario("sparse", **SMALL)


def _truth(scenario, targets):
    obs = scenario.dataset.observations.astype({"participant_id": str})
    return targets.merge(obs, on=["participant_id", "endpoint", "time_days"], how="left")


def test_targets_are_exactly_the_test_futures(scenario):
    history, targets = benchmark_targets(scenario)
    anchor_days = scenario.split.anchor_years * C.DAYS_PER_YEAR
    tests = {scenario.participant_ids[i] for i in scenario.split.test_index}
    obs, seen = scenario.dataset.observations, history.observations
    assert not (seen["participant_id"].isin(tests) & (seen["time_days"] > anchor_days)).any()
    train = obs[~obs["participant_id"].isin(tests)]
    assert len(seen[~seen["participant_id"].isin(tests)]) == len(train)
    assert train["time_days"].max() > anchor_days
    assert len(seen) + len(targets) == len(obs)
    assert len(targets) == len(scenario.split.meta) and "value" not in targets
    assert set(targets["participant_id"]) <= tests
    assert (targets["time_days"] > anchor_days).all() and (targets["horizon_years"] > 0).all()
    truth = _truth(scenario, targets)
    assert np.array_equal(truth["value"].to_numpy(float), scenario.split.meta["y"].to_numpy(float))
    again = benchmark_scenario("sparse", **SMALL)
    assert again.split.test_index == scenario.split.test_index
    with pytest.raises(ValueError, match="unknown scenario"):
        benchmark_scenario("nope")


def test_twin_run_and_its_draws_as_an_external_table_score_identically(scenario):
    table = run_benchmark(["sparse"], **SMALL, n_particles=100, n_samples=100)
    assert set(table["population_kind"]) == {"oracle"} and set(table["population"]) == {"oracle:sparse"}
    preds = twin_predictions(scenario, n_particles=100, n_samples=100)
    assert tuple(preds.columns) == PREDICTION_COLUMNS
    shuffled = preds.sample(frac=1.0, random_state=3)
    external = score_predictions(scenario, shuffled, label="twin")
    pd.testing.assert_frame_equal(table.drop(columns=["population", "population_kind"]), external)


def test_a_method_that_predicts_the_truth_scores_full_coverage_and_zero_crps(scenario):
    _, targets = benchmark_targets(scenario)
    truth = _truth(scenario, targets)
    preds = pd.concat([truth.assign(draw=d) for d in range(5)])[list(PREDICTION_COLUMNS)]
    table = score_predictions(scenario, preds, label="perfect")
    own = table[table["method"].isin(["perfect", "perfect_all"])].set_index(["endpoint", "window", "method", "metric"])
    assert len(own) and not table["method"].isin(["twin", "twin_all"]).any()
    assert (own.xs("c95", level="metric")["estimate"] == 1.0).all()
    assert (own.xs("c50", level="metric")["estimate"] == 1.0).all()
    assert np.allclose(own.xs("crps", level="metric")[["estimate", "lower", "upper"]], 0.0, atol=1e-9)
    assert np.allclose(own.xs("ae", level="metric")["estimate"], 0.0)
    diffs = table[table["metric"] == "crps_diff_perfect_minus_locf"]
    assert len(diffs) and (diffs["estimate"] <= 0).all()


def test_predictions_are_validated_strictly(scenario):
    _, targets = benchmark_targets(scenario)
    truth = _truth(scenario, targets)
    good = pd.concat([truth.assign(draw=d) for d in range(3)])[list(PREDICTION_COLUMNS)].reset_index(drop=True)
    first = good.iloc[0]
    one = (good[["participant_id", "endpoint", "time_days"]] == first[["participant_id", "endpoint", "time_days"]]).all(
        axis=1
    )
    cases = {
        "lack the columns": good.drop(columns=["draw"]),
        "missing values": good.assign(value=np.where(good.index == 0, np.nan, good["value"])),
        "whole-day": good.assign(time_days=good["time_days"] + 0.5),
        "miss 1 of": good[~one],
        "not held out": pd.concat([good, good.iloc[[0]].assign(time_days=99999)]),
        "repeats a draw": pd.concat([good, good.iloc[[0]]]),
        "draw counts differ": good.drop(index=good.index[one][-1]),
        "outside the scale bounds": good.assign(value=np.where(good.index == 0, 500.0, good["value"])),
    }
    for message, bad in cases.items():
        with pytest.raises(ValueError, match=message):
            score_predictions(scenario, bad)


def test_population_routes_are_checked_and_recorded(scenario):
    with pytest.raises(ValueError, match="population must be"):
        run_benchmark(["sparse"], population="nope")
    with pytest.raises(ValueError, match="fit_options applies only"):
        run_benchmark(["sparse"], fit_options={"chains": 1})
    mine = PopulationDraws.from_thetas([scenario.theta], source="mine")
    table = run_benchmark(["sparse"], n=20, n_test=4, population=mine, n_particles=50, n_samples=50)
    assert set(table["population_kind"]) == {"supplied"} and set(table["population"]) == {"mine"}
