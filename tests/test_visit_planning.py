"""Cost-aware, multi-endpoint visit planning for the living twin."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from symphony_dt import constants as C
from symphony_dt.data import Standardisation, simulate_cohort
from symphony_dt.twin import ParticipantTwin, PopulationDraws, VisitPlan, plan_visits

CANDIDATES = [0.25, 0.5, 1.0, 1.5]


@pytest.fixture(scope="module")
def setting():
    cohort = simulate_cohort(30, seed=7)
    ds = cohort.dataset
    pid = ds.participant_ids[3]
    hist = ds.subset([pid])
    keep = sorted(hist.observations["time_days"].unique())[1]
    hist.observations = hist.observations[hist.observations["time_days"] <= keep]
    hist.visits = hist.visits[hist.visits["time_days"] <= keep]
    pop = PopulationDraws.from_thetas([cohort.theta], source="oracle")
    std = Standardisation.fit(ds)
    twin = ParticipantTwin.create(pop, hist, standardisation=std, n_particles=150, seed=1)
    return twin, pop, hist, std


def test_one_endpoint_matches_next_visit_exactly(setting):
    twin = setting[0]
    for cand in (0.25, 1.0):
        reference = twin.next_visit([cand], target_years=2.0, endpoint="moca", n_outcomes=10, seed=5)
        plan = twin.plan_visits([cand], endpoints=["moca"], assess=["moca"], n_outcomes=10, seed=5)
        row = plan.table.iloc[0]
        assert row["value"] == pytest.approx(reference["variance_reduction"].iloc[0], rel=1e-12, abs=1e-15)
        assert row["cost"] == 1.0 and row["value_per_cost"] == row["value"] and row["rank"] == 1
        detail = plan.endpoint_table.iloc[0]
        assert detail["prior_variance"] == pytest.approx(reference["prior_variance"].iloc[0], rel=1e-12)
        assert detail["information_gain_nats"] == pytest.approx(reference["information_gain_nats"].iloc[0], rel=1e-12)


def test_shared_path_gives_one_prior_and_reproducible_ranks(setting):
    twin = setting[0]
    plan = plan_visits(twin, CANDIDATES, n_outcomes=8, seed=2)
    assert isinstance(plan, VisitPlan) and len(plan.table) == len(CANDIDATES)
    prior = plan.endpoint_table.groupby("endpoint")["prior_variance"].nunique()
    assert (prior == 1).all()
    assert list(plan.table["rank"]) == [1, 2, 3, 4]
    assert plan.table["value_per_cost"].is_monotonic_decreasing
    again = plan_visits(twin, CANDIDATES, n_outcomes=8, seed=2)
    assert again.table.equals(plan.table)
    reductions = plan.table[[f"reduction_{e}" for e in C.ENDPOINTS]].to_numpy()
    assert np.allclose(plan.table["value"], reductions.mean(axis=1), rtol=0, atol=1e-12)
    assert sum(plan.weights.values()) == pytest.approx(1.0)
    assert "| rank |" in plan.to_markdown()


def test_cost_divides_value_and_can_change_the_rank(setting):
    twin = setting[0]
    base = plan_visits(twin, CANDIDATES, n_outcomes=8, seed=2)
    top, second = base.table.iloc[0], base.table.iloc[1]
    doubled = plan_visits(
        twin,
        CANDIDATES,
        n_outcomes=8,
        seed=2,
        visit_cost={c: 2.0 if c == top["visit_in_years"] else 1.0 for c in CANDIDATES},
    )
    row = doubled.table.set_index("visit_in_years").loc[top["visit_in_years"]]
    assert row["value"] == top["value"] and row["cost"] == 2.0
    assert row["value_per_cost"] == pytest.approx(top["value_per_cost"] / 2, rel=1e-12)
    factor = 1.5 * top["value_per_cost"] / second["value_per_cost"]
    flipped = plan_visits(
        twin, CANDIDATES, n_outcomes=8, seed=2, visit_cost=lambda t: factor if t == top["visit_in_years"] else 1.0
    )
    assert flipped.table.iloc[0]["visit_in_years"] == second["visit_in_years"]
    assert flipped.table.set_index("visit_in_years").loc[top["visit_in_years"], "rank"] > 1
    burden = plan_visits(twin, [0.5], n_outcomes=4, seed=2, visit_cost=2.0, assessment_cost={"moca": 0.5, "updrs3": 1})
    assert burden.table.iloc[0][["visit_cost", "assessment_cost", "cost"]].tolist() == [2.0, 1.5, 3.5]


def test_zero_weight_removes_an_endpoint(setting):
    twin = setting[0]
    weighted = plan_visits(
        twin, CANDIDATES, weights={"updrs3": 3.0, "moca": 1.0, "scopa_aut": 0.0}, n_outcomes=8, seed=4
    )
    dropped = plan_visits(
        twin, CANDIDATES, endpoints=["updrs3", "moca"], weights={"updrs3": 3, "moca": 1}, n_outcomes=8, seed=4
    )
    a = weighted.table.set_index("visit_in_years").sort_index()
    b = dropped.table.set_index("visit_in_years").sort_index()
    assert np.allclose(a["value"], b["value"], rtol=0, atol=1e-12)
    assert np.allclose(a["value"], 0.75 * a["reduction_updrs3"] + 0.25 * a["reduction_moca"], rtol=0, atol=1e-12)
    assert weighted.weights == {"updrs3": 0.75, "moca": 0.25, "scopa_aut": 0.0}
    absent = plan_visits(twin, CANDIDATES, weights={"updrs3": 1.0}, n_outcomes=8, seed=4)
    assert np.allclose(absent.table["value"], absent.table["reduction_updrs3"], rtol=0, atol=1e-12)


def test_assessing_nothing_has_zero_value(setting):
    twin = setting[0]
    plan = plan_visits(twin, CANDIDATES, assess=[], visit_cost=2.0, n_outcomes=4)
    assert (plan.table["value"] == 0).all() and (plan.table["value_per_cost"] == 0).all()
    assert (plan.table["assess"] == "none").all() and (plan.table["cost"] == 2.0).all()
    detail = plan.endpoint_table
    assert (detail["expected_posterior_variance"] == detail["prior_variance"]).all()


def test_uninformative_measurement_has_near_zero_value(setting):
    _, pop, hist, std = setting
    noisy = dataclasses.replace(pop, sigma_obs=pop.sigma_obs * 1e4)
    twin = ParticipantTwin.create(noisy, hist, standardisation=std, n_particles=150, seed=1)
    plan = plan_visits(twin, [0.5, 1.0], n_outcomes=8, seed=1)
    reductions = plan.table[[f"reduction_{e}" for e in C.ENDPOINTS]].to_numpy()
    assert np.abs(reductions).max() < 0.02


def test_subsets_score_every_assessed_set(setting):
    twin = setting[0]
    costs = {"updrs3": 1.0, "moca": 0.5, "scopa_aut": 0.25}
    plan = plan_visits(twin, [0.5, 1.0], assessment_cost=costs, subsets=True, n_outcomes=6, seed=3)
    assert len(plan.table) == 2 * 7 and set(plan.table["n_assessed"]) == {1, 2, 3}
    for row in plan.table.itertuples():
        assert row.cost == pytest.approx(1.0 + sum(costs[e] for e in row.assess.split("+")))
    full = plan_visits(twin, [0.5, 1.0], assessment_cost=costs, n_outcomes=6, seed=3).table
    joined = plan.table[plan.table["n_assessed"] == 3].set_index("visit_in_years").sort_index()
    assert np.allclose(joined["value"], full.set_index("visit_in_years").sort_index()["value"], rtol=0, atol=1e-12)


def test_candidates_outside_the_window_are_dropped(setting):
    twin = setting[0]
    plan = twin.plan_visits([-1.0, 0.0, 0.5, 2.0, 3.0], target_years=2.0, n_outcomes=4)
    assert plan.table["visit_in_years"].tolist() == [0.5]
    empty = twin.plan_visits([0.0, 2.5], target_years=2.0, n_outcomes=4)
    assert empty.table.empty and empty.endpoint_table.empty
    assert "value_per_cost" in empty.table.columns


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"endpoints": ["gait"]}, "unknown endpoints"),
        ({"endpoints": []}, "at least one"),
        ({"endpoints": ["moca", "moca"]}, "repeat"),
        ({"assess": ["gait"]}, "unknown assess"),
        ({"weights": {"updrs3": -1.0}}, "non-negative"),
        ({"weights": {"updrs3": 0.0}}, "positive"),
        ({"endpoints": ["moca"], "weights": {"updrs3": 1.0}}, "not targets"),
        ({"visit_cost": -1.0}, "non-negative"),
        ({"visit_cost": float("nan")}, "non-negative"),
        ({"visit_cost": 0.0}, "total cost"),
        ({"visit_cost": {0.25: 1.0}}, "no entry"),
        ({"assessment_cost": {"gait": 1.0}}, "unknown endpoints"),
        ({"assessment_cost": {"moca": -2.0}}, "non-negative"),
        ({"target_years": 0.0}, "target_years"),
        ({"n_outcomes": 0}, "n_outcomes"),
        ({"assess": [], "subsets": True}, "subsets"),
    ],
)
def test_invalid_inputs_raise(setting, kwargs, message):
    with pytest.raises(ValueError, match=message):
        plan_visits(setting[0], [0.25, 0.5], **kwargs)
    with pytest.raises(ValueError, match="finite"):
        plan_visits(setting[0], [float("inf")])


def test_plot_visit_plan(setting):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plan = plan_visits(setting[0], [0.5, 1.0], subsets=True, assess=["moca", "updrs3"], n_outcomes=4)
    ax = plan.plot()
    assert len(ax.get_lines()) >= 3
    plt.close("all")
