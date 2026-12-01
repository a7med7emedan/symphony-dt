"""Delta adjustment for data missing not at random: known answers, clipping, tipping points and a simulation."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from symphony_dt.data.simulate import simulate_cohort
from symphony_dt.evaluate import (
    WORSE_DIRECTION,
    delta_adjustment,
    event_indicator,
    event_probability,
    fit_lmm_em,
    lmm_condition,
)


def _case(k=1, n_obs=12, n_imp=8, n_draws=200, centre=40.0, spread=3.0, seed=0, last=None, time=1.0):
    """Observed and imputed rows of one endpoint at one time, with draws around `centre`."""
    rng = np.random.default_rng(seed)
    observed = pd.DataFrame(
        {"i": np.arange(n_obs), "k": k, "horizon": time, "y": np.round(rng.normal(centre, spread, n_obs))}
    )
    imputed = pd.DataFrame({"i": n_obs + np.arange(n_imp), "k": k, "horizon": time})
    draws = rng.normal(centre, spread, size=(n_draws, n_imp))
    if last is not None:
        observed["last"] = last
        imputed["last"] = last
    return observed, draws, imputed


def _cell(result, delta, endpoint="updrs3", time=1.0):
    t = result.table
    row = t[(t["endpoint"] == endpoint) & np.isclose(t["horizon"], time) & np.isclose(t["delta"], delta)]
    assert len(row) == 1
    return row.iloc[0]


def test_delta_zero_reproduces_the_missing_at_random_summary():
    observed, draws, imputed = _case(last=38.0)
    res = delta_adjustment(observed, draws, imputed, deltas=(0.0, 2.0), level=0.9, min_cell=1)
    row = _cell(res, 0.0)
    y = observed["y"].to_numpy()
    per_draw = (y.sum() + draws.sum(axis=1)) / 20
    assert row["mean"] == pytest.approx(per_draw.mean(), abs=1e-12)
    lo, hi = np.quantile(per_draw, [0.05, 0.95])
    assert (row["mean_lo"], row["mean_hi"]) == pytest.approx((lo, hi), abs=1e-12)
    assert (row["n"], row["n_observed"], row["n_imputed"]) == (20, 12, 8)
    assert row["share_imputed"] == pytest.approx(0.4)
    # Observed rows follow event_indicator and imputed rows event_probability, the code of record.
    obs_events = sum(event_indicator(v, 38.0, 1) for v in y)
    imp_events = sum(event_probability(draws[:, j], 38.0, 1) for j in range(draws.shape[1]))
    assert row["event_share"] == pytest.approx((obs_events + imp_events) / 20, abs=1e-12)
    assert res.n_draws == 200
    assert res.level == 0.9


@pytest.mark.parametrize(("k", "endpoint", "centre"), [(1, "updrs3", 40.0), (2, "moca", 20.0), (3, "scopa_aut", 25.0)])
def test_mean_shifts_by_delta_times_the_share_imputed(k, endpoint, centre):
    observed, draws, imputed = _case(k=k, centre=centre, spread=1.0)
    res = delta_adjustment(observed, draws, imputed, deltas=(-2.0, 1.0, 3.5, 6.0), min_cell=1)
    base = _cell(res, 0.0, endpoint)
    for d in (-2.0, 1.0, 3.5, 6.0):
        row = _cell(res, d, endpoint)
        shift = WORSE_DIRECTION[k] * d * 0.4
        assert row["mean"] - base["mean"] == pytest.approx(shift, abs=1e-9)
        assert row["mean_lo"] - base["mean_lo"] == pytest.approx(shift, abs=1e-9)
        assert row["mean_hi"] - base["mean_hi"] == pytest.approx(shift, abs=1e-9)
    # Worse is higher for UPDRS-III and SCOPA-AUT, lower for MoCA.
    assert WORSE_DIRECTION == {1: 1, 2: -1, 3: 1}


def test_clipping_holds_at_the_floor_and_the_ceiling():
    obs_moca = pd.DataFrame({"i": [0, 1], "k": 2, "horizon": 1.0, "y": [30.0, 28.0]})
    obs_up = pd.DataFrame({"i": [0, 1], "k": 1, "horizon": 1.0, "y": [0.0, 2.0]})
    imputed = pd.DataFrame({"i": [2, 3, 2, 3], "k": [2, 2, 1, 1], "horizon": 1.0})
    draws = np.array([[29.0, 27.0, 1.0, 3.0], [30.0, 28.0, 0.0, 4.0]])
    observed = pd.concat([obs_moca, obs_up], ignore_index=True)
    res = delta_adjustment(observed, draws, imputed, deltas=(-5.0, 200.0), min_cell=1)
    # Delta -5 is better health: MoCA rises to its ceiling of 30, UPDRS-III falls to its floor of 0.
    assert _cell(res, -5.0, "moca")["mean"] == pytest.approx((30 + 28 + 30 + 30) / 4)
    assert _cell(res, -5.0, "updrs3")["mean"] == pytest.approx((0 + 2 + 0 + 0) / 4)
    # Delta 200 is worse health beyond each scale: MoCA falls to 0, UPDRS-III rises to 132.
    assert _cell(res, 200.0, "moca")["mean"] == pytest.approx((30 + 28 + 0 + 0) / 4)
    assert _cell(res, 200.0, "updrs3")["mean"] == pytest.approx((0 + 2 + 132 + 132) / 4)


def test_with_no_missing_outcomes_nothing_changes():
    observed = pd.DataFrame({"i": np.arange(10), "k": 1, "horizon": 2.0, "y": np.arange(10.0) + 20, "last": 21.0})
    imputed = pd.DataFrame({"i": pd.Series(dtype=int), "k": pd.Series(dtype=int), "horizon": [], "last": []})
    res = delta_adjustment(observed, np.zeros((0, 0)), imputed, deltas=(0.0, 5.0, 10.0), min_cell=1)
    rows = res.table
    assert len(rows) == 3
    assert np.allclose(rows["mean"], 24.5)
    assert np.allclose(rows["mean_lo"], 24.5)
    assert np.allclose(rows["mean_hi"], 24.5)
    assert np.allclose(rows["share_imputed"], 0.0)
    assert np.allclose(rows["event_share"], np.mean([event_indicator(v, 21.0, 1) for v in range(20, 30)]))
    # Draws with a draw axis but no imputed rows give the same answer.
    again = delta_adjustment(observed, np.zeros((7, 0)), imputed, deltas=(0.0, 5.0, 10.0), min_cell=1)
    assert np.allclose(again.table["mean"], 24.5)


def test_tipping_point_matches_the_hand_value():
    observed, draws, imputed = _case(spread=1.0, n_imp=5, n_obs=15)
    res = delta_adjustment(observed, draws, imputed, deltas=np.arange(0.0, 21.0, 1.0), min_cell=1)
    mar = _cell(res, 0.0)["mean"]
    # Far from the bounds the mean is mar + 0.25 * delta, so the mean reaches mar + 2.3 at delta 9.2.
    assert res.tipping_point(mar + 2.3, endpoint="updrs3", time=1.0) == pytest.approx(9.2, abs=1e-9)
    lo = _cell(res, 0.0)["mean_lo"]
    assert res.tipping_point(lo + 1.0, endpoint="updrs3", time=1.0, summary="mean_lo") == pytest.approx(4.0, abs=1e-9)
    assert res.tipping_point(mar, endpoint="updrs3", time=1.0) == 0.0
    assert res.tipping_point(mar + 6.0, endpoint="updrs3", time=1.0) is None
    assert res.tipping_point(mar - 1.0, endpoint="updrs3", time=1.0) is None
    with_better = delta_adjustment(observed, draws, imputed, deltas=np.arange(-10.0, 1.0), min_cell=1)
    assert with_better.tipping_point(mar - 1.0, endpoint="updrs3", time=1.0, direction="better") == pytest.approx(-4.0)
    # MoCA moves down as delta rises, and the helper follows the crossing in either sense.
    o2, d2, i2 = _case(k=2, centre=20.0, spread=1.0, n_imp=5, n_obs=15)
    moca = delta_adjustment(o2, d2, i2, deltas=np.arange(0.0, 11.0), min_cell=1)
    mar2 = _cell(moca, 0.0, "moca")["mean"]
    assert moca.tipping_point(mar2 - 1.5, endpoint="moca", time=1.0) == pytest.approx(6.0, abs=1e-9)
    with pytest.raises(ValueError, match="unknown summary"):
        res.tipping_point(1.0, endpoint="updrs3", time=1.0, summary="median")
    with pytest.raises(ValueError, match="direction"):
        res.tipping_point(1.0, endpoint="updrs3", time=1.0, direction="up")
    with pytest.raises(ValueError, match="finite"):
        res.tipping_point(float("nan"), endpoint="updrs3", time=1.0)
    with pytest.raises(ValueError, match="no cell"):
        res.tipping_point(1.0, endpoint="moca", time=1.0)
    with pytest.raises(ValueError, match="not available"):
        res.tipping_point(0.5, endpoint="updrs3", time=1.0, summary="event_share")


def test_event_share_tipping_point_on_a_step():
    # Ten rows from 0 points of change, half imputed with every draw equal: the share steps at delta 5.
    observed = pd.DataFrame({"i": range(5), "k": 1, "horizon": 1.0, "y": 50.0, "last": 50.0})
    imputed = pd.DataFrame({"i": range(5, 10), "k": 1, "horizon": 1.0, "last": 50.0})
    res = delta_adjustment(observed, np.full((4, 5), 50.0), imputed, deltas=(0.0, 4.0, 5.0, 6.0), min_cell=1)
    shares = res.table.set_index("delta")["event_share"]
    assert shares.to_dict() == {0.0: 0.0, 4.0: 0.0, 5.0: 0.5, 6.0: 0.5}
    assert res.tipping_point(0.25, endpoint="updrs3", time=1.0, summary="event_share") == pytest.approx(4.5)


def test_per_endpoint_grids_and_event_rules():
    o1, d1, i1 = _case(k=1, last=40.0)
    o3, d3, i3 = _case(k=3, centre=25.0, last=25.0, seed=1)
    observed = pd.concat([o1, o3], ignore_index=True)
    imputed = pd.concat([i1, i3], ignore_index=True)
    res = delta_adjustment(observed, np.hstack([d1, d3]), imputed, deltas={"updrs3": [2.0, 4.0]}, min_cell=1)
    grids = res.table.groupby("endpoint")["delta"].apply(list).to_dict()
    assert grids == {"updrs3": [0.0, 2.0, 4.0], "scopa_aut": [0.0]}
    # SCOPA-AUT has no event rule, so its event share is missing.
    assert res.table.loc[res.table["endpoint"] == "scopa_aut", "event_share"].isna().all()
    assert res.table.loc[res.table["endpoint"] == "updrs3", "event_share"].notna().all()
    with pytest.raises(ValueError, match="unknown endpoints"):
        delta_adjustment(observed, np.hstack([d1, d3]), imputed, deltas={"updrs": [1.0]})


def test_cells_are_split_by_time_and_small_cells_suppressed():
    o1, d1, i1 = _case(time=1.0, n_obs=12, n_imp=8)
    o2, d2, i2 = _case(time=2.0, n_obs=3, n_imp=2, seed=4)
    observed = pd.concat([o1, o2], ignore_index=True)
    imputed = pd.concat([i1, i2], ignore_index=True)
    res = delta_adjustment(observed, np.hstack([d1, d2]), imputed, deltas=(0.0, 1.0), min_cell=10)
    late = res.table[res.table["horizon"] == 2.0]
    assert late["suppressed"].all()
    assert late[["n", "mean", "event_share"]].isna().all().all()
    assert not res.table.loc[res.table["horizon"] == 1.0, "suppressed"].any()
    assert _cell(res, 0.0)["n"] == 20
    with pytest.raises(ValueError, match="suppressed"):
        res.tipping_point(40.0, endpoint="updrs3", time=2.0)
    assert "suppressed" in res.to_markdown()


def test_custom_time_column_and_outputs():
    observed, draws, imputed = _case(last=38.0)
    observed = observed.rename(columns={"horizon": "years"})
    imputed = imputed.rename(columns={"horizon": "years"})
    res = delta_adjustment(observed, draws, imputed, deltas=(0.0, 3.0), time="years", min_cell=1)
    assert "years" in res.table.columns
    text = res.to_markdown(endpoint="updrs3")
    assert text.startswith("| endpoint | years | delta | share imputed | mean | event share |")
    assert len(text.strip().splitlines()) == 4
    ax = res.plot(reference=41.0)
    assert ax.get_xlabel().startswith("Delta")
    ax = res.plot(endpoint="updrs3", summary="event_share")
    assert ax.get_title() == "updrs3"
    with pytest.raises(ValueError, match="summary"):
        res.plot(summary="median")
    import matplotlib.pyplot as plt

    plt.close("all")


def test_bad_input_raises_clear_errors():
    observed, draws, imputed = _case(last=38.0)

    def run(o=observed, d=draws, i=imputed, **kw):
        return delta_adjustment(o, d, i, **kw)

    with pytest.raises(ValueError, match=r"observed needs columns \['y'\]"):
        run(o=observed.drop(columns="y"))
    with pytest.raises(ValueError, match="imputed needs columns"):
        run(i=imputed.drop(columns="horizon"))
    with pytest.raises(ValueError, match="endpoint indices"):
        run(o=observed.assign(k=4))
    with pytest.raises(ValueError, match="numeric times"):
        run(i=imputed.assign(horizon="one year"))
    with pytest.raises(ValueError, match="more than one row"):
        run(o=pd.concat([observed, observed.iloc[:1]], ignore_index=True))
    with pytest.raises(ValueError, match="both observed and imputed"):
        run(i=imputed.assign(i=observed["i"].iloc[:8].to_numpy()))
    with pytest.raises(ValueError, match="to match the imputed rows"):
        run(d=draws[:, :3])
    with pytest.raises(ValueError, match="to match the imputed rows"):
        run(d=draws[0])
    with pytest.raises(ValueError, match="at least one draw"):
        run(d=np.zeros((0, 8)))
    with pytest.raises(ValueError, match="draws must lie within"):
        run(d=draws + 200)
    with pytest.raises(ValueError, match="observed y must be finite"):
        run(o=observed.assign(y=np.nan))
    with pytest.raises(ValueError, match="in both frames"):
        run(i=imputed.drop(columns="last"))
    with pytest.raises(ValueError, match="'last' must be finite"):
        run(i=imputed.assign(last=np.nan), min_cell=1)
    with pytest.raises(ValueError, match="level"):
        run(level=1.0)
    with pytest.raises(ValueError, match="min_cell"):
        run(min_cell=0)
    with pytest.raises(ValueError, match="deltas"):
        run(deltas=[])
    with pytest.raises(ValueError, match="deltas"):
        run(deltas=[1.0, np.inf])


def test_simulated_dropout_not_at_random_is_bracketed_by_the_deltas():
    """A truth the analysis must bracket: dropout driven by the unseen worsening itself.

    Participants leave, with probability one half, at the first annual visit whose UPDRS-III rose by
    4 points or more. The missing outcome drives its own missingness, so missing at random fails.
    A linear mixed model fitted to the observed data imputes under missing at random.
    """
    dt = np.full(4, 365.0)
    pattern = {"dt_days": dt, "dt_years": dt / 365.25, "observed": np.ones((5, 3), bool)}
    sim = simulate_cohort(300, seed=0, patterns=[pattern])
    obs = sim.dataset.observations
    up = obs[obs["endpoint"] == "updrs3"].assign(h=lambda f: (f["time_days"] / 365).round().astype(int))
    Y = up.pivot(index="participant_id", columns="h", values="value").to_numpy()
    rng = np.random.default_rng(100)
    rise = (np.diff(Y, axis=1) >= 4) & (rng.uniform(size=(len(Y), 4)) < 0.5)
    first = np.where(rise.any(axis=1), rise.argmax(axis=1) + 1, 5)
    H = np.arange(5)
    seen = H[None, :] < first[:, None]
    lmm = fit_lmm_em([(H[s].astype(float), Y[i, s]) for i, s in enumerate(seen)], tol=1e-8)
    o_rows, m_rows, draws = [], [], []
    for i in range(len(Y)):
        bh, Vb = lmm_condition(lmm, H[seen[i]].astype(float), Y[i, seen[i]])
        for h in range(1, 5):
            if seen[i, h]:
                o_rows.append((i, 1, float(h), Y[i, h]))
                continue
            x = np.array([1.0, h])
            sd = np.sqrt(x @ Vb @ x + lmm.s2)
            draws.append(np.clip(rng.normal(x @ (lmm.beta + bh), sd, 200), 0.0, 132.0))
            m_rows.append((i, 1, float(h)))
    observed = pd.DataFrame(o_rows, columns=["i", "k", "horizon", "y"])
    imputed = pd.DataFrame(m_rows, columns=["i", "k", "horizon"])
    res = delta_adjustment(observed, np.column_stack(draws), imputed, deltas=np.arange(0.0, 21.0))
    truth = Y.mean(axis=0)
    for h in (2, 4):
        cell = res.table[res.table["horizon"] == h].sort_values("delta")
        assert cell["share_imputed"].iloc[0] > 0.2
        # Missing at random understates the mean; the delta range spans the true complete-data mean.
        assert cell["mean"].iloc[0] < truth[h] < cell["mean"].iloc[-1]
        tip = res.tipping_point(float(truth[h]), endpoint="updrs3", time=float(h))
        assert tip is not None
        assert 0 < tip < 20
