"""Quantile recalibration: known maps, a too narrow forecast, a calibrated one, bounds, splits and outputs."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from symphony_dt.evaluate import (
    crps_ensemble,
    interval_coverage,
    recalibrate_quantiles,
    split_participants,
)
from symphony_dt.evaluate.recalibrate import _pit
from tests.golden import cases

#: Centre and spread of the simulated truth per endpoint: UPDRS-III, MoCA, SCOPA-AUT.
SPEC = {1: (60.0, 6.0), 2: (20.0, 1.5), 3: (15.0, 4.0)}
UPPER = {1: 132.0, 2: 30.0, 3: 69.0}


def simulate(n_part=300, per=1, m=200, ratio=0.5, seed=1, spec=SPEC, horizons=(1.0,)):
    """Truth y = c + e, e ~ N(0, s^2); the forecast is c + N(0, (ratio s)^2), both clipped to the scale."""
    rng = np.random.default_rng(seed)
    rows, cols = [], []
    for i in range(n_part):
        for k, (mu, s) in spec.items():
            for _ in range(per):
                for h in horizons:
                    c = mu + rng.normal(0, s)
                    y = float(np.clip(c + rng.normal(0, s), 0, UPPER[k]))
                    cols.append(np.clip(c + rng.normal(0, ratio * s, m), 0, UPPER[k]))
                    rows.append((f"P{i:04d}", k, y, h))
    return np.column_stack(cols), pd.DataFrame(rows, columns=["i", "k", "y", "horizon"])


@pytest.fixture(scope="module")
def narrow():
    x, t = simulate(n_part=1000, ratio=0.5, seed=3)
    return x, t, recalibrate_quantiles(x, t, bootstrap_replicates=200)


def _row(res, endpoint, metric):
    return res.table.set_index(["endpoint", "metric"]).loc[(endpoint, metric)]


def test_split_is_by_participant_disjoint_and_seeded():
    ids = np.repeat([f"P{j}" for j in range(37)], 3)
    cal, ev = split_participants(ids, calibration_fraction=0.3, seed=5)
    assert set(cal).isdisjoint(ev) and set(cal) | set(ev) == set(ids)
    assert cal.size == 11 and ev.size == 26
    again = split_participants(ids, calibration_fraction=0.3, seed=5)
    assert np.array_equal(cal, again[0])
    assert not np.array_equal(cal, split_participants(ids, calibration_fraction=0.3, seed=6)[0])
    # Each subset keeps at least one participant at extreme fractions.
    assert [a.size for a in split_participants(["a", "b", "c"], calibration_fraction=0.01)] == [1, 2]
    with pytest.raises(ValueError, match="two participants"):
        split_participants(["a", "a"])
    with pytest.raises(ValueError, match="calibration_fraction"):
        split_participants(ids, calibration_fraction=1.0)


def test_the_map_is_the_quantile_function_of_the_pit_values():
    # Ensemble: exact standard normal quantiles. Truth: N(0, 2^2). The PIT is Phi(y), so its
    # tau-quantile is Phi(2 z_tau) in closed form.
    n, m = 6000, 400
    ens = stats.norm.ppf((np.arange(1, m + 1) - 0.5) / m) + 60.0
    rng = np.random.default_rng(0)
    y = 60.0 + 2.0 * rng.standard_normal(n)
    t = pd.DataFrame({"i": np.arange(n), "k": 1, "y": y})
    x = np.repeat(ens[:, None], n, axis=1)
    res = recalibrate_quantiles(x, t, smoothing="none", bootstrap_replicates=20)
    rmap = res.maps[("updrs3", "all")]
    for tau in (0.1, 0.25, 0.5, 0.75, 0.9):
        assert rmap(tau) == pytest.approx(stats.norm.cdf(2 * stats.norm.ppf(tau)), abs=0.015)
    assert rmap.max_shift() > 0.15
    assert rmap.n_participants == len(res.calibration_ids) and rmap.n_targets == rmap.n_participants


def test_pit_randomises_ties_at_the_floor():
    m, n = 100, 4000
    x = np.zeros((m, n))
    x[30:] = np.linspace(1, 20, m - 30)[:, None]
    y, lo, hi = np.zeros(n), np.zeros(n), np.full(n, 69.0)
    u = np.random.default_rng(1).uniform(size=n)
    plain = _pit(x, y, lo, hi, u, "none")
    # 30 of 100 draws sit at the floor, so a floor observation has PIT uniform on [0, 0.3].
    assert plain.max() <= 0.3 and plain.mean() == pytest.approx(0.15, abs=0.01)
    dressed = _pit(x, y, lo, hi, u, "kernel")
    assert dressed.min() >= 0 and 0.3 <= dressed.max() < 0.5
    # A ceiling observation lies in [F(ceiling-), 1].
    top = _pit(x, hi, lo, hi, u, "kernel")
    assert np.all((top > 0.99) & (top <= 1.0))


def test_too_narrow_forecast_is_widened_to_nominal_coverage(narrow):
    x, t, res = narrow
    for endpoint in ("updrs3", "moca", "scopa_aut"):
        c95 = _row(res, endpoint, "coverage_95")
        # Half the spread: before, coverage is near P(|Z| < 0.98) = 0.67, far below 0.95.
        assert c95["before"] < 0.8 and c95["before_hi"] < 0.9
        assert abs(c95["after"] - 0.95) < 0.03
        assert c95["after_lo"] <= 0.95 + 0.03
        assert abs(_row(res, endpoint, "coverage_50")["after"] - 0.5) < 0.06
        crps = _row(res, endpoint, "crps")
        assert crps["after"] < crps["before"] and crps["difference_hi"] < 0
        assert res.maps[(endpoint, "all")].max_shift() > 0.1
    assert set(res.calibration_ids).isdisjoint(res.evaluation_ids)
    assert set(res.calibration_ids) | set(res.evaluation_ids) == set(t["i"])


def test_plain_ensemble_cannot_reach_beyond_its_draws():
    # Without kernel dressing the recalibrated 95% interval stops at the most extreme draw.
    x, t = simulate(n_part=400, ratio=0.5, seed=3)
    res = recalibrate_quantiles(x, t, smoothing="none", bootstrap_replicates=50)
    c95 = _row(res, "updrs3", "coverage_95")
    assert c95["before"] < c95["after"] < 0.92


def test_scores_match_the_metrics_of_record(narrow):
    x, t, res = narrow
    ev = np.flatnonzero(t["i"].isin(res.evaluation_ids) & (t["k"] == 2))
    cov = np.mean([interval_coverage(x[:, q], t["y"][q], 0.8) for q in ev])
    crps = np.mean([crps_ensemble(x[:, q], t["y"][q]) for q in ev])
    row = _row(res, "moca", "coverage_80")
    assert row["before"] == pytest.approx(cov, abs=1e-4)
    assert _row(res, "moca", "crps")["before"] == pytest.approx(crps, abs=1e-4)
    assert row["n_evaluation_targets"] == ev.size
    assert row["n_evaluation_participants"] == len(res.evaluation_ids)
    after = res.apply(x[:, ev], t.iloc[ev])
    cov_after = np.mean([interval_coverage(after[:, j], t["y"][q], 0.8) for j, q in enumerate(ev)])
    assert row["after"] == pytest.approx(cov_after, abs=1e-4)
    assert row["difference"] == pytest.approx(row["after"] - row["before"], abs=2e-4)


def test_calibrated_forecast_is_left_almost_unchanged():
    x, t = simulate(n_part=1000, ratio=1.0, seed=8)
    plain = recalibrate_quantiles(x, t, smoothing="none", bootstrap_replicates=100)
    for rmap in plain.maps.values():
        # The map is the identity up to sampling error: within the 99% DKW band of an empirical CDF.
        assert rmap.max_shift() < 1.63 / np.sqrt(rmap.n_targets)
    res = recalibrate_quantiles(x, t, bootstrap_replicates=100)
    for endpoint in ("updrs3", "moca", "scopa_aut"):
        for level in (50, 80, 95):
            row = _row(res, endpoint, f"coverage_{level}")
            # Before and after differ by little more than the sampling error of the map.
            assert abs(row["difference"]) < 0.04
        crps = _row(res, endpoint, "crps")
        assert abs(crps["difference"]) < 0.01 * crps["before"]
    ev = np.flatnonzero(t["i"].isin(res.evaluation_ids))
    after = res.apply(x[:, ev], t.iloc[ev])
    s = np.array([SPEC[k][1] for k in t["k"].iloc[ev]])
    q_before = np.quantile(x[:, ev], [0.025, 0.5, 0.975], axis=0)
    q_after = np.quantile(after, [0.025, 0.5, 0.975], axis=0)
    assert np.mean(np.abs(q_after - q_before) / s) < 0.12


@pytest.mark.parametrize("smoothing", ["kernel", "none"])
def test_recalibrated_draws_stay_inside_the_bounds_with_mass_at_the_floor(smoothing):
    spec = {3: (2.0, 4.0)}
    x, t = simulate(n_part=300, ratio=0.5, seed=4, spec=spec)
    assert (t["y"] == 0).mean() > 0.2 and (x == 0).mean() > 0.1
    res = recalibrate_quantiles(x, t, smoothing=smoothing, bootstrap_replicates=50)
    after = res.apply(x, t)
    assert after.min() >= 0.0 and after.max() <= 69.0
    assert (after == 0).mean() > 0.1
    row = _row(res, "scopa_aut", "coverage_95")
    assert row["after"] > row["before"] + 0.1


def test_a_point_mass_forecast_stays_a_point_mass():
    # Quantiles of a point mass are that value at every level, whatever the map.
    x, t = simulate(n_part=100, ratio=0.5, seed=9, spec={2: (20.0, 1.5)})
    x[:, :10] = 25.0
    x[:, 10:20] = 30.0
    res = recalibrate_quantiles(x, t, bootstrap_replicates=20)
    after = res.apply(x, t)
    assert np.all(after[:, :10] == 25.0) and np.all(after[:, 10:20] == 30.0)
    assert res.maps[("moca", "all")].max_shift() > 0.1


def test_explicit_calibration_ids_are_used(narrow):
    x, t, _ = narrow
    ids = sorted(set(t["i"]))[:150]
    res = recalibrate_quantiles(x, t, calibration_ids=ids, smoothing="none", bootstrap_replicates=20)
    assert list(res.calibration_ids) == ids
    assert len(res.evaluation_ids) == 850 and set(ids).isdisjoint(res.evaluation_ids)
    assert res.maps[("moca", "all")].n_participants == 150


def test_horizon_windows_and_pooling():
    x, t = simulate(n_part=200, ratio=1.0, seed=5, horizons=(1.0, 2.0, 5.0))
    # Make the forecasts at horizon 2 too narrow: shrink them towards their own median.
    far = np.flatnonzero(t["horizon"] == 2.0)
    med = np.median(x[:, far], axis=0)
    x[:, far] = med + 0.4 * (x[:, far] - med)
    res = recalibrate_quantiles(x, t, horizon_edges=(0, 1.5, 3), smoothing="none", bootstrap_replicates=20)
    near, late = res.maps[("updrs3", "0 to 1.5")], res.maps[("updrs3", "1.5 to 3")]
    assert late.max_shift() > near.max_shift() + 0.1
    # Horizon 5 lies outside every window, so those targets have no map.
    with pytest.raises(ValueError, match="no recalibration map"):
        res.apply(x, t)
    loose = res.apply(x, t, strict=False)
    out = np.flatnonzero(t["horizon"] == 5.0)
    assert np.array_equal(loose[:, out], x[:, out])
    assert not np.array_equal(loose[:, far], x[:, far])
    pooled = recalibrate_quantiles(x, t, pool_endpoints=True, smoothing="none", bootstrap_replicates=20)
    assert list(pooled.maps) == [("pooled", "all")]
    assert pooled.apply(x[:, :5], t.iloc[:5]).shape == (x.shape[0], 5)
    with pytest.raises(ValueError, match="horizon column"):
        res.apply(x, t.drop(columns="horizon"))


def test_small_endpoints_are_suppressed():
    x, t = simulate(n_part=60, ratio=0.5, seed=6)
    keep = (t["k"] != 2) | t["i"].isin([f"P{j:04d}" for j in range(12)])
    x, t = x[:, keep.to_numpy()], t[keep].reset_index(drop=True)
    res = recalibrate_quantiles(x, t, min_cell=10, smoothing="none", bootstrap_replicates=20)
    moca = res.table[res.table["endpoint"] == "moca"]
    assert moca["suppressed"].all() and moca[["before", "after", "n_evaluation_participants"]].isna().all().all()
    assert ("moca", "all") not in res.maps
    assert not res.table[res.table["endpoint"] == "updrs3"]["suppressed"].any()
    assert "suppressed" in res.to_markdown() and "<10" in res.to_markdown()
    assert set(res.pit_histogram["endpoint"]) == {"updrs3", "scopa_aut"}
    with pytest.raises(ValueError, match="moca"):
        res.apply(x, t)


def test_score_fold_targets_are_accepted():
    sp, _, _, draws = cases.fold_case(1)
    res = recalibrate_quantiles(draws, sp.meta, min_cell=5, bootstrap_replicates=20)
    assert set(res.table["endpoint"]) == {"updrs3", "moca", "scopa_aut"}
    assert res.table["n_evaluation_participants"].max() <= sp.meta["i"].nunique()


def test_bad_input_raises_clear_errors(narrow):
    x, t, res = narrow
    with pytest.raises(ValueError, match="draws must be"):
        recalibrate_quantiles(x[:, :-1], t)
    with pytest.raises(ValueError, match="two draws"):
        recalibrate_quantiles(x[:1], t)
    bad = x.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        recalibrate_quantiles(bad, t)
    with pytest.raises(ValueError, match="columns"):
        recalibrate_quantiles(x, t.drop(columns="y"))
    with pytest.raises(TypeError, match="DataFrame"):
        recalibrate_quantiles(x, t.to_numpy())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="endpoint index"):
        recalibrate_quantiles(x, t.assign(k=4))
    with pytest.raises(ValueError, match="finite"):
        recalibrate_quantiles(x, t.assign(y=np.nan))
    with pytest.raises(ValueError, match="observed values lie outside"):
        recalibrate_quantiles(x, t.assign(y=-1.0))
    with pytest.raises(ValueError, match="draws lie outside"):
        recalibrate_quantiles(x + 200, t)
    with pytest.raises(ValueError, match="calibration_fraction"):
        recalibrate_quantiles(x, t, calibration_fraction=0.0)
    with pytest.raises(ValueError, match="not participants"):
        recalibrate_quantiles(x, t, calibration_ids=["nobody"])
    with pytest.raises(ValueError, match="non-empty"):
        recalibrate_quantiles(x, t, calibration_ids=sorted(set(t["i"])))
    with pytest.raises(ValueError, match="levels"):
        recalibrate_quantiles(x, t, levels=(0.5, 1.0))
    with pytest.raises(ValueError, match="smoothing"):
        recalibrate_quantiles(x, t, smoothing="spline")
    with pytest.raises(ValueError, match="horizon_edges"):
        recalibrate_quantiles(x, t, horizon_edges=(1.0, 1.0))
    with pytest.raises(ValueError, match="horizon column"):
        recalibrate_quantiles(x, t.drop(columns="horizon"), horizon_edges=(0, 2))
    for kw, msg in (("min_cell", "min_cell"), ("grid_size", "grid_size"), ("bootstrap_replicates", "bootstrap")):
        with pytest.raises(ValueError, match=msg):
            recalibrate_quantiles(x, t, **{kw: 0})
    with pytest.raises(ValueError, match="draws lie outside"):
        res.apply(x - 100, t)


def test_markdown_and_plots(narrow):
    import matplotlib.pyplot as plt

    _, _, res = narrow
    md = res.to_markdown()
    lines = md.strip().splitlines()
    assert lines[0].startswith("| endpoint | participants | metric")
    assert len(lines) == 2 + 3 * 4
    assert "| updrs3 | 500 / 500 | coverage_95 | 0.95 |" in md and "crps" in md
    assert "[-" in md  # the CRPS difference interval is signed
    ax = res.plot()
    assert ax.get_title() == "updrs3" and len(ax.lines) >= 1
    ax = res.plot(endpoint="moca", kind="pit")
    assert ax.get_title() == "moca" and len(ax.patches) == 2
    with pytest.raises(ValueError, match="kind"):
        res.plot(kind="bars")
    hist = res.pit_histogram[res.pit_histogram["endpoint"] == "moca"]
    # Densities integrate to one; the narrow forecast piles PIT values in the outer bins before.
    assert hist["before"].sum() / 10 == pytest.approx(1.0) and hist["after"].sum() / 10 == pytest.approx(1.0)
    assert hist["before"].iloc[[0, -1]].min() > 2 * hist["after"].iloc[[0, -1]].max()
    plt.close("all")
