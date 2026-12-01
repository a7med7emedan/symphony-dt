"""An open benchmark of synthetic scenarios with known truth.

Each scenario simulates a cohort from the pd_v2 generative model, alters it in one named way, holds out every
test participant's visits after a two-year anchor and scores forecasts with the frozen code-of-record
specification. Baselines are LOCF and the linear mixed model of the scoring code.

The twin is the living twin of `symphony_dt.twin`. It runs on one of three populations. The oracle population
is the generating parameters, which isolates the participant-level machinery and the scoring. The estimated
population is a pd_v2 fit on the scenario's fit data, read with `PopulationDraws.from_fit`, which adds
population estimation. A supplied population is any PopulationDraws the caller passes.

External methods are scored on equal terms. `benchmark_targets` returns the history a method may see and the
targets it must forecast, and `score_predictions` scores a long table of forecast draws with the same
specification and the same baselines as `run_benchmark`.

Scenarios:
* `dense`: visits every six months to a year.
* `sparse`: few visits, one to two years apart.
* `floor`: motor scores pushed toward zero, where the truncated density matters.
* `dropout`: informative loss to follow-up; a participant leaves after their motor score passes 40.
* `drift`: from year three, every motor score reads three points high, a measurement drift the model does not know.

All results are synthetic. They are associational and make no causal, treatment or deployment claim.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from symphony_dt import constants as C
from symphony_dt.data.dataset import TwinDataset
from symphony_dt.data.simulate import simulate_cohort, synthetic_visit_patterns
from symphony_dt.data.stan_data import Standardisation, build_stan_data
from symphony_dt.labels import validation

if TYPE_CHECKING:
    from symphony_dt.forecast import HoldoutSplit

__all__ = [
    "PREDICTION_COLUMNS",
    "SCENARIOS",
    "BenchmarkScenario",
    "benchmark_scenario",
    "benchmark_targets",
    "run_benchmark",
    "scenario_cohort",
    "score_predictions",
    "twin_predictions",
]

#: The benchmark scenarios, in order.
SCENARIOS: tuple[str, ...] = ("dense", "sparse", "floor", "dropout", "drift")

#: Columns of a predictions table: one row per target and draw.
PREDICTION_COLUMNS: tuple[str, ...] = ("participant_id", "endpoint", "time_days", "draw", "value")

_TARGET_KEY = ["participant_id", "endpoint", "time_days"]


@validation("EXPERIMENTAL")
def scenario_cohort(name: str, n: int = 120, seed: int = 0) -> tuple[TwinDataset, dict[str, Any]]:
    """Simulate the cohort of one scenario; return the dataset and the generating parameters.

    Validation: EXPERIMENTAL.
    """
    if name not in SCENARIOS:
        raise ValueError(f"unknown scenario {name!r}; known: {list(SCENARIOS)}")
    rng = np.random.default_rng(seed)
    patterns = None
    if name == "dense":
        patterns = synthetic_visit_patterns(300, rng, mean_extra_visits=8, interval_days=(182, 365))
    elif name == "sparse":
        patterns = synthetic_visit_patterns(300, rng, mean_extra_visits=2, interval_days=(365, 730, 730))
    base = simulate_cohort(n, seed=seed, patterns=patterns)
    theta = dict(base.theta)
    if name == "floor":
        theta["a"] = np.asarray(theta["a"], float) - np.array([1.5, 0.0, 0.0])
        base = simulate_cohort(n, seed=seed, patterns=patterns, theta=theta)
    ds = base.dataset
    obs = ds.observations.copy()
    if name == "dropout":
        up = obs[obs["endpoint"] == "updrs3"].sort_values("time_days")
        leave = up[up["value"] > 40].groupby("participant_id")["time_days"].min()
        cut = obs["participant_id"].map(leave)
        obs = obs[cut.isna() | (obs["time_days"] <= cut)]
    if name == "drift":
        late = (obs["endpoint"] == "updrs3") & (obs["time_days"] >= 3 * C.DAYS_PER_YEAR)
        obs.loc[late, "value"] = np.clip(obs.loc[late, "value"] + 3.0, 0, 132)
    visits = ds.visits
    if visits is not None:
        keep = obs.groupby("participant_id")["time_days"].max()
        visits = visits[visits["time_days"] <= visits["participant_id"].map(keep).fillna(0)]
    out = TwinDataset(ds.participants, obs, visits, ds.markers, metadata={"scenario": name, "seed": seed})
    return out, theta


@validation("EXPERIMENTAL")
@dataclass(frozen=True)
class BenchmarkScenario:
    """One scenario: the simulated cohort, its generating parameters and the split at the anchor.

    `participant_ids` is the Stan data order, which `split` indexes. `standardisation` is fitted on the
    whole cohort, as the twin and the fit use it. `seed` is the benchmark seed the scenario was built with.

    Validation: EXPERIMENTAL.
    """

    name: str
    dataset: TwinDataset
    theta: dict[str, Any]
    standardisation: Standardisation
    split: HoldoutSplit
    participant_ids: list[str]
    seed: int


@validation("EXPERIMENTAL")
def benchmark_scenario(name: str, *, n: int = 120, n_test: int = 40, seed: int = 0) -> BenchmarkScenario:
    """Simulate one scenario and hold out every test participant's visits after the anchor.

    The seeds follow the scenario's place in `SCENARIOS`, so a scenario is the same alone or in a full run.
    The split is `split_at_anchor` at the anchor of the default scoring specification.

    Validation: EXPERIMENTAL.
    """
    from symphony_dt.evaluate import ScoringSpec
    from symphony_dt.forecast import split_at_anchor

    if name not in SCENARIOS:
        raise ValueError(f"unknown scenario {name!r}; known: {list(SCENARIOS)}")
    idx = SCENARIOS.index(name)
    ds, theta = scenario_cohort(name, n=n, seed=seed + 101 * idx)
    std = Standardisation.fit(ds)
    sd = build_stan_data(ds, standardisation=std)
    ids = list(sd.participant_ids)
    part = ds.participants.set_index("participant_id").loc[ids]
    size = min(n_test, len(ids) - 1)
    tests = sorted(np.random.default_rng(seed + idx).choice(len(ids), size=size, replace=False).tolist())
    split = split_at_anchor(
        sd,
        tests,
        anchor_years=ScoringSpec.default().anchor_years,
        cohort=part["cohort"].tolist(),
        sex=part["sex"].astype(int).tolist(),
    )
    return BenchmarkScenario(name, ds, theta, std, split, ids, seed)


def _target_frame(scenario: BenchmarkScenario) -> pd.DataFrame:
    meta = scenario.split.meta
    return pd.DataFrame(
        {
            "participant_id": [scenario.participant_ids[int(i)] for i in meta["i"]],
            "endpoint": [C.ENDPOINTS[int(k) - 1] for k in meta["k"]],
            "time_days": np.rint(meta["t"].to_numpy(float) * C.DAYS_PER_YEAR).astype(np.int64),
            "horizon_years": meta["horizon"].to_numpy(float),
        }
    )


@validation("TESTED")
def benchmark_targets(scenario: BenchmarkScenario) -> tuple[TwinDataset, pd.DataFrame]:
    """Return the history a method may see and the table of targets it must forecast.

    The history is the fit data of the split: every training participant's full record, and each test
    participant's observations and visits up to the anchor. The LMM baseline and an estimated population see
    the same data. The targets table has one row per held-out observation, in scoring order, with
    `participant_id`, `endpoint`, `time_days` and `horizon_years`, the time since that participant's last
    visible observation. It holds no outcome values.

    Validation: TESTED.
    """
    ds = scenario.dataset
    anchor_days = scenario.split.anchor_years * C.DAYS_PER_YEAR
    tests = {scenario.participant_ids[i] for i in scenario.split.test_index}
    obs = ds.observations
    late = obs["participant_id"].isin(tests) & (obs["time_days"] > anchor_days)
    visits = ds.visits
    if visits is not None:
        visits = visits[~(visits["participant_id"].isin(tests) & (visits["time_days"] > anchor_days))]
    history = TwinDataset(ds.participants, obs[~late], visits, ds.markers, metadata=dict(ds.metadata))
    targets = _target_frame(scenario)
    held = obs.loc[late & obs["value"].notna(), _TARGET_KEY].astype({"participant_id": str})
    if len(held.merge(targets, on=_TARGET_KEY)) != len(targets) or len(held) != len(targets):
        raise RuntimeError("the held-out observations do not match the targets of the split")
    return history, targets


def _twin_draws(
    scenario: BenchmarkScenario, population: Any, *, n_particles: int, n_samples: int
) -> NDArray[np.float64]:
    from symphony_dt.twin import ParticipantTwin

    history, _ = benchmark_targets(scenario)
    meta = scenario.split.meta
    draws = np.zeros((n_samples, len(meta)))
    for i_key, rows in meta.groupby("i"):
        i: int = int(str(i_key))
        hist = history.subset([scenario.participant_ids[i]])
        twin = ParticipantTwin.create(
            population,
            hist,
            standardisation=scenario.standardisation,
            n_particles=n_particles,
            seed=scenario.seed + i,
        )
        now = (twin.time_days or 0) / C.DAYS_PER_YEAR
        horizons = sorted({round(float(t) - now, 6) for t in rows["t"]})
        fc = twin.forecast(horizons, n_samples=n_samples, seed=scenario.seed + i)
        lookup = {
            (round(h, 6), k): col for col, (h, k) in enumerate(zip(fc.targets["horizon"], fc.targets["k"], strict=True))
        }
        for q, row in zip(rows.index.tolist(), rows.to_dict(orient="records"), strict=True):
            draws[:, q] = fc.draws[:, lookup[(round(float(row["t"]) - now, 6), int(row["k"]))]]
    return draws


def _score(scenario: BenchmarkScenario, draws: NDArray[np.float64]) -> pd.DataFrame:
    from symphony_dt.evaluate import ScoringSpec, freeze_spec, score_fold
    from symphony_dt.outputs import scores_table

    spec = ScoringSpec.default()
    split = scenario.split
    part = scenario.dataset.participants.set_index("participant_id").loc[scenario.participant_ids]
    scores = score_fold(
        split.fit.data,
        split.targets.data,
        split.meta,
        draws,
        split.test_index,
        spec=spec,
        frozen=freeze_spec(spec),
        age=part["age_baseline_years"].astype(float).tolist(),
    )
    table = scores_table(scores.scores)
    table.insert(0, "scenario", scenario.name)
    return table


def _oracle(scenario: BenchmarkScenario) -> Any:
    from symphony_dt.twin import PopulationDraws

    return PopulationDraws.from_thetas([scenario.theta], source=f"oracle:{scenario.name}")


def _estimated(scenario: BenchmarkScenario, options: Mapping[str, Any]) -> Any:
    import tempfile

    from symphony_dt.fit import fit
    from symphony_dt.twin import PopulationDraws

    kwargs = {"seed": scenario.seed + 101 * SCENARIOS.index(scenario.name), **options}
    n_draws = int(kwargs.pop("n_draws", 200))
    base = kwargs.pop("output_dir", None)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(base) / scenario.name if base is not None else Path(tmp)
        population = PopulationDraws.from_fit(fit(scenario.split.fit, output_dir=out, **kwargs), n_draws=n_draws)
    population.source = f"estimated:{scenario.name}"
    return population


@validation("EXPERIMENTAL")
def twin_predictions(
    scenario: BenchmarkScenario,
    population: Any = None,
    *,
    n_particles: int = 1000,
    n_samples: int = 400,
) -> pd.DataFrame:
    """Return the twin's forecast draws for the scenario's targets as a predictions table.

    `population` is a PopulationDraws, or None for the oracle. The table has the columns of
    `PREDICTION_COLUMNS` and scores exactly as the twin does inside `run_benchmark`.

    Validation: EXPERIMENTAL.
    """
    pop = _oracle(scenario) if population is None else population
    draws = _twin_draws(scenario, pop, n_particles=n_particles, n_samples=n_samples)
    targets = _target_frame(scenario)
    n_draw, n_tgt = draws.shape
    rows = targets.loc[np.tile(np.arange(n_tgt), n_draw), _TARGET_KEY].reset_index(drop=True)
    return rows.assign(draw=np.repeat(np.arange(n_draw), n_tgt), value=draws.ravel())


def _prediction_draws(targets: pd.DataFrame, predictions: pd.DataFrame) -> NDArray[np.float64]:
    absent = [c for c in PREDICTION_COLUMNS if c not in predictions.columns]
    if absent:
        raise ValueError(f"predictions lack the columns {absent}")
    pred = predictions[list(PREDICTION_COLUMNS)].copy()
    if pred.isna().to_numpy().any():
        raise ValueError("predictions hold missing values")
    pred["value"] = pd.to_numeric(pred["value"], errors="coerce")
    time = pd.to_numeric(pred["time_days"], errors="coerce")
    if not (np.isfinite(pred["value"]).all() and np.isfinite(time).all() and (time == np.rint(time)).all()):
        raise ValueError("predictions need finite values and whole-day time_days")
    pred["time_days"] = time.astype(np.int64)
    pred["participant_id"] = pred["participant_id"].astype(str)
    keyed = targets[_TARGET_KEY].assign(_q=np.arange(len(targets)))
    merged = pred.merge(keyed, on=_TARGET_KEY, how="outer", indicator=True)
    missing = merged.loc[merged["_merge"] == "right_only", _TARGET_KEY]
    if len(missing):
        example = missing.iloc[0].to_dict()
        raise ValueError(f"predictions miss {len(missing)} of {len(targets)} targets, for example {example}")
    extra = merged.loc[merged["_merge"] == "left_only", _TARGET_KEY].drop_duplicates()
    if len(extra):
        raise ValueError(
            f"predictions hold {len(extra)} targets that are not held out, for example {extra.iloc[0].to_dict()}"
        )
    if pred.duplicated([*_TARGET_KEY, "draw"]).any():
        raise ValueError("a target repeats a draw label")
    counts = merged.groupby("_q").size()
    if counts.min() != counts.max():
        raise ValueError(f"draw counts differ across targets, from {counts.min()} to {counts.max()}")
    lo = merged["endpoint"].map({k: v[0] for k, v in C.SCALE_BOUNDS.items()})
    hi = merged["endpoint"].map({k: v[1] for k, v in C.SCALE_BOUNDS.items()})
    outside = merged.loc[(merged["value"] < lo) | (merged["value"] > hi), "endpoint"]
    if len(outside):
        where = outside.iloc[0]
        raise ValueError(f"{len(outside)} predicted values lie outside the scale bounds, for example in {where}")
    ordered = merged.sort_values(["_q", "draw"], kind="mergesort")["value"].to_numpy(float)
    return np.asarray(ordered.reshape(len(targets), int(counts.iloc[0])).T, float)


@validation("TESTED")
def score_predictions(
    scenario: BenchmarkScenario, predictions: pd.DataFrame, *, label: str = "external"
) -> pd.DataFrame:
    """Score an external method's forecast draws with the benchmark's specification and baselines.

    `predictions` is a long table with the columns of `PREDICTION_COLUMNS`: one row per target of
    `benchmark_targets` and draw. Every target needs the same number of draws, and every value must lie
    within its endpoint's scale bounds; any breach raises ValueError. Row order and draw labels do not
    matter. The table has the layout of `run_benchmark` without its population columns. The method's rows
    are named `label` and `label_all`, its paired differences `crps_diff_<label>_minus_<baseline>`.

    Validation: TESTED.
    """
    draws = _prediction_draws(_target_frame(scenario), predictions)
    table = _score(scenario, draws)
    if label != "twin":
        table["method"] = table["method"].replace({"twin": label, "twin_all": f"{label}_all"})
        table["metric"] = table["metric"].str.replace("crps_diff_twin_", f"crps_diff_{label}_", regex=False)
    return table


@validation("EXPERIMENTAL")
def run_benchmark(
    scenarios: Sequence[str] = SCENARIOS,
    *,
    n: int = 120,
    n_test: int = 40,
    seed: int = 0,
    population: Any = None,
    n_particles: int = 1000,
    n_samples: int = 400,
    fit_options: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """Run the benchmark and return a tidy table of scores per scenario, endpoint, window, method and metric.

    `population` chooses the twin's population draws. None or "oracle" uses the generating parameters.
    "estimated" fits pd_v2 on each scenario's fit data and reads the draws with `PopulationDraws.from_fit`.
    A PopulationDraws is used as supplied for every scenario. `fit_options` passes keyword arguments to
    `symphony_dt.fit.fit`, such as chains, iter_warmup, iter_sampling and seed, plus `n_draws` for `from_fit`.
    The column `population_kind` records oracle, estimated or supplied; `population` names the draws' source.

    Validation: EXPERIMENTAL.
    """
    estimated = isinstance(population, str) and population == "estimated"
    if isinstance(population, str) and population not in ("oracle", "estimated"):
        raise ValueError(f"population must be 'oracle', 'estimated' or a PopulationDraws, got {population!r}")
    if fit_options is not None and not estimated:
        raise ValueError("fit_options applies only to population='estimated'")
    tables = []
    for name in scenarios:
        scenario = benchmark_scenario(name, n=n, n_test=n_test, seed=seed)
        if estimated:
            pop, kind = _estimated(scenario, fit_options or {}), "estimated"
        elif population is None or isinstance(population, str):
            pop, kind = _oracle(scenario), "oracle"
        else:
            pop, kind = population, "supplied"
        draws = _twin_draws(scenario, pop, n_particles=n_particles, n_samples=n_samples)
        table = _score(scenario, draws)
        table["population"] = pop.source
        table["population_kind"] = kind
        tables.append(table)
    return pd.concat(tables, ignore_index=True)
