"""Cost-aware visit planning for the living twin: expected value of information per unit cost.

A planned visit measures some endpoints at a candidate time. Its value is how much it is expected to shrink the
twin's uncertainty about the expected score of each target endpoint at a target horizon. This is a preposterior
analysis in the sense of Lindley (1956), close to the expected value of sample information of Raiffa and Schlaifer
(1961), with forecast variance in place of a decision loss.

For each candidate time the particle cloud is propagated along one shared latent path through every candidate and
on to the target. A particle is drawn from the cloud, and the scores of every assessed endpoint are simulated from
it. Given the latent state, pd_v2 makes the endpoints conditionally independent, so the joint likelihood is the
product of the endpoint likelihoods. The cloud is reweighted by that likelihood, and the posterior variance of each
target endpoint's expected score at the horizon is recorded. The average over simulated outcomes is the expected
posterior variance.

Each endpoint's value is its variance reduction as a share of its prior variance, so endpoints on different scales
are comparable. The value of a visit is the weighted mean of these shares. Its cost is a visit cost plus the burden
of each assessed endpoint, and candidates are ranked by value per unit cost. Common random numbers are used across
candidates and endpoint sets: the same particles are drawn and the same random stream simulates their scores.

The ranking describes expected reduction in forecast uncertainty under the model, per unit of a cost the user
supplies. It is associational and EXPERIMENTAL. It is not a clinical recommendation for when to see a patient, and
nothing here is a treatment or deployment claim.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.special import logsumexp

from symphony_dt import constants as C
from symphony_dt.forecast import _endpoint_logpdf, _endpoint_rng
from symphony_dt.labels import validation

if TYPE_CHECKING:
    from symphony_dt.twin.lifecycle import ParticipantTwin

__all__ = ["VisitPlan", "plan_visits"]

VisitCost = float | Callable[[float], float] | Mapping[float, float]
_LONG_COLUMNS = (
    "visit_in_years",
    "assess",
    "endpoint",
    "weight",
    "prior_variance",
    "expected_posterior_variance",
    "variance_reduction",
    "information_gain_nats",
)


@validation("EXPERIMENTAL")
@dataclass(frozen=True)
class VisitPlan:
    """Candidate visits ranked by expected reduction in forecast variance per unit cost.

    `table` has one row per candidate time and set of assessed endpoints. It holds the variance reduction of each
    target endpoint (`reduction_<endpoint>`), the weighted value, the visit, assessment and total cost, the value
    per cost and the rank, best first. `endpoint_table` has one row per option and target endpoint, with the prior
    and expected posterior variance, the reduction, the weight and a Gaussian information gain.

    Validation: EXPERIMENTAL.
    """

    table: pd.DataFrame
    endpoint_table: pd.DataFrame
    target_years: float
    weights: dict[str, float] = field(default_factory=dict)
    n_outcomes: int = 32
    seed: int = 3

    def to_markdown(self, *, digits: int = 3) -> str:
        """Return the ranked options as a Markdown table.

        Validation: EXPERIMENTAL.
        """
        head = ["rank", "visit (years)", "assess", "value", "cost", "value per cost"]
        lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for row in self.table.itertuples():
            cells = [
                str(row.rank),
                f"{row.visit_in_years:g}",
                str(row.assess),
                f"{row.value:.{digits}f}",
                f"{row.cost:g}",
                f"{row.value_per_cost:.{digits}f}",
            ]
            lines.append("| " + " | ".join(cells) + " |")
        return "\n".join(lines) + "\n"

    def plot(self, *, ax: Any = None) -> Any:
        """Plot value per cost against visit time; see `plots.plot_visit_plan`.

        Validation: EXPERIMENTAL.
        """
        from symphony_dt.plots import plot_visit_plan

        return plot_visit_plan(self, ax=ax)


def _names(values: Sequence[str] | None, what: str, *, allow_empty: bool) -> list[str]:
    names = list(C.ENDPOINTS) if values is None else [str(v) for v in values]
    unknown = sorted(set(names) - set(C.ENDPOINTS))
    if unknown:
        raise ValueError(f"unknown {what}: {unknown}; expected some of {list(C.ENDPOINTS)}")
    if len(set(names)) != len(names):
        raise ValueError(f"{what} must not repeat an endpoint")
    if not names and not allow_empty:
        raise ValueError(f"{what} must name at least one endpoint")
    return names


def _nonnegative(value: float, what: str) -> float:
    x = float(value)
    if not math.isfinite(x) or x < 0:
        raise ValueError(f"{what} must be finite and non-negative, got {value}")
    return x


def _weights(endpoints: list[str], weights: Mapping[str, float] | None) -> dict[str, float]:
    if weights is None:
        return {e: 1.0 / len(endpoints) for e in endpoints}
    extra = sorted(set(weights) - set(endpoints))
    if extra:
        raise ValueError(f"weights name endpoints that are not targets: {extra}")
    raw = {e: _nonnegative(weights.get(e, 0.0), f"weight of {e}") for e in endpoints}
    total = sum(raw.values())
    if total <= 0:
        raise ValueError("at least one weight must be positive")
    return {e: w / total for e, w in raw.items()}


def _visit_cost(visit_cost: VisitCost, candidate: float) -> float:
    if isinstance(visit_cost, Mapping):
        if candidate not in visit_cost:
            raise ValueError(f"visit_cost has no entry for candidate {candidate}")
        return _nonnegative(visit_cost[candidate], f"visit cost at {candidate}")
    if callable(visit_cost):
        return _nonnegative(visit_cost(candidate), f"visit cost at {candidate}")
    return _nonnegative(visit_cost, "visit_cost")


@validation("EXPERIMENTAL")
def plan_visits(
    twin: ParticipantTwin,
    candidates_years: Sequence[float],
    *,
    target_years: float = 2.0,
    endpoints: Sequence[str] | None = None,
    weights: Mapping[str, float] | None = None,
    visit_cost: VisitCost = 1.0,
    assessment_cost: Mapping[str, float] | None = None,
    assess: Sequence[str] | None = None,
    subsets: bool = False,
    n_outcomes: int = 32,
    seed: int = 3,
) -> VisitPlan:
    """Rank candidate visits by expected reduction in forecast variance per unit cost.

    `endpoints` are the targets whose expected score at `target_years` the visit should inform; by default all
    three. `weights` maps a target to its weight, absent targets get zero, and weights are normalised to sum to
    one. `assess` lists the endpoints measured at the visit; by default all three, and an empty list gives zero
    value. `visit_cost` is a number, a function of the candidate time in years, or a mapping from candidate time to
    cost. `assessment_cost` adds a burden per assessed endpoint. With `subsets`, every non-empty subset of `assess`
    is scored as its own option. Candidates outside (0, `target_years`) are dropped, as in `next_visit`.

    With one candidate, one target, one assessed endpoint, unit cost and the same seed, the value equals the
    `variance_reduction` of `next_visit`. With several candidates the cloud follows one shared path, so a
    candidate's value agrees with `next_visit` in distribution rather than draw by draw.

    Validation: EXPERIMENTAL.
    """
    targets = _names(endpoints, "endpoints", allow_empty=False)
    measured = _names(assess, "assess", allow_empty=True)
    weight = _weights(targets, weights)
    burden = dict.fromkeys(C.ENDPOINTS, 0.0)
    if assessment_cost is not None:
        unknown = sorted(set(assessment_cost) - set(C.ENDPOINTS))
        if unknown:
            raise ValueError(f"assessment_cost names unknown endpoints: {unknown}")
        burden.update({e: _nonnegative(c, f"assessment cost of {e}") for e, c in assessment_cost.items()})
    if not math.isfinite(float(target_years)) or target_years <= 0:
        raise ValueError(f"target_years must be positive, got {target_years}")
    if int(n_outcomes) < 1:
        raise ValueError(f"n_outcomes must be at least 1, got {n_outcomes}")
    if subsets and not measured:
        raise ValueError("subsets needs at least one assessed endpoint")
    options: list[tuple[str, ...]] = (
        [s for n in range(1, len(measured) + 1) for s in itertools.combinations(measured, n)]
        if subsets
        else [tuple(measured)]
    )
    target_day = int(round(target_years * C.DAYS_PER_YEAR))
    valid: list[tuple[float, int]] = []
    for cand in candidates_years:
        if not math.isfinite(float(cand)):
            raise ValueError(f"candidate times must be finite, got {cand}")
        c_day = int(round(float(cand) * C.DAYS_PER_YEAR))
        if 0 < c_day < target_day:
            valid.append((float(cand), c_day))
    costs = {c: _visit_cost(visit_cost, c) for c, _ in valid}
    for c, base in costs.items():
        for option in options:
            if base + sum(burden[e] for e in option) <= 0:
                raise ValueError(f"the total cost at {c} with {_label(option)} must be positive")

    wide: list[dict[str, Any]] = []
    long: list[dict[str, Any]] = []
    prior_var, expected = (
        _expected_variances(twin, valid, target_day, targets, measured, options, int(n_outcomes), seed)
        if valid
        else ([], {})
    )
    for cand, _ in valid:
        for option in options:
            row: dict[str, Any] = {"visit_in_years": cand, "assess": _label(option), "n_assessed": len(option)}
            value = 0.0
            for t, name in enumerate(targets):
                post = float(expected[cand, option][t]) if option else prior_var[t]
                reduction = 1 - post / prior_var[t] if option and prior_var[t] > 0 else 0.0
                gain = 0.5 * np.log(prior_var[t] / post) if option and post > 0 else 0.0
                row[f"reduction_{name}"] = reduction
                value += weight[name] * reduction
                long.append(
                    {
                        "visit_in_years": cand,
                        "assess": _label(option),
                        "endpoint": name,
                        "weight": weight[name],
                        "prior_variance": prior_var[t],
                        "expected_posterior_variance": post,
                        "variance_reduction": reduction,
                        "information_gain_nats": float(gain),
                    }
                )
            extra = sum(burden[e] for e in option)
            cost = costs[cand] + extra
            row.update(
                value=value,
                visit_cost=costs[cand],
                assessment_cost=extra,
                cost=cost,
                value_per_cost=value / cost,
                rank=0,
            )
            wide.append(row)
    table = pd.DataFrame(wide, columns=_wide_columns(targets))
    if len(table):
        order = np.lexsort(
            (
                table["visit_in_years"].to_numpy(float),
                table["cost"].to_numpy(float),
                -table["value_per_cost"].to_numpy(float),
            )
        )
        table = table.iloc[order].reset_index(drop=True)
        table["rank"] = np.arange(1, len(table) + 1)
    return VisitPlan(
        table=table,
        endpoint_table=pd.DataFrame(long, columns=list(_LONG_COLUMNS)),
        target_years=float(target_years),
        weights=weight,
        n_outcomes=int(n_outcomes),
        seed=int(seed),
    )


def _label(option: Sequence[str]) -> str:
    return "+".join(option) if option else "none"


def _wide_columns(targets: Sequence[str]) -> list[str]:
    return [
        "visit_in_years",
        "assess",
        "n_assessed",
        *[f"reduction_{e}" for e in targets],
        "value",
        "visit_cost",
        "assessment_cost",
        "cost",
        "value_per_cost",
        "rank",
    ]


def _expected_variances(
    twin: ParticipantTwin,
    valid: list[tuple[float, int]],
    target_day: int,
    targets: list[str],
    measured: list[str],
    options: list[tuple[str, ...]],
    n_outcomes: int,
    seed: int,
) -> tuple[list[float], dict[tuple[float, tuple[str, ...]], NDArray[np.float64]]]:
    """Return the prior variance per target and the expected posterior variances per candidate and option.

    One latent path runs through every candidate to the target, and the same particles and outcome noise serve
    every candidate. With one candidate and one assessed endpoint, the random stream matches `next_visit`.
    """
    v, w = twin._weights()
    joint = v[:, None] * w
    rng = np.random.default_rng(seed)
    states: dict[int, NDArray[np.float64]] = {}
    s, last = twin.s.copy(), 0
    for day in [*sorted({d for _, d in valid}), target_day]:
        s = twin._propagate(s, twin.r, day - last, rng)
        states[day] = s
        last = day
    tk = [C.ENDPOINT_INDEX[e] - 1 for e in targets]
    mu_t = [twin._mean(states[target_day][:, :, k], k, twin.last_ledd) for k in tk]
    prior_var = []
    for mu in mu_t:
        prior_mean = float(np.sum(joint * mu))
        prior_var.append(float(np.sum(joint * (mu - prior_mean) ** 2)))
    flat = joint.ravel() / joint.sum()
    picks = rng.choice(flat.size, size=n_outcomes, p=flat)
    noise = rng.bit_generator.state
    log_joint = np.log(joint + 1e-300)
    mk = [C.ENDPOINT_INDEX[e] - 1 for e in measured]
    expected: dict[tuple[float, tuple[str, ...]], NDArray[np.float64]] = {}
    for cand, c_day in valid:
        s_c = states[c_day]
        mu_c = [twin._mean(s_c[:, :, k], k, twin.last_ledd) for k in mk]
        sd_c = [twin._sd(s_c[:, :, k], k) for k in mk]
        rng.bit_generator.state = noise
        post_vars = {option: np.zeros((len(picks), len(tk))) for option in options if option}
        for i, p in enumerate(picks):
            kk, mm = np.unravel_index(p, joint.shape)
            ll: dict[str, NDArray[np.float64]] = {}
            for j, k in enumerate(mk):
                lo, hi, cens = twin.lower[k], twin.upper[k], twin.cfg.censored[k]
                y = float(_endpoint_rng(np.array([mu_c[j][kk, mm]]), np.array([sd_c[j][kk, mm]]), lo, hi, cens, rng)[0])
                ll[measured[j]] = _endpoint_logpdf(y, mu_c[j], sd_c[j], lo, hi, cens)
            for option, out in post_vars.items():
                lw = log_joint.copy()
                for e in option:
                    lw = lw + ll[e]
                post = np.exp(lw - logsumexp(lw))
                for t, mu in enumerate(mu_t):
                    m_post = float(np.sum(post * mu))
                    out[i, t] = float(np.sum(post * (mu - m_post) ** 2))
        for option, out in post_vars.items():
            expected[cand, option] = out.mean(axis=0)
    return prior_var, expected
