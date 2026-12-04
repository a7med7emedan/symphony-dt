"""Item-level scores and the graded response model behind pd_grm.

pd_grm keeps the pd_v2 latent process and reads MDS-UPDRS Part III item by item. Each item is
scored 0 to 4, and the graded response model of Samejima (1969) links the scores to a motor trait.
The trait is a linear function of the latent motor severity. MoCA and SCOPA-AUT keep the pd_bb
beta-binomial likelihood with its practice term.

Only the items that were scored enter the likelihood, so a partly completed form still counts.
The sum score distribution under the model follows from the recursion of Lord and Wingersky (1984).

Everything here works on synthetic data from the package's own simulator.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from symphony_dt import constants as C
from symphony_dt.data.discrete import PRACTICE_TAU_YEARS, draw_discrete_prior, simulate_discrete_replicate
from symphony_dt.data.simulate import VisitPattern, flatten_theta, synthetic_visit_patterns
from symphony_dt.data.stan_data import StanData
from symphony_dt.labels import validation

__all__ = [
    "PD_GRM_PRIOR",
    "UPDRS3_CATEGORIES",
    "UPDRS3_ITEMS",
    "ItemCohort",
    "draw_grm_prior",
    "draw_item_prior",
    "grm_category_probabilities",
    "grm_expected_score",
    "grm_item_information",
    "grm_item_parameters",
    "grm_sum_score_pmf",
    "item_stan_data",
    "simulate_item_cohort",
    "simulate_item_replicate",
]

#: Number of scored items in MDS-UPDRS Part III (18 questions, some scored per side or limb).
UPDRS3_ITEMS = 33
#: Categories per MDS-UPDRS Part III item: 0 normal, 1 slight, 2 mild, 3 moderate, 4 severe.
UPDRS3_CATEGORIES = 5
#: Prior settings that pd_grm adds to the pd_bb priors.
PD_GRM_PRIOR: Mapping[str, float] = {
    "delta_sd": 1.0,
    "log_alpha_sd": 0.5,
    "gap_log_mean": 0.0,
    "gap_log_sd": 0.5,
}

_ITEM_COLUMNS = ("obs", "item", "score")


def _as_items(alpha: ArrayLike, thresholds: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64], bool]:
    thr = np.asarray(thresholds, float)
    single = thr.ndim == 1
    thr = np.atleast_2d(thr)
    al = np.broadcast_to(np.asarray(alpha, float), (thr.shape[0],)).astype(float)
    if np.any(al <= 0):
        raise ValueError("alpha must be positive")
    if thr.shape[1] < 1 or np.any(np.diff(thr, axis=1) <= 0):
        raise ValueError("thresholds must be strictly increasing within each item")
    return al, thr, single


def _cumulative(eta: ArrayLike, alpha: NDArray[np.float64], thr: NDArray[np.float64]) -> NDArray[np.float64]:
    # P(Y >= c) for c = 0 to n_cat, with the fixed ends 1 and 0, shaped eta + (items, n_cat + 1).
    e = np.asarray(eta, float)[..., None, None]
    inner = 1.0 / (1.0 + np.exp(-alpha[:, None] * (e - thr)))
    ones = np.ones((*inner.shape[:-1], 1))
    return np.concatenate([ones, inner, 0.0 * ones], axis=-1)


@validation("TESTED")
def grm_item_parameters(
    delta: ArrayLike, log_alpha: ArrayLike, beta_gap: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return item discriminations and thresholds from the pd_grm parameters.

    Item j has discrimination exp(log_alpha_j). Its thresholds are delta_j + d_j, where d_j starts
    at zero, rises by the positive gaps in `beta_gap[j]` and is then centred to mean zero. So
    delta_j is the mean threshold of item j. The Stan program applies the same transform.

    Args:
        delta: Item locations, one per item.
        log_alpha: Log discriminations, one per item.
        beta_gap: Positive gaps, shaped items by (categories - 2).

    Returns:
        The discriminations, shaped (items,), and the thresholds, shaped items by (categories - 1).

    Validation: TESTED.
    """
    dl = np.asarray(delta, float)
    la = np.asarray(log_alpha, float)
    gaps = np.atleast_2d(np.asarray(beta_gap, float))
    if not (dl.ndim == la.ndim == 1 and dl.shape == la.shape and gaps.shape[0] == dl.shape[0]):
        raise ValueError("delta, log_alpha and beta_gap must describe the same number of items")
    if np.any(gaps <= 0):
        raise ValueError("beta_gap must be positive")
    d = np.concatenate([np.zeros((gaps.shape[0], 1)), np.cumsum(gaps, axis=1)], axis=1)
    thresholds = dl[:, None] + d - d.mean(axis=1, keepdims=True)
    return np.exp(la), thresholds


@validation("TESTED")
def grm_category_probabilities(eta: ArrayLike, alpha: ArrayLike, thresholds: ArrayLike) -> NDArray[np.float64]:
    """Return the graded response category probabilities of Samejima (1969).

    P(Y >= c | eta) = inv_logit(alpha (eta - beta_c)) for c = 1 to n_cat - 1, and the probability
    of category c is the difference of two such terms.

    Args:
        eta: Trait values, any shape.
        alpha: Discriminations, a scalar or one per item, positive.
        thresholds: Strictly increasing thresholds, shaped (n_cat - 1,) for one item or
            items by (n_cat - 1).

    Returns:
        Probabilities shaped eta + (n_cat,) for one item, or eta + (items, n_cat).

    Validation: TESTED.
    """
    al, thr, single = _as_items(alpha, thresholds)
    cum = _cumulative(eta, al, thr)
    probs = np.clip(cum[..., :-1] - cum[..., 1:], 0.0, 1.0)
    return probs[..., 0, :] if single else probs


@validation("TESTED")
def grm_expected_score(eta: ArrayLike, alpha: ArrayLike, thresholds: ArrayLike) -> NDArray[np.float64]:
    """Return the expected item score, 0 to n_cat - 1, under the graded response model.

    The expected score equals the sum over c of P(Y >= c | eta).

    Validation: TESTED.
    """
    probs = grm_category_probabilities(eta, alpha, thresholds)
    return np.asarray(probs @ np.arange(probs.shape[-1], dtype=float), float)


@validation("TESTED")
def grm_item_information(eta: ArrayLike, alpha: ArrayLike, thresholds: ArrayLike) -> NDArray[np.float64]:
    """Return the Fisher information of each item about the trait.

    With P*_c = P(Y >= c | eta), the derivative of a category probability is
    alpha [P*_c (1 - P*_c) - P*_{c+1} (1 - P*_{c+1})], and the information is the sum over
    categories of that derivative squared over the probability (Samejima, 1969). For two
    categories it reduces to alpha^2 P (1 - P).

    Returns:
        Information shaped like eta for one item, or eta + (items,).

    Validation: TESTED.
    """
    al, thr, single = _as_items(alpha, thresholds)
    cum = _cumulative(eta, al, thr)
    slope = cum * (1.0 - cum)
    deriv = al[:, None] * (slope[..., :-1] - slope[..., 1:])
    probs = np.clip(cum[..., :-1] - cum[..., 1:], 1e-300, 1.0)
    info = np.sum(deriv**2 / probs, axis=-1)
    return info[..., 0] if single else info


@validation("TESTED")
def grm_sum_score_pmf(eta: float, alpha: ArrayLike, thresholds: ArrayLike) -> NDArray[np.float64]:
    """Return the distribution of the sum score over items at one trait value.

    Items are independent given the trait, so the sum score distribution is the convolution of the
    item distributions. This is the recursion of Lord and Wingersky (1984), extended to
    polytomous items.

    Args:
        eta: One trait value.
        alpha: Discriminations, a scalar or one per item.
        thresholds: Thresholds shaped items by (n_cat - 1).

    Returns:
        Probabilities of the sums 0 to items times (n_cat - 1).

    Validation: TESTED.
    """
    if np.ndim(eta) != 0:
        raise ValueError("eta must be a single value")
    probs = np.atleast_2d(grm_category_probabilities(float(eta), alpha, np.atleast_2d(thresholds)))
    pmf = np.ones(1)
    for item in probs:
        pmf = np.convolve(pmf, item)
    return np.asarray(pmf / pmf.sum(), float)


def _item_prior(prior: Mapping[str, float] | None) -> dict[str, float]:
    return {**PD_GRM_PRIOR, **(prior or {})}


@validation("EXPERIMENTAL")
def draw_item_prior(
    rng: np.random.Generator,
    n_items: int = UPDRS3_ITEMS,
    n_cat: int = UPDRS3_CATEGORIES,
    prior: Mapping[str, float] | None = None,
) -> dict[str, NDArray[np.float64]]:
    """Draw the pd_grm item parameters from their prior.

    delta and log_alpha are normal draws centred to sum to zero. This matches a Stan
    sum_to_zero_vector given a normal prior. The gaps are log-normal.

    Validation: EXPERIMENTAL.
    """
    if n_items < 2 or n_cat < 3:
        raise ValueError("pd_grm needs at least 2 items and 3 categories")
    pr = _item_prior(prior)
    delta = rng.normal(0.0, pr["delta_sd"], size=n_items)
    log_alpha = rng.normal(0.0, pr["log_alpha_sd"], size=n_items)
    gaps = rng.lognormal(pr["gap_log_mean"], pr["gap_log_sd"], size=(n_items, n_cat - 2))
    return {"delta": delta - delta.mean(), "log_alpha": log_alpha - log_alpha.mean(), "beta_gap": gaps}


@validation("EXPERIMENTAL")
def draw_grm_prior(
    rng: np.random.Generator,
    n_pathway: int = 0,
    hyper: Mapping[str, Any] | None = None,
    prior: Mapping[str, float] | None = None,
    *,
    n_items: int = UPDRS3_ITEMS,
    n_cat: int = UPDRS3_CATEGORIES,
) -> dict[str, Any]:
    """Draw the pd_grm global parameters from its prior.

    The dynamic and link parameters follow pd_bb. phi keeps two entries, MoCA then SCOPA-AUT.
    The item parameters come from `draw_item_prior`.

    Validation: EXPERIMENTAL.
    """
    theta = draw_discrete_prior(rng, n_pathway, hyper, prior)
    theta["phi"] = np.asarray(theta["phi"], float)[1:]
    theta.update(draw_item_prior(rng, n_items, n_cat, prior))
    return theta


def _prior_entries(prior: Mapping[str, float] | None) -> dict[str, float]:
    pr = _item_prior(prior)
    return {
        "delta_prior_sd": float(pr["delta_sd"]),
        "log_alpha_prior_sd": float(pr["log_alpha_sd"]),
        "gap_prior_log_mean": float(pr["gap_log_mean"]),
        "gap_prior_log_sd": float(pr["gap_log_sd"]),
    }


@validation("EXPERIMENTAL")
def item_stan_data(
    stan_data: StanData,
    items: pd.DataFrame,
    *,
    n_items: int = UPDRS3_ITEMS,
    n_cat: int = UPDRS3_CATEGORIES,
    prior: Mapping[str, float] | None = None,
) -> StanData:
    """Attach item-level motor scores to a pd_bb data block and return a pd_grm data block.

    `items` has one row per scored item, with columns `obs` (the zero-based row of the motor
    observation in the block), `item` (1 to `n_items`) and `score` (0 to `n_cat` - 1). Every
    motor row needs at least one scored item. Items left blank are simply absent. The motor `y`
    becomes the sum of the scored items, kept for reference only.

    Args:
        stan_data: A block from `discrete_stan_data` or `simulate_discrete_replicate`.
        items: The item table described above.
        n_items: Number of items on the form.
        n_cat: Categories per item.
        prior: Overrides for `PD_GRM_PRIOR`.

    Returns:
        The pd_grm data block, with an audit of the items.

    Validation: EXPERIMENTAL.
    """
    missing = [c for c in _ITEM_COLUMNS if c not in items.columns]
    if missing:
        raise ValueError(f"items lacks columns {missing}")
    if n_items < 2 or n_cat < 3:
        raise ValueError("pd_grm needs at least 2 items and 3 categories")
    source = dict(stan_data.data)
    obs_k = np.asarray(source["obs_k"], int)
    n_obs = len(obs_k)
    table = items.loc[:, list(_ITEM_COLUMNS)].astype(int).sort_values(["obs", "item"]).reset_index(drop=True)
    obs = table["obs"].to_numpy()
    item = table["item"].to_numpy()
    score = table["score"].to_numpy()
    if np.any((obs < 0) | (obs >= n_obs)):
        raise ValueError("an item row points outside the observation rows")
    if np.any(obs_k[obs] != 1):
        raise ValueError("items may only attach to motor rows")
    if np.any((item < 1) | (item > n_items)):
        raise ValueError(f"item numbers must lie in 1 to {n_items}")
    if np.any((score < 0) | (score > n_cat - 1)):
        raise ValueError(f"item scores must lie in 0 to {n_cat - 1}")
    if table.duplicated(["obs", "item"]).any():
        raise ValueError("an item is scored twice at the same visit")
    counts = np.bincount(obs, minlength=n_obs)
    motor = obs_k == 1
    if np.any(counts[motor] == 0):
        raise ValueError(f"{int(np.sum(counts[motor] == 0))} motor rows have no scored items")
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    y = np.asarray(source["y"], int).copy()
    y[motor] = np.bincount(obs, weights=score, minlength=n_obs).astype(int)[motor]
    upper = list(source["Uk"])
    upper[0] = n_items * (n_cat - 1)
    data = {
        **source,
        "y": y.tolist(),
        "Uk": [int(v) for v in upper],
        "J": int(n_items),
        "n_cat": int(n_cat),
        "n_item_obs": len(table),
        "obs_item_start": starts.astype(int).tolist(),
        "obs_item_count": counts.astype(int).tolist(),
        "item_j": item.tolist(),
        "item_y": score.tolist(),
        **_prior_entries(prior),
    }
    expected = int(motor.sum()) * n_items
    audit = {
        **stan_data.audit,
        "pd_grm": {
            "n_items": int(n_items),
            "n_cat": int(n_cat),
            "item_responses": len(table),
            "share_missing": float(1 - len(table) / expected) if expected else 0.0,
        },
    }
    return StanData(data=data, audit=audit, participant_ids=list(stan_data.participant_ids))


@validation("EXPERIMENTAL")
def simulate_item_replicate(
    patterns: Sequence[VisitPattern],
    n: int,
    theta: Mapping[str, Any],
    rng: np.random.Generator,
    *,
    share_missing: float = 0.0,
    ledd_in_mu_U: int = 1,
    practice_tau_years: float = PRACTICE_TAU_YEARS,
    grainsize: int = 1,
    prior: Mapping[str, float] | None = None,
    latents: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Simulate one replicate from pd_grm and return it as a pd_grm data block.

    The latent paths, MoCA and SCOPA-AUT follow pd_bb. At each motor visit every item is drawn
    from the graded response model at the trait a_1 + b_1 s_1, plus the LEDD term when switched on.
    Each item is then left blank with probability `share_missing`, keeping at least one per visit.

    Validation: EXPERIMENTAL.
    """
    if not 0.0 <= share_missing < 1.0:
        raise ValueError("share_missing must lie in 0 to less than 1")
    alpha, thresholds = grm_item_parameters(theta["delta"], theta["log_alpha"], theta["beta_gap"])
    n_items, n_cat = thresholds.shape[0], thresholds.shape[1] + 1
    # pd_bb draws a motor sum score too; it is replaced below, so its precision is a placeholder.
    bb_theta = {**theta, "phi": np.concatenate([[1.0], np.asarray(theta["phi"], float)])}
    inner: dict[str, Any] = {}
    block = simulate_discrete_replicate(
        patterns,
        n,
        bb_theta,
        rng,
        ledd_in_mu_U=ledd_in_mu_U,
        practice_tau_years=practice_tau_years,
        grainsize=grainsize,
        prior=prior,
        latents=inner,
    )
    obs_k = np.asarray(block["obs_k"], int)
    rows = np.flatnonzero(obs_k == 1)
    a, b = np.asarray(theta["a"], float), np.asarray(theta["b"], float)
    eta = a[0] + b[0] * inner["obs_state"][rows]
    if ledd_in_mu_U:
        eta = eta + float(theta["lambda_ledd"]) * np.asarray(block["obs_ledd"], float)[rows]
    probs = grm_category_probabilities(eta, alpha, thresholds)
    u = rng.uniform(size=(len(rows), n_items, 1))
    scores = np.minimum((u > np.cumsum(probs, axis=-1)).sum(axis=-1), n_cat - 1)
    keep = rng.uniform(size=scores.shape) >= share_missing
    empty = ~keep.any(axis=1)
    keep[np.flatnonzero(empty), rng.integers(0, n_items, size=int(empty.sum()))] = True
    r_idx, j_idx = np.nonzero(keep)
    items = pd.DataFrame({"obs": rows[r_idx], "item": j_idx + 1, "score": scores[r_idx, j_idx]})
    out = item_stan_data(StanData(block), items, n_items=n_items, n_cat=n_cat, prior=prior)
    if latents is not None:
        latents.update(inner)
        latents["motor_rows"] = rows
        latents["motor_eta"] = eta
        latents["item_scores"] = scores
    return dict(out.data)


@validation("EXPERIMENTAL")
@dataclass
class ItemCohort:
    """A cohort simulated from pd_grm: the data block, the true parameters and the latents.

    Validation: EXPERIMENTAL.
    """

    stan_data: StanData
    theta: dict[str, Any]
    latents: dict[str, Any] = field(default_factory=dict)
    seed: int = 0

    def truth(self) -> dict[str, float]:
        """Return the true global parameters as named scalars.

        Validation: EXPERIMENTAL.
        """
        return flatten_theta(self.theta)

    def item_table(self) -> pd.DataFrame:
        """Return the scored items in long form: participant, observation row, grid node, item and score.

        Validation: EXPERIMENTAL.
        """
        data = self.stan_data.data
        ids = list(self.stan_data.participant_ids) or [str(i + 1) for i in range(int(data["N"]))]
        owner = np.repeat(np.arange(int(data["N"])), np.asarray(data["obs_count"], int))
        counts = np.asarray(data["obs_item_count"], int)
        obs = np.repeat(np.arange(len(counts)), counts)
        return pd.DataFrame(
            {
                "participant": [ids[i] for i in owner[obs]],
                "obs": obs,
                "node": np.asarray(data["obs_node"], int)[obs],
                "item": np.asarray(data["item_j"], int),
                "score": np.asarray(data["item_y"], int),
            }
        )


@validation("EXPERIMENTAL")
def simulate_item_cohort(
    n_participants: int,
    *,
    seed: int = C.MASTER_SEED,
    theta: Mapping[str, Any] | None = None,
    patterns: Sequence[VisitPattern] | None = None,
    n_items: int = UPDRS3_ITEMS,
    n_cat: int = UPDRS3_CATEGORIES,
    share_missing: float = 0.0,
    ledd_in_mu_U: int = 1,
    practice_tau_years: float = PRACTICE_TAU_YEARS,
    n_pathway: int = 0,
    prior: Mapping[str, float] | None = None,
) -> ItemCohort:
    """Simulate a synthetic cohort from pd_grm, drawing the parameters from its prior unless given.

    Validation: EXPERIMENTAL.
    """
    rng = np.random.default_rng(seed)
    pats = list(patterns) if patterns is not None else synthetic_visit_patterns(max(n_participants, 50), rng)
    th = dict(theta) if theta is not None else draw_grm_prior(rng, n_pathway, prior=prior, n_items=n_items, n_cat=n_cat)
    latents: dict[str, Any] = {}
    data = simulate_item_replicate(
        pats,
        n_participants,
        th,
        rng,
        share_missing=share_missing,
        ledd_in_mu_U=ledd_in_mu_U,
        practice_tau_years=practice_tau_years,
        prior=prior,
        latents=latents,
    )
    width = max(5, len(str(n_participants)))
    ids = [f"{i + 1:0{width}d}" for i in range(n_participants)]
    audit = {"pd_grm": {"simulated": True, "share_missing": share_missing}}
    return ItemCohort(
        stan_data=StanData(data=data, audit=audit, participant_ids=ids), theta=th, latents=latents, seed=seed
    )
