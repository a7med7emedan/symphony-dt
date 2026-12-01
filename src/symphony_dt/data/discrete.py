"""Data and simulation for pd_bb, the discrete observation model registered beside pd_v2.

pd_bb keeps the pd_v2 latent process and reads each endpoint as an integer sum score. The
likelihood is beta-binomial on the scale's range, so the floor and the ceiling carry positive mass
without truncation or censoring. Arostegui, Nunez-Anton and Quintana (2007) argued for this
likelihood for bounded health scores. MoCA also carries a transient practice term. Repeated
cognitive testing can raise scores for reasons unrelated to disease (Goldberg and colleagues, 2015).
The term decays with the time since the previous MoCA and never enters the latent transition.

Everything here works on synthetic data from the package's own simulator.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import expit

from symphony_dt import constants as C
from symphony_dt.data.simulate import (
    VisitPattern,
    coupling_matrix,
    draw_prior,
    flatten_theta,
    synthetic_visit_patterns,
)
from symphony_dt.data.stan_data import StanData, substeps_days
from symphony_dt.labels import validation

__all__ = [
    "PD_BB_PRIOR",
    "PRACTICE_ENDPOINT",
    "PRACTICE_TAU_YEARS",
    "DiscreteCohort",
    "beta_binomial_moments",
    "discrete_stan_data",
    "draw_discrete_prior",
    "practice_weights",
    "simulate_discrete_cohort",
    "simulate_discrete_replicate",
]

#: Endpoint that carries the practice term.
PRACTICE_ENDPOINT = "moca"
#: Default decay time of the practice term in years.
PRACTICE_TAU_YEARS = 1.0
#: Prior settings that pd_bb adds to the pd_v2 priors.
PD_BB_PRIOR: Mapping[str, float] = {
    "phi_log_mean": 3.0,
    "phi_log_sd": 1.0,
    "gamma_practice_sd": 0.5,
}

_P_FLOOR = 1e-9


@validation("TESTED")
def beta_binomial_moments(p: ArrayLike, phi: ArrayLike, n: ArrayLike) -> tuple[NDArray[Any], NDArray[Any]]:
    """Return the mean and variance of a beta-binomial count with mean share `p` and precision `phi`.

    The shapes are alpha = p phi and beta = (1 - p) phi. The mean is n p and the variance is
    n p (1 - p) (phi + n) / (phi + 1). As phi grows the variance tends to the binomial one.

    Args:
        p: Mean share of the maximum score, in 0 to 1.
        phi: Precision, positive.
        n: Number of trials, the scale width U - L.

    Returns:
        The mean and the variance of the count above the floor.

    Validation: TESTED.
    """
    pp = np.asarray(p, float)
    ph = np.asarray(phi, float)
    nn = np.asarray(n, float)
    if np.any(ph <= 0):
        raise ValueError("phi must be positive")
    if np.any((pp < 0) | (pp > 1)):
        raise ValueError("p must lie in 0 to 1")
    mean = nn * pp
    var = nn * pp * (1 - pp) * (ph + nn) / (ph + 1)
    return mean, var


def _node_times(data: Mapping[str, Any], i: int) -> NDArray[np.float64]:
    start, k = int(data["step_start"][i]), int(data["K"][i])
    steps = np.asarray(data["h"], float)[start : start + k]
    return np.concatenate([[0.0], np.cumsum(steps)])


@validation("TESTED")
def practice_weights(
    data: Mapping[str, Any],
    *,
    tau_years: float = PRACTICE_TAU_YEARS,
    endpoint: str = PRACTICE_ENDPOINT,
) -> NDArray[np.float64]:
    """Return the transient practice weight of every observation in a Stan data block.

    The weight is zero for any other endpoint and for a participant's first score on `endpoint`.
    A later score gets exp(-gap / tau), where gap is the time in years since the previous score.
    So the gain is largest soon after a test and fades as the interval grows.

    Args:
        data: A pd_v2 or pd_bb data block, with `K`, `step_start`, `h`, `obs_start`, `obs_count`,
            `obs_node` and `obs_k`.
        tau_years: Decay time in years, positive.
        endpoint: Endpoint that carries the term.

    Returns:
        One weight per observation, in 0 to 1.

    Validation: TESTED.
    """
    if not tau_years > 0:
        raise ValueError("tau_years must be positive")
    k_target = C.ENDPOINT_INDEX[endpoint]
    obs_node = np.asarray(data["obs_node"], int)
    obs_k = np.asarray(data["obs_k"], int)
    weights = np.zeros(len(obs_k), float)
    for i in range(int(data["N"])):
        start, count = int(data["obs_start"][i]), int(data["obs_count"][i])
        rows = [start + o for o in range(count) if obs_k[start + o] == k_target]
        if len(rows) < 2:
            continue
        times = _node_times(data, i)
        rows.sort(key=lambda r: obs_node[r])
        for previous, current in itertools.pairwise(rows):
            gap = times[obs_node[current] - 1] - times[obs_node[previous] - 1]
            weights[current] = float(np.exp(-gap / tau_years))
    return weights


def _bounds() -> tuple[list[int], list[int]]:
    lower = [int(C.SCALE_BOUNDS[k][0]) for k in C.ENDPOINTS]
    upper = [int(C.SCALE_BOUNDS[k][1]) for k in C.ENDPOINTS]
    return lower, upper


def _prior_entries(prior: Mapping[str, float] | None) -> dict[str, float]:
    pr = {**PD_BB_PRIOR, **(prior or {})}
    return {
        "phi_prior_log_mean": float(pr["phi_log_mean"]),
        "phi_prior_log_sd": float(pr["phi_log_sd"]),
        "gamma_practice_prior_sd": float(pr["gamma_practice_sd"]),
    }


@validation("EXPERIMENTAL")
def discrete_stan_data(
    stan_data: StanData,
    *,
    practice_tau_years: float = PRACTICE_TAU_YEARS,
    round_scores: bool = False,
    prior: Mapping[str, float] | None = None,
) -> StanData:
    """Convert a pd_v2 data block into a pd_bb data block.

    Scores must be whole numbers inside their scale bounds. A non-integer score raises unless
    `round_scores` is set, which rounds to the nearest integer and records how many moved. The
    pd_v2 switches for truncation, censoring and state-dependent noise are dropped. They have no
    meaning under a discrete likelihood. The LEDD switch is kept.

    Args:
        stan_data: A block from `build_stan_data` or the pd_v2 simulator.
        practice_tau_years: Decay time of the MoCA practice term.
        round_scores: Round non-integer scores instead of raising.
        prior: Overrides for `PD_BB_PRIOR`.

    Returns:
        The pd_bb data block, with an audit of the conversion.

    Validation: EXPERIMENTAL.
    """
    source = dict(stan_data.data)
    y = np.asarray(source["y"], float)
    rounded = np.rint(y)
    moved = int(np.sum(np.abs(y - rounded) > 1e-9))
    if moved and not round_scores:
        raise ValueError(f"{moved} scores are not whole numbers; pass round_scores=True to round them")
    lower, upper = _bounds()
    obs_k = np.asarray(source["obs_k"], int)
    lo = np.asarray(lower)[obs_k - 1]
    hi = np.asarray(upper)[obs_k - 1]
    if np.any((rounded < lo) | (rounded > hi)):
        raise ValueError("a score lies outside its scale bounds")
    data = {
        key: value
        for key, value in source.items()
        if key not in {"y", "censored", "state_dependent_sigma", "sigma_xbar", "Lk", "Uk"}
    }
    data.update(
        {
            "y": [int(v) for v in rounded],
            "obs_practice": practice_weights(source, tau_years=practice_tau_years).tolist(),
            "Lk": lower,
            "Uk": upper,
            "ledd_in_mu_U": int(source.get("ledd_in_mu_U", 1)),
            **_prior_entries(prior),
        }
    )
    audit = {
        **stan_data.audit,
        "pd_bb": {"scores_rounded": moved, "practice_tau_years": practice_tau_years},
    }
    return StanData(data=data, audit=audit, participant_ids=list(stan_data.participant_ids))


@validation("EXPERIMENTAL")
def draw_discrete_prior(
    rng: np.random.Generator,
    n_pathway: int = 0,
    hyper: Mapping[str, Any] | None = None,
    prior: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Draw the pd_bb global parameters from its prior.

    The dynamic parameters follow the pd_v2 prior through `draw_prior`. The Gaussian noise
    parameters are replaced by a log-normal precision per endpoint and a normal practice gain.

    Validation: EXPERIMENTAL.
    """
    pr = {**PD_BB_PRIOR, **(prior or {})}
    theta = draw_prior(rng, n_pathway, hyper)
    theta.pop("sigma_obs")
    theta.pop("kappa")
    theta["phi"] = rng.lognormal(pr["phi_log_mean"], pr["phi_log_sd"], size=3)
    theta["gamma_practice"] = float(rng.normal(0.0, pr["gamma_practice_sd"]))
    return theta


def _share(k: int, linpred: float, gamma: float, weight: float) -> float:
    p = float(expit(-linpred + gamma * weight)) if k == 2 else float(expit(linpred))
    return min(max(p, _P_FLOOR), 1 - _P_FLOOR)


@validation("EXPERIMENTAL")
def simulate_discrete_replicate(
    patterns: Sequence[VisitPattern],
    n: int,
    theta: Mapping[str, Any],
    rng: np.random.Generator,
    *,
    ledd_in_mu_U: int = 1,
    practice_tau_years: float = PRACTICE_TAU_YEARS,
    h_max: float = C.H_MAX_YEARS,
    grainsize: int = 1,
    prior: Mapping[str, float] | None = None,
    latents: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Simulate one replicate from pd_bb and return it as a pd_bb data block.

    The latent paths follow the pd_v2 process on the same sub-step grid. Each scored endpoint is
    drawn as L plus a beta-binomial count on U - L trials. `latents`, when given, is filled with the
    true `s0`, `b_raw` and `eps` on the Stan indexing.

    Validation: EXPERIMENTAL.
    """
    lower, upper = _bounds()
    chosen = rng.integers(0, len(patterns), size=n)
    Cm = coupling_matrix(theta)
    n_pathway = int(np.asarray(theta["Amat"]).shape[1])
    dmat = np.vstack(
        [
            rng.normal(size=n),
            rng.binomial(1, 0.54, size=n).astype(float),
            rng.binomial(1, 0.51, size=n).astype(float),
        ]
    )
    zmat = rng.normal(size=(n_pathway, n)) if n_pathway else np.zeros((0, n))
    ledd_std = rng.normal(size=n)

    mu_r = np.asarray(theta["mu_r"], float)
    Gamma = np.asarray(theta["Gamma"], float)
    Amat = np.asarray(theta["Amat"], float)
    sigma_r = np.asarray(theta["sigma_r"], float)
    sigma_xi = np.asarray(theta["sigma_xi"], float)
    a = np.asarray(theta["a"], float)
    b = np.asarray(theta["b"], float)
    phi = np.asarray(theta["phi"], float)
    gamma = float(theta["gamma_practice"])
    lam = float(theta["lambda_ledd"])

    K = np.zeros(n, dtype=int)
    step_start = np.zeros(n, dtype=int)
    obs_start = np.zeros(n, dtype=int)
    obs_count = np.zeros(n, dtype=int)
    h: list[float] = []
    obs_node: list[int] = []
    obs_k: list[int] = []
    obs_state: list[float] = []
    obs_ledd: list[float] = []
    s0_true: list[NDArray[np.float64]] = []
    b_raw_true: list[NDArray[np.float64]] = []
    eps_true: list[NDArray[np.float64]] = []

    for i in range(n):
        pattern = patterns[chosen[i]]
        counts = substeps_days(pattern["dt_days"], h_max)
        mask = pattern["observed"]
        step_start[i] = len(h)
        obs_start[i] = len(obs_k)
        b_raw_i = rng.normal(size=3)
        r = mu_r + Gamma @ dmat[:, i] + (Amat @ zmat[:, i] if n_pathway else 0.0) + sigma_r * b_raw_i
        s = rng.normal(size=3)
        s0_true.append(s.copy())
        b_raw_true.append(b_raw_i)
        states = [s.copy()]
        for interval_index, interval in enumerate(pattern["dt_years"]):
            count = int(counts[interval_index])
            if count:
                step = interval / count
                for _ in range(count):
                    drive = np.logaddexp(0.0, r + Cm @ expit(s))
                    e = rng.normal(size=3)
                    xi = np.exp(-0.5 * step * sigma_xi**2 + np.sqrt(step) * sigma_xi * e)
                    s = s + step * drive * xi
                    eps_true.append(e)
                    h.append(float(step))
            states.append(s.copy())
        for visit, state in enumerate(states):
            if visit >= mask.shape[0]:
                break
            node = 1 + int(counts[:visit].sum())
            for k in range(1, 4):
                if mask[visit, k - 1]:
                    obs_node.append(node)
                    obs_k.append(k)
                    obs_state.append(float(state[k - 1]))
                    obs_ledd.append(float(ledd_std[i]) if k == 1 else 0.0)
        K[i] = len(h) - step_start[i]
        obs_count[i] = len(obs_k) - obs_start[i]

    data: dict[str, Any] = {
        "N": int(n),
        "P": n_pathway,
        "n_steps": len(h),
        "n_obs": len(obs_k),
        "K": K.tolist(),
        "step_start": step_start.tolist(),
        "obs_start": obs_start.tolist(),
        "obs_count": obs_count.tolist(),
        "h": h,
        "obs_node": obs_node,
        "obs_k": obs_k,
    }
    weights = practice_weights(data, tau_years=practice_tau_years)
    y: list[int] = []
    for idx, k in enumerate(obs_k):
        linpred = a[k - 1] + b[k - 1] * obs_state[idx]
        if ledd_in_mu_U and k == 1:
            linpred += lam * obs_ledd[idx]
        p = _share(k, linpred, gamma, float(weights[idx]))
        share = rng.beta(p * phi[k - 1], (1 - p) * phi[k - 1])
        y.append(int(lower[k - 1] + rng.binomial(upper[k - 1] - lower[k - 1], share)))

    if latents is not None:
        latents["s0"] = np.array(s0_true, float).T
        latents["b_raw"] = np.array(b_raw_true, float).T
        latents["eps"] = np.array(eps_true, float).T if eps_true else np.zeros((3, 0), float)
        latents["obs_state"] = np.asarray(obs_state, float)

    data.update(
        {
            "y": y,
            "obs_ledd": obs_ledd,
            "obs_practice": weights.tolist(),
            "dmat": dmat.tolist(),
            "zmat": zmat.tolist(),
            "Lk": lower,
            "Uk": upper,
            "mu_r_prior_mean": C.PRIOR_CORRECTED["mu_r_mean"],
            "mu_r_prior_sd": C.PRIOR_CORRECTED["mu_r_sd"],
            "a_prior_mean": list(C.PRIOR_CORRECTED["a_mean"]),
            "a_prior_sd": C.PRIOR_CORRECTED["a_sd"],
            **_prior_entries(prior),
            "prior_only": 0,
            "grainsize": int(grainsize),
            "ledd_in_mu_U": int(ledd_in_mu_U),
        }
    )
    return data


@validation("EXPERIMENTAL")
@dataclass
class DiscreteCohort:
    """A cohort simulated from pd_bb: the data block, the true parameters and the latents.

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


@validation("EXPERIMENTAL")
def simulate_discrete_cohort(
    n_participants: int,
    *,
    seed: int = C.MASTER_SEED,
    theta: Mapping[str, Any] | None = None,
    patterns: Sequence[VisitPattern] | None = None,
    ledd_in_mu_U: int = 1,
    practice_tau_years: float = PRACTICE_TAU_YEARS,
    n_pathway: int = 0,
    prior: Mapping[str, float] | None = None,
) -> DiscreteCohort:
    """Simulate a synthetic cohort from pd_bb, drawing the parameters from its prior unless given.

    Validation: EXPERIMENTAL.
    """
    rng = np.random.default_rng(seed)
    pats = list(patterns) if patterns is not None else synthetic_visit_patterns(max(n_participants, 50), rng)
    th = dict(theta) if theta is not None else draw_discrete_prior(rng, n_pathway, prior=prior)
    latents: dict[str, Any] = {}
    data = simulate_discrete_replicate(
        pats,
        n_participants,
        th,
        rng,
        ledd_in_mu_U=ledd_in_mu_U,
        practice_tau_years=practice_tau_years,
        prior=prior,
        latents=latents,
    )
    width = max(5, len(str(n_participants)))
    ids = [f"{i + 1:0{width}d}" for i in range(n_participants)]
    audit = {"pd_bb": {"simulated": True, "practice_tau_years": practice_tau_years}}
    return DiscreteCohort(
        stan_data=StanData(data=data, audit=audit, participant_ids=ids), theta=th, latents=latents, seed=seed
    )
