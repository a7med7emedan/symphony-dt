"""Data and simulation for pd_jm, the joint model of scores, dropout and death registered beside pd_v2.

pd_jm keeps the pd_v2 latent process and observation model. It adds two competing exit causes,
dropout and death, whose hazards depend on the latent state. With x = inv_logit(s), the hazard of
cause e is lambda_e = exp(alpha0_e + alpha_e . x). Loss to follow-up then enters the likelihood,
instead of being assumed to be ignorable. This is the shared latent structure of joint models of
longitudinal and time-to-event data, as set out by Henderson, Diggle and Dobson (2000) and by
Rizopoulos (2012). The hazard is held at its value at the start of each step of the grid.

Everything here works on synthetic data from the package's own simulator.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy.special import expit, ndtr, ndtri

from symphony_dt import constants as C
from symphony_dt.config import ModelConfig
from symphony_dt.data.simulate import (
    VisitPattern,
    coupling_matrix,
    draw_prior,
    flatten_theta,
    synthetic_visit_patterns,
)
from symphony_dt.data.stan_data import StanData, dt_years_from_days, substeps_days
from symphony_dt.labels import validation

__all__ = [
    "EXIT_CAUSES",
    "PD_JM_PRIOR",
    "JointCohort",
    "cumulative_incidence",
    "draw_joint_prior",
    "exit_hazards",
    "exit_log_likelihood",
    "exit_summary",
    "joint_stan_data",
    "simulate_joint_cohort",
    "simulate_joint_replicate",
]

#: Exit causes in Stan order. Status 0 means follow-up ended without an exit.
EXIT_CAUSES: tuple[str, str] = ("dropout", "death")
#: Prior settings that pd_jm adds to the pd_v2 priors. Hazards are per year.
PD_JM_PRIOR: Mapping[str, float] = {
    "alpha0_dropout_mean": -3.0,
    "alpha0_death_mean": -4.0,
    "alpha0_sd": 1.0,
    "alpha_sd": 1.0,
}


def _check_alpha(alpha0: ArrayLike, alpha: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    a0 = np.asarray(alpha0, float)
    al = np.asarray(alpha, float)
    if a0.shape != (2,) or al.shape != (2, 3):
        raise ValueError("alpha0 must have shape (2,) and alpha shape (2, 3)")
    return a0, al


@validation("TESTED")
def exit_hazards(alpha0: ArrayLike, alpha: ArrayLike, s: ArrayLike) -> NDArray[np.float64]:
    """Return the hazard per year of dropout and of death at latent state `s`.

    The hazard of cause e is exp(alpha0_e + alpha_e . x), with x = inv_logit(s). Because x lies in
    0 to 1, alpha_e,j is the change in the log hazard across the whole range of domain j.

    Args:
        alpha0: Log baseline hazards, dropout then death, shape (2,).
        alpha: Associations with x, rows dropout and death, shape (2, 3).
        s: Latent states, shape (3,) or (n, 3).

    Returns:
        Hazards with shape (2,) or (n, 2).

    Validation: TESTED.
    """
    a0, al = _check_alpha(alpha0, alpha)
    ss = np.asarray(s, float)
    if ss.shape[-1] != 3:
        raise ValueError("s must have 3 domains on its last axis")
    return np.asarray(np.exp(a0 + expit(ss) @ al.T), float)


@validation("TESTED")
def exit_log_likelihood(h: ArrayLike, states: ArrayLike, status: int, alpha0: ArrayLike, alpha: ArrayLike) -> float:
    """Return the exit log likelihood of one participant, as pd_jm computes it.

    The hazard on each step is held at the state at its start. The result is minus the summed
    cumulative hazard of both causes, plus the log hazard of the exit cause at the start of the
    last step when `status` is 1 or 2.

    Args:
        h: Step lengths in years, length K.
        states: Latent states at the K + 1 grid nodes, shape (3, K + 1).
        status: 0 for no exit, 1 for dropout, 2 for death.
        alpha0: Log baseline hazards, shape (2,).
        alpha: Associations with x, shape (2, 3).

    Returns:
        The log likelihood of the exit time and cause given the latent path.

    Validation: TESTED.
    """
    steps = np.asarray(h, float)
    path = np.asarray(states, float)
    if path.shape != (3, steps.size + 1):
        raise ValueError("states must have shape (3, K + 1) for K steps")
    if status not in (0, 1, 2):
        raise ValueError("status must be 0, 1 or 2")
    if status and steps.size == 0:
        raise ValueError("an exit needs at least one follow-up step")
    rates = exit_hazards(alpha0, alpha, path[:, :-1].T) if steps.size else np.zeros((0, 2))
    lp = -float(np.sum(steps * rates.sum(axis=1)))
    if status:
        lp += float(np.log(rates[-1, status - 1]))
    return lp


@validation("TESTED")
def cumulative_incidence(alpha0: ArrayLike, alpha: ArrayLike, s: ArrayLike, t: ArrayLike) -> NDArray[np.float64]:
    """Return the cumulative incidence of dropout and of death by time `t`, with the state held at `s`.

    With constant cause hazards lambda_e and total Lambda, the incidence of cause e is
    lambda_e / Lambda times (1 - exp(-Lambda t)). This is the textbook competing risks result and
    serves as a known answer for the simulator.

    Args:
        alpha0: Log baseline hazards, shape (2,).
        alpha: Associations with x, shape (2, 3).
        s: One latent state, shape (3,).
        t: Times in years, any shape.

    Returns:
        Incidences with shape t.shape + (2,).

    Validation: TESTED.
    """
    rates = exit_hazards(alpha0, alpha, s)
    total = float(rates.sum())
    tt = np.asarray(t, float)[..., None]
    if np.any(tt < 0):
        raise ValueError("t must be non-negative")
    return np.asarray(rates / total * (1.0 - np.exp(-total * tt)), float)


def _prior_entries(prior: Mapping[str, float] | None) -> dict[str, Any]:
    pr = {**PD_JM_PRIOR, **(prior or {})}
    return {
        "alpha0_prior_mean": [float(pr["alpha0_dropout_mean"]), float(pr["alpha0_death_mean"])],
        "alpha0_prior_sd": float(pr["alpha0_sd"]),
        "alpha_prior_sd": float(pr["alpha_sd"]),
    }


@validation("EXPERIMENTAL")
def draw_joint_prior(
    rng: np.random.Generator,
    n_pathway: int = 0,
    hyper: Mapping[str, Any] | None = None,
    prior: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Draw the pd_jm global parameters from its prior.

    The pd_v2 parameters follow `draw_prior`. The exit parameters are normal: alpha0 around a
    dropout hazard near 5 percent and a death hazard near 2 percent a year, and alpha around zero.

    Validation: EXPERIMENTAL.
    """
    pr = {**PD_JM_PRIOR, **(prior or {})}
    theta = draw_prior(rng, n_pathway, hyper)
    means = np.array([pr["alpha0_dropout_mean"], pr["alpha0_death_mean"]], float)
    theta["alpha0"] = rng.normal(means, pr["alpha0_sd"])
    theta["alpha"] = rng.normal(0.0, pr["alpha_sd"], size=(2, 3))
    return theta


def _draw_score(rng: np.random.Generator, mu: float, sd: float, lower: float, upper: float, censored: int) -> float:
    if censored:
        return float(np.clip(rng.normal(mu, sd), lower, upper))
    lo = ndtr((lower - mu) / sd)
    hi = ndtr((upper - mu) / sd)
    u = float(np.clip(lo + rng.uniform() * (hi - lo), 1e-12, 1 - 1e-12))
    return float(mu + sd * ndtri(u))


@validation("EXPERIMENTAL")
def simulate_joint_replicate(
    patterns: Sequence[VisitPattern],
    n: int,
    theta: Mapping[str, Any],
    rng: np.random.Generator,
    *,
    config: ModelConfig | None = None,
    grainsize: int = 1,
    prior: Mapping[str, float] | None = None,
    exit_in_likelihood: int = 1,
    latents: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Simulate one replicate from pd_jm and return it as a pd_jm data block.

    Each participant follows a planned visit pattern on the pd_v2 sub-step grid. On every sub-step
    the exit time is exponential with the total hazard at the start of the step. An exit inside a
    step ends follow-up there: the step is cut at the exit time, the cause is drawn in proportion
    to the cause hazards, and later visits are never seen. This is exact for the piecewise constant
    hazard that pd_jm assumes. A participant who reaches the last planned visit has status 0.
    `latents`, when given, is filled with the true `s0`, `b_raw`, `eps` and per-participant rates.

    Validation: EXPERIMENTAL.
    """
    cfg = config or ModelConfig.primary()
    xbar = np.asarray(cfg.sigma_xbar, float)
    lower = np.array([C.SCALE_BOUNDS[k][0] for k in C.ENDPOINTS], float)
    upper = np.array([C.SCALE_BOUNDS[k][1] for k in C.ENDPOINTS], float)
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
    sigma_obs = np.asarray(theta["sigma_obs"], float)
    kappa = np.asarray(theta["kappa"], float)
    lam = float(theta["lambda_ledd"])
    alpha0, alpha = _check_alpha(theta["alpha0"], theta["alpha"])

    K = np.zeros(n, dtype=int)
    step_start = np.zeros(n, dtype=int)
    obs_start = np.zeros(n, dtype=int)
    obs_count = np.zeros(n, dtype=int)
    status = np.zeros(n, dtype=int)
    h: list[float] = []
    obs_node: list[int] = []
    obs_k: list[int] = []
    y: list[float] = []
    obs_ledd: list[float] = []
    s0_true: list[NDArray[np.float64]] = []
    b_raw_true: list[NDArray[np.float64]] = []
    eps_true: list[NDArray[np.float64]] = []
    rates_true: list[NDArray[np.float64]] = []

    for i in range(n):
        pattern = patterns[chosen[i]]
        counts = substeps_days(pattern["dt_days"], cfg.h_max_years)
        mask = pattern["observed"]
        step_start[i] = len(h)
        obs_start[i] = len(y)
        b_raw_i = rng.normal(size=3)
        r = mu_r + Gamma @ dmat[:, i] + (Amat @ zmat[:, i] if n_pathway else 0.0) + sigma_r * b_raw_i
        rates_true.append(r)
        s = rng.normal(size=3)
        s0_true.append(s.copy())
        b_raw_true.append(b_raw_i)
        visit_states = [(1, s.copy())]
        node = 1
        exited = False
        for interval_index, interval in enumerate(pattern["dt_years"]):
            count = int(counts[interval_index])
            step = interval / count if count else 0.0
            for _ in range(count):
                hazards = exit_hazards(alpha0, alpha, s)
                wait = rng.exponential(1.0 / hazards.sum())
                length = min(step, wait)
                drive = np.logaddexp(0.0, r + Cm @ expit(s))
                e = rng.normal(size=3)
                xi = np.exp(-0.5 * length * sigma_xi**2 + np.sqrt(length) * sigma_xi * e)
                s = s + length * drive * xi
                eps_true.append(e)
                h.append(float(length))
                node += 1
                if wait < step:
                    status[i] = 1 + int(rng.uniform() * hazards.sum() >= hazards[0])
                    exited = True
                    break
            if exited:
                break
            visit_states.append((node, s.copy()))

        for visit, (node_index, state) in enumerate(visit_states):
            if visit >= mask.shape[0]:
                break
            for k in range(1, 4):
                if not mask[visit, k - 1]:
                    continue
                linpred = a[k - 1] + b[k - 1] * state[k - 1]
                if cfg.ledd_in_mu_U and k == 1:
                    linpred += lam * ledd_std[i]
                link = expit(linpred)
                mu = lower[k - 1] + (upper[k - 1] - lower[k - 1]) * ((1 - link) if k == 2 else link)
                sd = sigma_obs[k - 1]
                if cfg.state_dependent_sigma:
                    sd = sd * np.exp(kappa[k - 1] * (expit(state[k - 1]) - xbar[k - 1]))
                sd = max(float(sd), 1e-6)
                obs_node.append(node_index)
                obs_k.append(k)
                y.append(_draw_score(rng, mu, sd, lower[k - 1], upper[k - 1], cfg.censored[k - 1]))
                obs_ledd.append(float(ledd_std[i]) if k == 1 else 0.0)
        K[i] = len(h) - step_start[i]
        obs_count[i] = len(y) - obs_start[i]

    if latents is not None:
        latents["s0"] = np.array(s0_true, float).T
        latents["b_raw"] = np.array(b_raw_true, float).T
        latents["eps"] = np.array(eps_true, float).T if eps_true else np.zeros((3, 0), float)
        latents["r"] = np.array(rates_true, float).T

    return {
        "N": int(n),
        "P": n_pathway,
        "n_steps": len(h),
        "n_obs": len(y),
        "K": K.tolist(),
        "step_start": step_start.tolist(),
        "obs_start": obs_start.tolist(),
        "obs_count": obs_count.tolist(),
        "h": h,
        "obs_node": obs_node,
        "obs_k": obs_k,
        "y": y,
        "obs_ledd": obs_ledd,
        "dmat": dmat.tolist(),
        "zmat": zmat.tolist(),
        "Lk": lower.tolist(),
        "Uk": upper.tolist(),
        "mu_r_prior_mean": C.PRIOR_CORRECTED["mu_r_mean"],
        "mu_r_prior_sd": C.PRIOR_CORRECTED["mu_r_sd"],
        "a_prior_mean": list(C.PRIOR_CORRECTED["a_mean"]),
        "a_prior_sd": C.PRIOR_CORRECTED["a_sd"],
        "prior_only": 0,
        "grainsize": int(grainsize),
        "censored": list(cfg.censored),
        "state_dependent_sigma": int(cfg.state_dependent_sigma),
        "ledd_in_mu_U": int(cfg.ledd_in_mu_U),
        "sigma_xbar": [float(v) for v in xbar],
        "exit_status": status.tolist(),
        **_prior_entries(prior),
        "exit_in_likelihood": int(exit_in_likelihood),
    }


@validation("EXPERIMENTAL")
def joint_stan_data(
    stan_data: StanData,
    exit_status: Sequence[int],
    exit_gap_days: Sequence[float] | None = None,
    *,
    h_max_years: float = C.H_MAX_YEARS,
    prior: Mapping[str, float] | None = None,
    exit_in_likelihood: int = 1,
) -> StanData:
    """Convert a pd_v2 data block into a pd_jm data block by adding each participant's exit.

    `exit_gap_days` is the time in whole days from a participant's last grid node to the end of
    follow-up, at an exit or at censoring. The gap is split into sub-steps by the pd_v2 grid rule
    and appended to that participant's steps. An exit with no follow-up step at all raises.

    Args:
        stan_data: A block from `build_stan_data` or the pd_v2 simulator.
        exit_status: Per participant, 0 for no exit, 1 for dropout and 2 for death.
        exit_gap_days: Per participant gap in whole days; zero for all when omitted.
        h_max_years: Largest sub-step in years for the appended gap.
        prior: Overrides for `PD_JM_PRIOR`.
        exit_in_likelihood: 0 drops the exit terms, which gives the pd_v2 likelihood.

    Returns:
        The pd_jm data block, with an audit of the exits.

    Validation: EXPERIMENTAL.
    """
    source = dict(stan_data.data)
    n = int(source["N"])
    status = np.asarray(exit_status, int)
    gaps = np.zeros(n) if exit_gap_days is None else np.asarray(exit_gap_days, float)
    if status.shape != (n,) or gaps.shape != (n,):
        raise ValueError("exit_status and exit_gap_days need one entry per participant")
    if np.any((status < 0) | (status > 2)):
        raise ValueError("exit_status must hold 0, 1 or 2")
    counts = substeps_days(gaps, h_max_years)
    lengths = dt_years_from_days(gaps)
    K_old = np.asarray(source["K"], int)
    starts = np.asarray(source["step_start"], int)
    h_old = np.asarray(source["h"], float)
    h_new: list[float] = []
    step_start: list[int] = []
    K_new: list[int] = []
    for i in range(n):
        step_start.append(len(h_new))
        h_new.extend(h_old[starts[i] : starts[i] + K_old[i]].tolist())
        if counts[i]:
            h_new.extend([float(lengths[i] / counts[i])] * int(counts[i]))
        K_new.append(len(h_new) - step_start[-1])
        if status[i] and K_new[-1] == 0:
            raise ValueError(f"participant {i + 1} has an exit but no follow-up step; give a positive gap")
    data = {**source, "K": K_new, "step_start": step_start, "h": h_new, "n_steps": len(h_new)}
    data.update(
        {
            "exit_status": status.tolist(),
            **_prior_entries(prior),
            "exit_in_likelihood": int(exit_in_likelihood),
        }
    )
    audit = {
        **stan_data.audit,
        "pd_jm": {
            "dropouts": int(np.sum(status == 1)),
            "deaths": int(np.sum(status == 2)),
            "appended_steps": int(counts.sum()),
        },
    }
    return StanData(data=data, audit=audit, participant_ids=list(stan_data.participant_ids))


@validation("TESTED")
def exit_summary(data: Mapping[str, Any]) -> pd.DataFrame:
    """Return the number of participants and the mean follow-up in years by exit status.

    Args:
        data: A pd_jm data block.

    Returns:
        One row per status, `none`, `dropout` and `death`, with `n` and `mean_follow_up_years`.

    Validation: TESTED.
    """
    status = np.asarray(data["exit_status"], int)
    h = np.asarray(data["h"], float)
    follow = np.array(
        [h[s : s + k].sum() for s, k in zip(data["step_start"], data["K"], strict=True)],
        float,
    )
    rows = []
    for code, label in enumerate(("none", *EXIT_CAUSES)):
        chosen = status == code
        rows.append(
            {
                "status": label,
                "n": int(chosen.sum()),
                "mean_follow_up_years": float(follow[chosen].mean()) if chosen.any() else float("nan"),
            }
        )
    return pd.DataFrame(rows)


@validation("EXPERIMENTAL")
@dataclass
class JointCohort:
    """A cohort simulated from pd_jm: the data block, the true parameters and the latents.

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
def simulate_joint_cohort(
    n_participants: int,
    *,
    seed: int = C.MASTER_SEED,
    theta: Mapping[str, Any] | None = None,
    patterns: Sequence[VisitPattern] | None = None,
    config: ModelConfig | None = None,
    n_pathway: int = 0,
    prior: Mapping[str, float] | None = None,
) -> JointCohort:
    """Simulate a synthetic cohort from pd_jm, drawing the parameters from its prior unless given.

    Validation: EXPERIMENTAL.
    """
    rng = np.random.default_rng(seed)
    pats = list(patterns) if patterns is not None else synthetic_visit_patterns(max(n_participants, 50), rng)
    th = dict(theta) if theta is not None else draw_joint_prior(rng, n_pathway, prior=prior)
    latents: dict[str, Any] = {}
    data = simulate_joint_replicate(pats, n_participants, th, rng, config=config, prior=prior, latents=latents)
    width = max(5, len(str(n_participants)))
    ids = [f"{i + 1:0{width}d}" for i in range(n_participants)]
    status = np.asarray(data["exit_status"], int)
    audit = {"pd_jm": {"simulated": True, "dropouts": int(np.sum(status == 1)), "deaths": int(np.sum(status == 2))}}
    return JointCohort(
        stan_data=StanData(data=data, audit=audit, participant_ids=ids), theta=th, latents=latents, seed=seed
    )
