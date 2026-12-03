"""Marginal likelihoods for pd_kf, the pd_v2 dynamics with the process innovations integrated out.

pd_v2 samples three innovations per grid step, so its dimension grows with follow-up. pd_kf keeps the
same latent process and data block, and integrates the innovations out per participant with an
extended Kalman filter (EKF). The start state and the rate deviations stay explicit parameters, so the
filter starts each participant with zero state variance. This module gives the same quantities in
Python, so the approximation can be checked against known answers and against Monte Carlo.

`kalman_log_likelihood` is the exact linear Gaussian filter. `marginal_step_moments` is the EKF
prediction over one step. `pd_kf_log_likelihood` is the full approximate marginal likelihood, as
pd_kf computes it. `conditional_log_likelihood` is the pd_v2 likelihood given the innovations, and
`monte_carlo_log_likelihood` averages it over innovations drawn from their prior. That average is
unbiased for the exact marginal likelihood, and serves as the reference for the EKF.

The filter follows the extended Kalman filter as set out by Särkkä (2013). Integrating latent
increments out of a state-space model to speed up sampling is a standard device; this is one
instance of it, applied to pd_v2. Everything here works on synthetic data only.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import expit, logsumexp

from symphony_dt.data.simulate import coupling_matrix
from symphony_dt.labels import validation

__all__ = [
    "conditional_log_likelihood",
    "kalman_log_likelihood",
    "marginal_step_moments",
    "monte_carlo_log_likelihood",
    "participant_rates",
    "pd_kf_log_likelihood",
]

_LOG_2PI = float(np.log(2.0 * np.pi))


@validation("TESTED")
def kalman_log_likelihood(
    y: ArrayLike,
    transition: ArrayLike,
    transition_cov: ArrayLike,
    observation: ArrayLike,
    observation_cov: ArrayLike,
    m0: ArrayLike,
    P0: ArrayLike,
) -> float:
    """Return the exact log likelihood of a linear Gaussian state-space model by the Kalman filter.

    The state follows x_t = F x_(t-1) + w_t with w_t ~ N(0, Q), and x_0 ~ N(m0, P0). Each row of
    `y` is read as y_t = H x_t + v_t with v_t ~ N(0, R). A missing value is NaN and is skipped.

    Args:
        y: Observations, shape (T, q). NaN marks a missing value.
        transition: F, shape (n, n).
        transition_cov: Q, shape (n, n).
        observation: H, shape (q, n).
        observation_cov: R, shape (q, q).
        m0: Mean of the first state, shape (n,).
        P0: Covariance of the first state, shape (n, n).

    Returns:
        The log density of the observed values, with the states integrated out.

    Validation: TESTED.
    """
    Y = np.atleast_2d(np.asarray(y, float))
    F = np.asarray(transition, float)
    Q = np.asarray(transition_cov, float)
    H = np.asarray(observation, float)
    R = np.asarray(observation_cov, float)
    m = np.asarray(m0, float).copy()
    P = np.asarray(P0, float).copy()
    n = m.shape[0]
    if F.shape != (n, n) or Q.shape != (n, n) or P.shape != (n, n):
        raise ValueError("transition, transition_cov and P0 must be (n, n) for a state of length n")
    if H.shape != (Y.shape[1], n) or R.shape != (Y.shape[1], Y.shape[1]):
        raise ValueError("observation must be (q, n) and observation_cov (q, q) for q columns of y")
    lp = 0.0
    for t in range(Y.shape[0]):
        if t > 0:
            m = F @ m
            P = F @ P @ F.T + Q
        seen = ~np.isnan(Y[t])
        if not seen.any():
            continue
        Ht = H[seen]
        S = Ht @ P @ Ht.T + R[np.ix_(seen, seen)]
        resid = Y[t, seen] - Ht @ m
        chol = np.linalg.cholesky(S)
        z = np.linalg.solve(chol, resid)
        lp += -0.5 * float(z @ z) - float(np.sum(np.log(np.diag(chol)))) - 0.5 * seen.sum() * _LOG_2PI
        gain = np.linalg.solve(S, Ht @ P).T
        m = m + gain @ resid
        P = P - gain @ Ht @ P
        P = 0.5 * (P + P.T)
    return lp


@validation("TESTED")
def marginal_step_moments(
    m: ArrayLike, P: ArrayLike, dt: float, r: ArrayLike, coupling: ArrayLike, sigma_xi: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the EKF predicted mean and covariance of the pd_v2 latent state after one step.

    pd_v2 moves s by dt * softplus(r + C x) * xi, with x = inv_logit(s) and xi lognormal with mean 1.
    The mean moves by dt * softplus(r + C x) at x = inv_logit(m). The covariance is F P F' + Q, with
    F the Jacobian of the mean step and Q diagonal, Q_jj = (dt * drive_j)^2 (exp(dt sigma_xi_j^2) - 1).

    Args:
        m: Current mean of s, shape (3,).
        P: Current covariance of s, shape (3, 3).
        dt: Step length in years.
        r: Participant rates, shape (3,).
        coupling: The coupling matrix C, shape (3, 3).
        sigma_xi: Process noise scales, shape (3,).

    Returns:
        The predicted mean and covariance.

    Validation: TESTED.
    """
    mm = np.asarray(m, float)
    PP = np.asarray(P, float)
    Cm = np.asarray(coupling, float)
    sx = np.asarray(sigma_xi, float)
    if dt < 0:
        raise ValueError("dt must be non-negative")
    x = expit(mm)
    lin = np.asarray(r, float) + Cm @ x
    drive = np.logaddexp(0.0, lin)
    F = np.eye(3) + dt * (expit(lin)[:, None] * Cm) * (x * (1.0 - x))[None, :]
    Q = np.diag((dt * drive) ** 2 * np.expm1(dt * sx**2))
    return mm + dt * drive, F @ PP @ F.T + Q


@validation("TESTED")
def participant_rates(data: Mapping[str, Any], theta: Mapping[str, Any], b_raw: ArrayLike) -> NDArray[np.float64]:
    """Return the progression rates r of every participant, shape (3, N), as pd_v2 forms them.

    r_i = mu_r + Gamma d_i + A z_i + sigma_r * b_raw_i.

    Validation: TESTED.
    """
    n = int(data["N"])
    br = np.asarray(b_raw, float)
    if br.shape != (3, n):
        raise ValueError("b_raw must have shape (3, N)")
    dmat = np.asarray(data["dmat"], float).reshape(3, n)
    rates = np.asarray(theta["mu_r"], float)[:, None] + np.asarray(theta["Gamma"], float) @ dmat
    if int(data["P"]):
        rates = rates + np.asarray(theta["Amat"], float) @ np.asarray(data["zmat"], float).reshape(-1, n)
    return np.asarray(rates + np.asarray(theta["sigma_r"], float)[:, None] * br, float)


class _Scores:
    """The observation model of pd_v2 for one data block and one parameter set."""

    def __init__(self, data: Mapping[str, Any], theta: Mapping[str, Any]) -> None:
        self.lower = np.asarray(data["Lk"], float)
        self.upper = np.asarray(data["Uk"], float)
        self.censored = np.asarray(data["censored"], int)
        self.state_dependent = int(data["state_dependent_sigma"])
        self.ledd_on = int(data["ledd_in_mu_U"])
        self.xbar = np.asarray(data["sigma_xbar"], float)
        self.a = np.asarray(theta["a"], float)
        self.b = np.asarray(theta["b"], float)
        self.sigma = np.asarray(theta["sigma_obs"], float)
        self.kappa = np.asarray(theta["kappa"], float)
        self.lam = float(theta["lambda_ledd"])

    def mean_slope_sd(self, k: int, s_k: NDArray[np.float64], ledd: float) -> tuple[Any, Any, Any]:
        lin = self.a[k] + self.b[k] * s_k + (self.lam * ledd if self.ledd_on and k == 0 else 0.0)
        hl = expit(lin)
        width = self.upper[k] - self.lower[k]
        slope = width * hl * (1.0 - hl) * self.b[k]
        if k == 1:
            mu, slope = self.lower[k] + width * (1.0 - hl), -slope
        else:
            mu = self.lower[k] + width * hl
        sd = self.sigma[k] * np.ones_like(s_k)
        if self.state_dependent:
            sd = sd * np.exp(self.kappa[k] * (expit(s_k) - self.xbar[k]))
        return mu, slope, sd

    def log_density(self, k: int, y: float, mu: Any, sd: Any) -> NDArray[np.float64]:
        from symphony_dt.evaluate.lfo import predictive_log_density

        mu_arr = np.atleast_1d(np.asarray(mu, float))[:, None]
        sd_arr = np.atleast_1d(np.asarray(sd, float))[:, None]
        out = predictive_log_density(y, mu_arr, sd_arr, self.lower[k], self.upper[k], self.censored[k])
        return np.asarray(out[:, 0], float)


def _participant_slices(data: Mapping[str, Any], i: int) -> tuple[NDArray[np.float64], range]:
    K = int(data["K"][i])
    start = int(data["step_start"][i])
    obs = range(int(data["obs_start"][i]), int(data["obs_start"][i]) + int(data["obs_count"][i]))
    return np.asarray(data["h"], float)[start : start + K], obs


@validation("EXPERIMENTAL")
def pd_kf_log_likelihood(
    data: Mapping[str, Any], theta: Mapping[str, Any], s0: ArrayLike, b_raw: ArrayLike
) -> NDArray[np.float64]:
    """Return the pd_kf approximate marginal log likelihood of each participant.

    This mirrors pd_kf's Stan program. The filter starts at s0 with zero variance, predicts over each
    grid step with `marginal_step_moments`, and takes each score in node order. A score adds the
    pd_v2 endpoint density at the linearised predictive mean, with variance H^2 P_kk + sigma_k^2,
    and then updates the state by the Kalman gain. With sigma_xi zero it equals the pd_v2
    likelihood given the innovations.

    Args:
        data: A pd_v2 data block, from `build_stan_data` or the simulator.
        theta: Global parameters, as from `draw_prior`.
        s0: Start states, shape (3, N).
        b_raw: Standardised rate deviations, shape (3, N).

    Returns:
        One log likelihood per participant, shape (N,).

    Validation: EXPERIMENTAL.
    """
    n = int(data["N"])
    start_states = np.asarray(s0, float)
    if start_states.shape != (3, n):
        raise ValueError("s0 must have shape (3, N)")
    rates = participant_rates(data, theta, b_raw)
    Cm = coupling_matrix(theta)
    sigma_xi = np.asarray(theta["sigma_xi"], float)
    scores = _Scores(data, theta)
    node_of = np.asarray(data["obs_node"], int)
    k_of = np.asarray(data["obs_k"], int) - 1
    y = np.asarray(data["y"], float)
    ledd = np.asarray(data["obs_ledd"], float)
    out = np.zeros(n)
    for i in range(n):
        steps, obs = _participant_slices(data, i)
        nodes = node_of[list(obs)]
        if np.any(np.diff(nodes) < 0) or np.any(nodes > steps.size + 1):
            raise ValueError(f"scores of participant {i + 1} must be sorted by node and within the grid")
        m = start_states[:, i].copy()
        P = np.zeros((3, 3))
        lp = 0.0
        for node in range(1, steps.size + 2):
            if node > 1:
                m, P = marginal_step_moments(m, P, float(steps[node - 2]), rates[:, i], Cm, sigma_xi)
            for idx in obs:
                if node_of[idx] != node:
                    continue
                k = int(k_of[idx])
                mu, slope, sd = scores.mean_slope_sd(k, np.array([m[k]]), float(ledd[idx]))
                S = float(slope[0] ** 2 * P[k, k] + sd[0] ** 2)
                lp += float(scores.log_density(k, float(y[idx]), mu, np.sqrt(S))[0])
                gain = P[:, k] * (float(slope[0]) / S)
                m = m + gain * (y[idx] - float(mu[0]))
                P = P - np.outer(gain, float(slope[0]) * P[k, :])
                P = 0.5 * (P + P.T)
        out[i] = lp
    return out


@validation("TESTED")
def conditional_log_likelihood(
    data: Mapping[str, Any], theta: Mapping[str, Any], s0: ArrayLike, b_raw: ArrayLike, eps: ArrayLike
) -> NDArray[np.float64]:
    """Return the pd_v2 log likelihood of each participant given the innovations.

    This is the likelihood in pd_v2's Stan program, for one or many draws of the innovations.

    Args:
        data: A pd_v2 data block.
        theta: Global parameters, as from `draw_prior`.
        s0: Start states, shape (3, N).
        b_raw: Standardised rate deviations, shape (3, N).
        eps: Innovations, shape (3, n_steps), or (D, 3, n_steps) for D draws.

    Returns:
        Shape (N,) for one draw of eps, or (D, N) for D draws.

    Validation: TESTED.
    """
    n = int(data["N"])
    n_steps = int(data["n_steps"])
    e = np.asarray(eps, float)
    single = e.ndim == 2
    E = e[None] if single else e
    if E.shape[1:] != (3, n_steps):
        raise ValueError("eps must have shape (3, n_steps) or (D, 3, n_steps)")
    start_states = np.asarray(s0, float)
    if start_states.shape != (3, n):
        raise ValueError("s0 must have shape (3, N)")
    rates = participant_rates(data, theta, b_raw)
    Cm = coupling_matrix(theta)
    sigma_xi = np.asarray(theta["sigma_xi"], float)
    scores = _Scores(data, theta)
    node_of = np.asarray(data["obs_node"], int)
    k_of = np.asarray(data["obs_k"], int) - 1
    y = np.asarray(data["y"], float)
    ledd = np.asarray(data["obs_ledd"], float)
    draws = E.shape[0]
    out = np.zeros((draws, n))
    for i in range(n):
        steps, obs = _participant_slices(data, i)
        start = int(data["step_start"][i])
        s = np.tile(start_states[:, i], (draws, 1))
        path = [s.copy()]
        for kk, dt in enumerate(steps):
            drive = np.logaddexp(0.0, rates[:, i] + expit(s) @ Cm.T)
            xi = np.exp(-0.5 * dt * sigma_xi**2 + np.sqrt(dt) * sigma_xi * E[:, :, start + kk])
            s = s + dt * drive * xi
            path.append(s.copy())
        for idx in obs:
            k = int(k_of[idx])
            s_k = path[int(node_of[idx]) - 1][:, k]
            mu, _, sd = scores.mean_slope_sd(k, s_k, float(ledd[idx]))
            out[:, i] += scores.log_density(k, float(y[idx]), mu, sd)
    return out[0] if single else out


@validation("TESTED")
def monte_carlo_log_likelihood(
    data: Mapping[str, Any],
    theta: Mapping[str, Any],
    s0: ArrayLike,
    b_raw: ArrayLike,
    rng: np.random.Generator,
    n_draws: int = 4000,
    chunk: int = 1000,
) -> NDArray[np.float64]:
    """Return a Monte Carlo estimate of the exact marginal log likelihood of each participant.

    The innovations are drawn from their standard normal prior. The log of the mean of the
    conditional likelihood is then taken per participant. The mean is unbiased for the exact
    marginal likelihood, so its log is a consistent reference for the EKF approximation.

    Args:
        data: A pd_v2 data block.
        theta: Global parameters.
        s0: Start states, shape (3, N).
        b_raw: Standardised rate deviations, shape (3, N).
        rng: Random generator.
        n_draws: Number of innovation draws.
        chunk: Draws held in memory at once.

    Returns:
        One estimate per participant, shape (N,).

    Validation: TESTED.
    """
    if n_draws < 1 or chunk < 1:
        raise ValueError("n_draws and chunk must be positive")
    n_steps = int(data["n_steps"])
    parts = []
    left = n_draws
    while left:
        size = min(chunk, left)
        eps = rng.normal(size=(size, 3, n_steps))
        parts.append(conditional_log_likelihood(data, theta, s0, b_raw, eps))
        left -= size
    lp = np.vstack(parts)
    return np.asarray(logsumexp(lp, axis=0) - np.log(n_draws), float)
