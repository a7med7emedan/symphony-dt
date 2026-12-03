# Model card: pd_kf

**Status: EXPERIMENTAL.** pd_kf is a research model registered beside pd_v2. It has been checked on
synthetic data only. It has not been fitted to, or validated on, any clinical cohort. pd_v2 remains the
model of record and is unchanged.

## Intended use

Research on faster inference for the pd_v2 model at cohort scale. Scope is associational. pd_kf
describes the same progression model as pd_v2 and makes no causal, treatment or deployment claim.

## Model

The latent process, priors, observation model and data block are those of pd_v2. Any pd_v2 data block
can be passed to pd_kf unchanged.

pd_v2 samples three innovations per grid step, so its dimension grows with follow-up. pd_kf integrates
them out per participant with an extended Kalman filter on the latent state s. The start state s0 and the
rate deviations b_raw stay explicit parameters, so the filter starts each participant with zero variance.

Over a step of length h, from mean m and covariance P, with x = inv_logit(m):

    m'   = m + h * softplus(r + C x)
    F    = I + h * diag(inv_logit(r + C x)) * C * diag(x (1 - x))
    Q_jj = (h * softplus(r_j + C[j] . x))^2 * (exp(h * sigma_xi_j^2) - 1)
    P'   = F P F' + Q

The mean and Q match the exact first two moments of one pd_v2 step from a known state. Each score is read
at the linearised predictive mean, with variance H^2 P_kk + sigma_k^2. The pd_v2 truncated or censored
density is then applied on that predictive scale. The state is updated by the Kalman gain. Scores at one
node are taken one at a time, in data order.

With sigma_xi = 0 the filter is exact and the likelihood equals pd_v2's.

## Priors

The pd_v2 priors, unchanged. pd_kf has no eps block.

## Checks so far

- The Python filter equals the exact linear Gaussian likelihood on a known model.
- One prediction step from a known state matches the exact pd_v2 moments.
- With no process noise, the pd_kf likelihood equals the pd_v2 likelihood.
- Against a Monte Carlo estimate of the exact marginal likelihood, the per-participant error was below 0.05
  at sigma_xi = 0.15 and below 0.25 at sigma_xi = 0.4, on small synthetic cohorts.
- The Stan program matches the Python filter to rounding error.
- It compiles and fits small synthetic cohorts, and a three-replicate SBC smoke run completes.

A full-size calibration has not been run. `marginal_comparison` gives a first view of speed and coverage on
one cohort, which is not a calibration result.

## Known limits

- **An approximation.** The filter is Gaussian and linearised. Its error grows with sigma_xi and step length.
- **Monotonicity is not exact.** pd_v2 increments are non-negative. The Gaussian predictive puts a little mass
  on decreasing paths, small while the process noise is small.
- **Boundary scores.** Truncation and censoring enter the score density, not the state update. The update
  treats a boundary score as a plain Gaussian reading.
- **Population model only.** No forecast or conditional program is registered.
- **Participant parameters remain.** s0 and b_raw are still sampled, six per participant.

## Credit

The extended Kalman filter follows the standard treatment, for example in Särkkä (2013), Bayesian Filtering
and Smoothing. Integrating state increments out of a hierarchical model to sample fewer parameters is a
common device; this card makes no claim that the approach is new.
