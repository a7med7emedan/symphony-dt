# Model card: pd_jm

**Status: EXPERIMENTAL.** pd_jm is a research model registered beside pd_v2. It has been checked on
synthetic data only. It has not been fitted to, or validated on, any clinical cohort. pd_v2 remains the
model of record and is unchanged.

## Intended use

Research on how informative loss to follow-up affects fits and forecasts of Parkinson's disease scores. Scope is
associational. The hazards describe who leaves the study and when, given the latent state. They make no causal,
treatment or deployment claim.

## Model

The latent process and the observation model are those of pd_v2, with the same switches for censoring,
state-dependent noise and LEDD.

Two competing exit causes are added, dropout (e = 1) and death (e = 2). With x = inv_logit(s), the hazard per year
of cause e is

    lambda_e(t) = exp(alpha0_e + alpha_e . x(t)).

Each alpha_e has one entry per domain. As x lies in 0 to 1, an entry is the change in the log hazard across the
whole range of that domain. The hazard is held at its value at the start of each step of the grid. Each
participant's grid runs from the first visit to the end of follow-up, which may lie after the last visit.
`exit_status` is 0 when follow-up ended without an exit, 1 for dropout and 2 for death. The likelihood adds minus
the cumulative hazard of both causes over the grid, and the log hazard of the exit cause at the start of the last
step.

The latent state that drives the scores also drives the hazards. Dropout then enters the likelihood, rather than
being assumed to be missing at random. The switch `exit_in_likelihood = 0` drops the exit terms and gives the pd_v2
likelihood on the same grid.

## Priors

The pd_v2 priors are kept. pd_jm adds:

| parameter | prior |
|---|---|
| alpha0 (dropout) | normal(-3, 1), near 5 percent a year |
| alpha0 (death) | normal(-4, 1), near 2 percent a year |
| alpha | normal(0, 1) per cause and domain |

## Checks so far

The Stan program compiles and fits small synthetic cohorts. The simulator draws exits exactly under the
piecewise constant hazard, and matches the competing risks cumulative incidence in tests. A small
simulation-based calibration smoke run exercises the whole loop. A full-size calibration has not been run.

## Known limits

- **Hazards held over each step.** The hazard changes at grid nodes only. Steps are at most half a year by default.
- **Two causes only.** Clinical milestones such as falls or dementia are not modelled.
- **No forecast or conditional program yet.** Only the population model is registered.
- **Shared state only.** The hazards depend on the current latent state, not on its slope or history.
- **Weak identification.** Small cohorts have few exits, so alpha may stay close to its prior.

## Credit

The shared latent structure follows joint models of longitudinal and time-to-event data, as set out by Henderson,
Diggle and Dobson (2000) and by Rizopoulos (2012). Competing risks follow the cause-specific hazard approach
described by Putter, Fiocco and Geskus (2007).
