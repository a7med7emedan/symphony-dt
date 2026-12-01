# Model card: pd_bb

**Status: EXPERIMENTAL.** pd_bb is a research model registered beside pd_v2. It has been checked on
synthetic data only. It has not been fitted to, or validated on, any clinical cohort. pd_v2 remains the
model of record and is unchanged.

## Intended use

Research on how the observation model affects fits and forecasts of Parkinson's disease scores. Scope is
associational. The model makes no causal, treatment or deployment claim.

## Model

The latent process is the pd_v2 process: three monotone latent severities (motor, cognitive and autonomic)
with coupled drift and log-normal innovations of mean one.

Each endpoint is read as an integer sum score y on L to U. With n = U - L,

    y - L ~ beta_binomial(n, p phi_k, (1 - p) phi_k),

so the mean is L + n p and phi_k sets the extra spread above a binomial count. Every integer on the scale has
positive mass, the floor and the ceiling included. No truncation or censoring switch is needed.

- UPDRS-III and SCOPA-AUT: p = inv_logit(a_k + b_k s_k). LEDD can enter the UPDRS-III term, as in pd_v2.
- MoCA: logit(p) = -(a_2 + b_2 s_2) + gamma_practice w. The practice weight w is zero at a participant's first
  MoCA and exp(-gap / tau) at a later one, with gap the years since the previous MoCA. tau is 1 year by default
  and is set in the data.

The practice term changes the recorded score only. It does not enter the latent transition.

## Priors

The dynamic and link priors are those of pd_v2. pd_bb drops sigma_obs and kappa and adds:

| parameter | prior |
|---|---|
| phi | lognormal(3, 1) per endpoint |
| gamma_practice | normal(0, 0.5) |
| lambda_ledd | normal(0, 0.5) |

## Checks so far

The Stan program compiles and fits small synthetic cohorts. A small simulation-based calibration smoke run
exercises the whole loop. A full-size calibration has not been run.

## Known limits

- **Sum scores only.** Items are not modelled, so a partly completed form cannot be used.
- **One practice decay time.** tau is fixed rather than estimated, and the gain does not grow with repeated
  testing.
- **No forecast or conditional program yet.** Only the population model is registered.
- **Informative dropout** is not modelled.

## Credit

Beta-binomial models for bounded health scores were described by Arostegui, Nunez-Anton and Quintana (2007).
Practice effects under serial cognitive testing are reviewed by Goldberg and colleagues (2015).
