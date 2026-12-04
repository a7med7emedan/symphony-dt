# Models

`get_model("pd_v2")` returns the registered model after checking the sha256 of its Stan programs.

| program | role | label |
|---|---|---|
| `model.stan` | the population model of record, byte-identical to the study | VALIDATED |
| `forecast_gq.stan` | standalone generated quantities: `y_rep_c`, `y_rep_p`, `mu_c` | TESTED |
| `conditional.stan` | one participant conditioned on fixed global parameters | EXPERIMENTAL use |

`ModelConfig.primary()` sets the study's primary arm: A01 off, A02 on, A03 on for MoCA only.
`ModelConfig.a01_sensitivity()` sets the pre-declared sensitivity arm.

New models register beside pd_v2 with `register_model(ModelSpec(...))`, each with its own digests. pd_v2 can never
be replaced. Read its assumptions and known limits on the [model card](../model-card.md).

## pd_bb: a discrete observation model (EXPERIMENTAL)

pd_v2 reads each score as a bounded Gaussian. Yet MDS-UPDRS Part III, MoCA and SCOPA-AUT are integer sum scores.
pd_bb keeps the pd_v2 latent process and swaps the observation model. It is registered beside pd_v2 under its own
name and digest, and pd_v2 is unchanged.

Each score y on L to U is read as L plus a beta-binomial count on n = U - L trials. The mean share p comes from
the pd_v2 link, and a precision phi per endpoint sets the spread. The mean is L + n p and the variance is
n p (1 - p) (phi + n) / (phi + 1). Every integer on the scale has positive mass, so floors and ceilings need no
truncation or censoring switch.

MoCA also carries a transient practice term. On the logit scale of p it adds gamma_practice times a weight w. The
weight is zero at a participant's first MoCA and exp(-gap / tau) at a later one. Here gap is the time in years
since the previous MoCA, and tau is 1 year by default. The term moves the recorded score only; the latent
transition never sees it.

```python
from symphony_dt.data import discrete_stan_data, simulate_discrete_cohort
from symphony_dt.fit import fit

cohort = simulate_discrete_cohort(40, seed=1)  # integer scores from the pd_bb prior
result = fit(cohort.stan_data, model="pd_bb", chains=4)
print(result.draws("gamma_practice").mean())

block = discrete_stan_data(stan_data, practice_tau_years=1.0)  # from build_stan_data
```

`discrete_stan_data` converts a pd_v2 data block. It raises on a score that is not a whole number, unless
`round_scores=True`, which rounds and records the count in the audit. `practice_weights` computes w from any data
block, and `beta_binomial_moments` gives the mean and variance used above.

`pd_bb_prior_design` is the simulation-based calibration design for pd_bb. A smoke run with
`require_gates=False` checks the machinery on a few replicates. It is not a calibration result. A full-size run has
not been done.

Beta-binomial models for bounded health scores were described by Arostegui, Nunez-Anton and Quintana (2007).
Practice effects under serial cognitive testing are reviewed by Goldberg and colleagues (2015). Read the
assumptions and limits on the model card with `model_card("pd_bb")`.

## pd_jm: a joint model of scores, dropout and death (EXPERIMENTAL)

People who progress faster may leave a study sooner, through dropout or death. A model that ignores this treats the
remaining scores as if loss to follow-up were unrelated to disease. pd_jm keeps the pd_v2 latent process and
observation model and adds two competing exit causes. It is registered beside pd_v2 under its own name and digest.

With x = inv_logit(s), the hazard per year of dropout (e = 1) and of death (e = 2) is
exp(alpha0_e + alpha_e . x). Each alpha_e has one entry per domain, the change in the log hazard across that
domain's whole range. The hazard is held at its value at the start of each grid step. Each participant's grid runs
to the end of follow-up, which may lie after the last visit. `exit_status` is 0 for no exit, 1 for dropout and 2 for
death. The likelihood adds minus the cumulative hazard and, at an exit, the log hazard of its cause.

```python
from symphony_dt.data import exit_summary, joint_stan_data, simulate_joint_cohort
from symphony_dt.fit import fit

cohort = simulate_joint_cohort(60, seed=1)  # scores with informative exits from the pd_jm prior
print(exit_summary(cohort.stan_data.data))
result = fit(cohort.stan_data, model="pd_jm", chains=4)
print(result.draws("alpha.1.1").mean())  # motor association of the dropout hazard

block = joint_stan_data(stan_data, exit_status, exit_gap_days)  # from build_stan_data
```

The simulator draws each exit time exactly under the piecewise constant hazard. Later visits after an exit are never
seen. `joint_stan_data` adds exits to a pd_v2 data block. It appends the gap from the last visit to the end of
follow-up as extra grid steps. Setting `exit_in_likelihood=0` drops the exit terms, which gives the pd_v2 likelihood
on the same grid for comparison.

`exit_hazards`, `exit_log_likelihood` and `cumulative_incidence` give the same quantities in Python. The tests check
the simulator against the competing risks incidence, lambda_e / Lambda times (1 - exp(-Lambda t)), for constant
hazards.

`pd_jm_prior_design` is the simulation-based calibration design for pd_jm. A smoke run with `require_gates=False`
checks the machinery on a few replicates. It is not a calibration result. A full-size run has not been done.

The shared latent structure follows joint models of longitudinal and time-to-event data. Henderson, Diggle and
Dobson (2000) and Rizopoulos (2012) set these out. Competing risks use cause-specific hazards, as described by Putter,
Fiocco and Geskus (2007). Read the assumptions and limits on the model card with `model_card("pd_jm")`.

## pd_kf: pd_v2 with the innovations integrated out (EXPERIMENTAL)

pd_v2 samples three innovations per grid step, so the number of parameters grows with follow-up. pd_kf keeps the
pd_v2 latent process, priors, observation model and data block. It integrates the innovations out per participant
with an extended Kalman filter. The start states and rate deviations are still sampled. The model is registered
beside pd_v2 under its own name and digest, and any pd_v2 data block can be passed to it.

Over each grid step the filter moves the state mean by the pd_v2 drift and its covariance by the linearised map.
It adds the exact variance of one pd_v2 step from a known state. Each score is read at the predictive mean with
the pd_v2 truncated or censored density, widened by the state uncertainty. The state is then updated by the Kalman
gain. With no process noise the filter is exact and equals the pd_v2 likelihood.

```python
from symphony_dt.calibration import marginal_comparison
from symphony_dt.data import simulate_cohort
from symphony_dt.fit import fit

cohort = simulate_cohort(60, seed=1)  # simulated with the exact pd_v2 process
result = fit(cohort.stan_data, model="pd_kf", chains=4)

comparison = marginal_comparison(cohort.stan_data, cohort.truth(), chains=4)
print(comparison.to_markdown())  # dimension, wall time, ESS per second, R-hat, coverage
```

`marginal_comparison` fits pd_v2 and pd_kf to one cohort. It reports the sampled dimension, sampling time and the
lowest bulk ESS of the globals per second. It also gives the worst R-hat, the divergences and the share of true
globals inside their 90 percent intervals. One cohort gives a rough view only. `pd_kf_prior_design` simulates with
the exact pd_v2 process and fits pd_kf. Its rank uniformity then tests the approximation as well as the sampler. A
full-size run has not been done.

`pd_kf_log_likelihood` computes the same marginal likelihood in Python. `conditional_log_likelihood` is the pd_v2
likelihood given the innovations, and `monte_carlo_log_likelihood` averages it over innovations drawn from their
prior. The tests use that average as the reference for the filter. They also check `kalman_log_likelihood`
against the exact joint Gaussian of a linear model, and `marginal_step_moments` against simulated steps.

The filter follows the extended Kalman filter as set out by Särkkä (2013). Integrating latent increments out to
sample fewer parameters is a common device, and its use here is not claimed as new. The approximation error grows
with the process noise and the step length. Read the assumptions and limits on the model card with
`model_card("pd_kf")`.

## Building a model from a design (TESTED)

A design file names the latent domains, the instruments that read them and the coupling between domains.
`build_model` turns it into a Stan program of the pd_v2 family. It writes the program, the design and a model card,
takes the sha256 of the program and registers the model under the design's name. The builder is TESTED. Every model
it builds is EXPERIMENTAL, since a generated program carries no validation of its own.

```yaml
name: two_domain
domains:
  - {name: motor, code: M}
  - {name: cognitive, code: C}
instruments:
  - {name: updrs3, domain: M, direction: increasing}
  - {name: moca, domain: C, direction: decreasing}
  - {name: scopa_aut, domain: M, direction: increasing}
coupling: [MM, CM]   # affected domain, then driving domain
n_covariates: 3
medication: updrs3
```

```python
from symphony_dt.data import simulate_cohort
from symphony_dt.fit import fit
from symphony_dt.models import build_model, load_design, model_card

spec = build_model(load_design("two_domain.yaml"), "my_models")
print(model_card("two_domain"))  # structure, priors, design digest and program sha256

cohort = simulate_cohort(60, seed=1)  # three instruments and three covariate rows, as the design needs
result = fit(cohort.stan_data, model="two_domain", inits="random")
```

Each coupling entry gives one free parameter. "CM" lets the motor state drive the cognitive rate and becomes `c_CM`.
Every entry not listed is a structural zero. An instrument with direction "decreasing" falls as severity rises, as
MoCA does. `medication` names the instrument whose observation mean takes the medication term, or is left out. The
optional `priors` field overrides single prior scales; `DEFAULT_PRIORS` lists them with the pd_v2 values.

The latent process, priors and observation densities are those of pd_v2. The data block keeps the pd_v2 names, so
the package's data blocks fit any design with three instruments and three covariate rows. Other sizes need a data
block built to match. The default prior initial values of `fit` assume the pd_v2 shapes, so pass `inits="random"`.

The design of pd_v2 ships as `DESIGNS / "pd_v2.yaml"` and loads with `pd_v2_design()`. Its program declares the
same data and parameters with the same priors as the frozen file. Under every observation switch, Stan gives both
the same log density and gradient. Listing the domains in another order gives the same model with permuted rows,
which the tests also check. pd_v2 itself is never rebuilt or replaced.

A built model fits only what its design allows. That a design fits the data does not show that its coupling is
real or that its parameters are identified. Check contraction with `identifiability_report` before reading them.
Only the population program is generated; no forecast or conditional program comes with it.

## pd_grm: item-level motor scores (EXPERIMENTAL)

MDS-UPDRS Part III is a sum of 33 item scores, each from 0 (normal) to 4 (severe). pd_grm keeps the pd_v2 latent
process and reads the motor examination item by item. It is registered beside pd_v2 under its own name and digest,
and pd_v2 is unchanged.

At a motor visit the trait is eta = a_1 + b_1 s_1, plus the LEDD term when it is switched on. Item j has a
discrimination alpha_j and increasing thresholds beta_j1 to beta_j4. Under the graded response model of Samejima
(1969), the chance of a score of c or more is inv_logit(alpha_j (eta - beta_jc)). Floors and ceilings carry mass by
construction. Only the items that were scored enter the likelihood, so a partly completed form still counts.

The item parameters are anchored so that a_1 and b_1 stay identified. log alpha and the item locations each sum to
zero over items. Item j has thresholds equal to its location plus a centred ladder of positive gaps. MoCA and
SCOPA-AUT keep the pd_bb beta-binomial likelihood and its practice term, so `phi` has two entries.

```python
from symphony_dt.data import (
    grm_category_probabilities,
    grm_item_parameters,
    grm_sum_score_pmf,
    item_stan_data,
    simulate_item_cohort,
)
from symphony_dt.fit import fit

cohort = simulate_item_cohort(40, seed=1, share_missing=0.1)  # 33 items, one in ten left blank
result = fit(cohort.stan_data, model="pd_grm", chains=4)
print(cohort.item_table().head())  # participant, observation row, grid node, item and score

alpha, thresholds = grm_item_parameters(cohort.theta["delta"], cohort.theta["log_alpha"], cohort.theta["beta_gap"])
probs = grm_category_probabilities(-1.0, alpha, thresholds)  # items by categories
pmf = grm_sum_score_pmf(-1.0, alpha, thresholds)  # sum score distribution, 0 to 132

items = cohort.item_table()[["obs", "item", "score"]]
block = item_stan_data(discrete_block, items)  # discrete_block from discrete_stan_data
```

`item_stan_data` attaches an item table to a pd_bb data block. Each row names the motor observation row, the item
number and its score. Items left blank are absent, and every motor row needs at least one scored item.
`grm_item_information` gives the Fisher information of each item about the trait. `grm_sum_score_pmf` gives the
sum score distribution by the recursion of Lord and Wingersky (1984).

`pd_grm_prior_design` is the simulation-based calibration design for pd_grm. A smoke run with
`require_gates=False` checks the machinery on a few replicates. It is not a calibration result.

The graded response model is due to Samejima (1969). Item response analyses of the MDS-UPDRS motor items were
reported by Gottipati and colleagues (2017), among others. Read the assumptions and limits on the model card with
`model_card("pd_grm")`.
