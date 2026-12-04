# Model card: pd_grm

**Status: EXPERIMENTAL.** pd_grm is a research model registered beside pd_v2. It has been checked on
synthetic data only. It has not been fitted to, or validated on, any clinical cohort. pd_v2 remains the
model of record and is unchanged.

## Intended use

Research on reading MDS-UPDRS Part III item by item rather than as a sum score. Scope is associational. The
model makes no causal, treatment or deployment claim.

## Model

The latent process is the pd_v2 process: three monotone latent severities (motor, cognitive and autonomic)
with coupled drift and log-normal innovations of mean one.

At a motor visit the trait is eta = a_1 + b_1 s_1, plus the LEDD term when it is switched on. Each item j is
scored 0 to n_cat - 1 (0 to 4 for MDS-UPDRS Part III) under the graded response model of Samejima (1969):

    P(Y_j >= c | eta) = inv_logit(alpha_j (eta - beta_jc)),   c = 1 to n_cat - 1.

Floors and ceilings carry mass by construction. Only the items that were scored enter the likelihood, so a
partly completed form still counts.

The item parameters are anchored so that a_1 and b_1 stay identified. log alpha_j and the item locations
delta_j each sum to zero over items. Item j has thresholds delta_j + d_j, where d_j rises by positive gaps and
is centred to mean zero.

MoCA and SCOPA-AUT keep the pd_bb model: a beta-binomial sum score with a transient MoCA practice term.
phi has two entries, MoCA then SCOPA-AUT.

## Priors

The dynamic, link and pd_bb priors are unchanged. pd_grm adds:

| parameter | prior |
|---|---|
| delta | normal(0, 1), summing to zero |
| log_alpha | normal(0, 0.5), summing to zero |
| beta_gap | lognormal(0, 0.5) per gap |

## Checks so far

The Python category probabilities, item information and sum score distribution are checked against known
answers. The Stan program compiles and fits small synthetic cohorts, with and without blank items. A small
simulation-based calibration smoke run exercises the whole loop. A full-size calibration has not been run.

## Known limits

- **Motor items only.** MoCA and SCOPA-AUT are still read as sum scores.
- **Items are independent given the trait.** Side and limb items of one question may share more than the trait
  explains. A testlet or bifactor term would address that.
- **One motor dimension.** Tremor and axial signs are known to move apart, and one trait cannot show that.
- **Item parameters do not change over time** or with medication state.
- **The motor intercept mixes slowly.** In short synthetic runs a_1 reached a lower effective sample size than
  the item parameters. Longer chains or a reparametrisation may be needed.
- **No forecast or conditional program yet.** Only the population model is registered.
- **The dataset layer has no item columns yet.** Item tables attach to a pd_bb data block.

## Credit

The graded response model is due to Samejima (1969). The sum score recursion is that of Lord and Wingersky
(1984). Item response analyses of the MDS-UPDRS motor items were reported by Gottipati and colleagues (2017),
among others.
