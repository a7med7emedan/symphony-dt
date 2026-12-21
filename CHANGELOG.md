# Changelog

All notable changes are recorded here. The project follows semantic versioning.

## [Unreleased]

### Fixed

- `read_table` reads SAS XPORT (`.xpt`) files with pandas 2. It asked pandas to infer their encoding, which pandas 2
  rejects for XPORT; it now uses ISO-8859-1, as pandas 3 does for "infer".
- The declared minimum of typer is 0.16. Older typer cannot read the command line's optional options, or fails
  on `--help` with click 8.2 and later.
- The development history page links the quantile recalibration entry to its guide.

### Changed

- CI runs the fast suite with every direct dependency at its declared minimum, on Python 3.11.
- The slow suite runs every slow test, not only `tests/test_slow.py`, so the pd_bb, pd_grm, pd_jm and pd_kf fits are
  checked in CI. It runs daily, and on pull requests that touch fitting, the models, the dependencies or the version,
  so a release is checked before it is tagged.

## [2.3.2] - 2026-12-20

A fix for cmdstanpy 2.0, which broke every new fit. No model, forecast or score changes; pd_v2 is unchanged.

### Fixed

- `fit` and `FitResult.to_inference_data` work with cmdstanpy 2.0, released on 2026-12-15, as well as cmdstanpy 1.x.
  cmdstanpy 2.0 removed the `runset` attribute that `fit` read after sampling, so every new fit failed. Loading a fit
  now also finds the CmdStan config JSON of each chain, which cmdstanpy 2.0 requires.

## [2.3.1] - 2026-12-20

Python 3.14 support, and a typing fix so the strict type check passes with current tools. No change to any model,
forecast or score; pd_v2 is unchanged.

### Added

- Python 3.14 support: the CI test matrix runs the fast suite on 3.14 on Linux and macOS, and the package declares it.

### Fixed

- `mypy --strict` passes again with the current mypy and pandas-stubs. Report lines in the scoring module, the table
  readers and `dt_years_from_days` are typed explicitly; their outputs are unchanged.

## [2.3.0] - 2026-12-05

New model forms, deeper model checking, transport to external cohorts and governance aids. Four EXPERIMENTAL models
join pd_v2, which is unchanged, and a builder generates further models from a design file.

### Added

- `decision_curve`, `net_benefit` and `plot_decision_curve`: net benefit of the event forecasts across
  threshold probabilities, with participant-cluster bootstrap intervals (TESTED).
- `leave_future_out`, `predictive_log_density`, `observation_draws`, `anchor_draws`, `AnchorDraws` and
  `LFOScores`: exact leave-future-out log predictive density over several anchors, under the model's truncated or
  censored density, per target and per participant block (TESTED).
- `psis`, `fit_generalized_pareto`, `pareto_k_threshold`, `relative_efficiency`, `psis_loo`, `fit_log_likelihood`,
  `stacking_weights`, `pseudo_bma_weights` and `loo_compare`: Pareto smoothed importance sampling with k diagnostics,
  PSIS-LOO per observation or per participant, and stacking of model arms (TESTED).
- `powerscale_sensitivity`, `powerscale_moments`, `powerscale_log_weights`, `cjs_distance`, `pd_v2_log_prior`,
  `pd_v2_global_columns`, `pd_v2_powerscale_sensitivity` and `PowerScaleSensitivity`: prior and likelihood
  sensitivity by power scaling, with the pd_v2 log prior computed in Python from its declared priors (TESTED).
- `identifiability_report`, `pd_v2_prior_draws`, `posterior_contraction`, `posterior_z_score` and
  `plot_identifiability`: prior to posterior contraction and z-scores per global parameter (TESTED).
- `fit_to_inference_data` and `forecast_to_inference_data`: fits and forecasts as ArviZ InferenceData, with
  posterior, sample statistics, observed data, posterior predictive and log likelihood groups (TESTED).
- `covariate_shift`, `participant_features`, `standardised_differences`, `domain_classifier_auc`,
  `CovariateShiftReport`, `DomainClassifierResult` and `plot_covariate_shift`: covariate-shift diagnostics between a
  development and an external cohort, in aggregates only (TESTED).
- `probast_items`, `probast_appraisal`, `ProbastAppraisal`, `PROBAST_CITATION` and `PROBAST_AI_CITATION`: a
  PROBAST+AI appraisal helper with paraphrased signalling prompts, domain and overall judgements, recorded
  overrides and applicability concerns (TESTED).
- `ParticipantTwin.plan_visits`, `plan_visits`, `VisitPlan` and `plot_visit_plan`: candidate visits ranked by the
  expected reduction in forecast variance over several endpoints per unit of a supplied visit and assessment cost
  (EXPERIMENTAL).
- `credibility_plan`, `model_risk`, `CredibilityPlan`, `CredibilityFactor`, `CredibilityEvidence`,
  `MODEL_RISK_MATRIX`, `RISK_LEVELS`, `CREDIBILITY_CITATIONS` and `CREDIBILITY_DISCLAIMER`: a model credibility plan
  in the style of ASME V&V 40, with goals scaled to model risk and evidence filled from run manifests (TESTED).
- `benchmark_scenario`, `BenchmarkScenario`, `benchmark_targets`, `score_predictions`, `twin_predictions`,
  `PREDICTION_COLUMNS` and `run_benchmark(population="estimated")`: the benchmark scores external methods' forecast
  draws on the twin's targets and baselines, and can run the twin on a fitted population. `benchmark_targets` and
  `score_predictions` are TESTED; the scenario and twin helpers and `run_benchmark` stay EXPERIMENTAL. Scenario
  seeds now follow each scenario's place in `SCENARIOS`, so a run on a subset of scenarios can draw a different cohort.
- `recalibrate_quantiles`, `split_participants`, `RecalibrationMap`, `RecalibrationResult` and
  `plot_recalibration`: quantile recalibration of forecasts on an external cohort, fitted on a calibration subset of
  participants and scored on a separate evaluation subset, with coverage and CRPS before and after (TESTED).
- `delta_adjustment`, `DeltaAdjustment`, `WORSE_DIRECTION`, `DEFAULT_DELTAS`, `DELTA_SUMMARIES` and
  `plot_delta_adjustment`: sensitivity of cohort summaries to data missing not at random, by delta adjustment of
  imputed outcomes, with tipping points (TESTED).
- `prognostic_scores`, `prognostic_trial`, `simulate_prognostic_trial`, `PrognosticTrial` and
  `plot_prognostic_trial`: prognostic scores per participant from baseline data only, and their use for covariate
  adjustment in a simulated randomised trial, with variance ratios against 1 minus rho squared (TESTED).
- The `pd_bb` model, registered beside pd_v2 with its own digest and card: pd_v2 latent dynamics, a beta-binomial
  likelihood on integer sum scores and a transient MoCA practice term (EXPERIMENTAL). With it come
  `simulate_discrete_cohort`, `simulate_discrete_replicate`, `draw_discrete_prior`, `discrete_stan_data`,
  `DiscreteCohort` and `pd_bb_prior_design` (EXPERIMENTAL), and `practice_weights` and `beta_binomial_moments`
  (TESTED). pd_v2 is unchanged.
- The `pd_jm` model, registered beside pd_v2 with its own digest and card: pd_v2 latent dynamics and observation
  model joined to competing hazards of dropout and death that depend on the latent state (EXPERIMENTAL). With it
  come `simulate_joint_cohort`, `simulate_joint_replicate`, `draw_joint_prior`, `joint_stan_data`, `JointCohort`
  and `pd_jm_prior_design` (EXPERIMENTAL), and `exit_hazards`, `exit_log_likelihood`, `cumulative_incidence` and
  `exit_summary` (TESTED). pd_v2 is unchanged.
- The `pd_kf` model, registered beside pd_v2 with its own digest and card: pd_v2 latent dynamics, priors and data
  block, with the process innovations integrated out per participant by an extended Kalman filter (EXPERIMENTAL).
  With it come `pd_kf_log_likelihood`, `pd_kf_prior_design`, `marginal_comparison` and `MarginalComparison`
  (EXPERIMENTAL), and `kalman_log_likelihood`, `marginal_step_moments`, `participant_rates`,
  `conditional_log_likelihood`, `monte_carlo_log_likelihood` and `sampled_dimension` (TESTED). pd_v2 is unchanged.
- `ModelDesign`, `Domain`, `Instrument`, `load_design`, `pd_v2_design`, `generate_stan`, `build_model`,
  `DEFAULT_PRIORS` and `DESIGNS`: a declarative model builder that generates a Stan program of the pd_v2 family
  from a YAML design of domains, instruments, directions and coupling, then fingerprints and registers it. Built
  models are labelled EXPERIMENTAL. The shipped pd_v2 design gives the frozen log density and gradient (TESTED).
- The `pd_grm` model, registered beside pd_v2 with its own digest and card: pd_v2 latent dynamics with a graded
  response model for the MDS-UPDRS Part III items, and the pd_bb likelihood for MoCA and SCOPA-AUT (EXPERIMENTAL).
  With it come `simulate_item_cohort`, `simulate_item_replicate`, `draw_grm_prior`, `draw_item_prior`,
  `item_stan_data`, `ItemCohort` and `pd_grm_prior_design` (EXPERIMENTAL), and `grm_category_probabilities`,
  `grm_expected_score`, `grm_item_information`, `grm_sum_score_pmf` and `grm_item_parameters` (TESTED). pd_v2 is
  unchanged.

### Documentation

- The roadmap page is now a development history that records what each release added.

## [2.2.1] - 2026-12-04

- Adds the scoring code of record of the SYMPHONY v2 paper in analysis/; the installed package is unchanged.

## [2.2.0] - 2026-11-25

Calibration by subgroup, a rewritten README and documentation set, an audit of what the package still lacks, and
citation metadata with the author's ORCID iD.

### Added
- `evaluate.subgroup_calibration` scores interval coverage, CRPS and PIT uniformity within each level of any
  grouping, such as sex, cohort, age band, genotype group or site. It covers the twin and both baselines, uses a
  participant-cluster bootstrap, adjusts the PIT tests for multiplicity and suppresses small cells. TESTED.
- The citation metadata carry the author's ORCID iD and affiliation, and link the medRxiv preprint of the first
  version of the framework.
- `evaluate.age_band` labels ages by band, and `plots.plot_subgroup_calibration` draws the subgroup scores.
- A Zenodo DOI for the software, 10.5281/zenodo.24029869, in the README, the citation page and `CITATION.cff`.
  Every release from 2.1.1 on is archived on Zenodo with its own DOI.

### Fixed
- The source distribution takes its files from the repository root only, so a local build can no longer
  pick up a nested copy of the package.

### Documentation
- The README says who the package is for, describes the model in one paragraph and shows the study-file workflow.
  Its feature table now gives each stage's validation label, and it states the model's known limits.
- The command line page lists every command, grouped by task. The home page adds reading paths, and the FAQ
  answers questions on other diseases, own cohorts and fitting time.
- The roadmap audits what the package still lacks, by theme, and names the three steps that would add most evidence.

## [2.1.1] - 2026-11-07

### Fixed
- A fit with exactly one chain crashed after sampling, so every task of a Slurm array failed. cmdstanpy names a
  one-chain file without its chain id. `fit` now adds the id to the file name, and the chain readers take it from
  the CmdStan header when a name lacks it, so chain folders written by 2.1.0 still load.
- Resume and `load_fit` no longer skip one-chain files.

### Added
- `diagnostics.chain_id` returns the chain id of a CmdStan CSV file.
- A container image for every release at `ghcr.io/a7med7emedan/symphony-dt`, for `linux/amd64` and `linux/arm64`.
  It holds the wheel published on PyPI, CmdStan 2.39.0 and a compiled pd_v2, runs as an unprivileged user and
  carries a signed build provenance. The first image is 2.1.0.

## [2.1.0] - 2026-11-06

### Added
- A study file and one command: `symphony-dt init` and `symphony-dt run study.yaml`, with ten resumable stages,
  a manifest per stage and a dry run.
- Eligibility rules applied in sequence, with an OHDSI-style attrition table, per-rule gain and a flow chart.
- Readers for Stata, SAS, SPSS, JSON and JSON Lines; SQL queries on DuckDB, SQLite or any connection; a MEDS reader
  and writer; a REDCap mapping template.
- A data profile with coverage, visits, intervals and boundary shares.
- Tidy output tables written as CSV, Parquet and one Excel workbook.
- Plots: trace, rank, energy, predictive intervals, coverage calibration, event reliability, cohort trajectories,
  attrition flow, data profile and a participant report; `save_figure` writes several formats at once.
- The living twin (EXPERIMENTAL): a tempered SMC sampler with preconditioned Crank-Nicolson moves on the
  non-centred latent vector; uncertainty split; milestone curves; next-visit suggestions by expected information;
  an anytime-valid calibration e-process; adaptive conformal recalibration; a relearning registry with lineage.
- Running anywhere: run bundles with digests, Slurm job arrays with one chain per task, Docker and Apptainer
  recipes, JSON Schemas, and a JSON-lines twin service.
- An open synthetic benchmark of five scenarios, with LOCF and the mixed model as baselines.

### Fixed
- `fit` with `resume` now touches only the chains it was asked to run, so parallel Slurm tasks cannot clobber one
  another.

## [2.0.1] - 2026-11-06

### Changed
- The brand returns to the SYMPHONY twin tulip: a red tulip, the symbol of Parkinson's disease, whose solid half is
  the patient and whose dotted half is the digital twin. Refined mark, dark variant, app icon, wordmark, favicons,
  social card and an ASCII tulip for `symphony-dt about`.
- Two figures: the twin concept in Parkinson's disease, and the method overview updated for v2.

## [2.0.0] - 2026-11-06

A complete rewrite. Version 1 is preserved on the `v1` branch and the `v1.0-preprint` tag.

### Added
- pd_v2, the SYMPHONY v2 model of record, byte-identical to the study and checked by sha256 at import.
- `TwinDataset`, the canonical long-format data model, with coded validation errors and fingerprints.
- Instrument registry, validity envelope, harmonisation hooks and unit conversion.
- Readers and writers for CSV, TSV, Parquet, Excel, Arrow and polars; netCDF posteriors.
- Adapters with YAML mappings: wide tables, a generic long layout, OMOP CDM, HL7 FHIR R4, CDISC SDTM and the
  PPMI download layout.
- The Stan data builder and the simulator, ported with golden tests against the study code.
- `fit()` with chain-level checkpoint and resume, run manifests and ArviZ output.
- The study's convergence gates with logged overrides.
- Exact-route forecasting with a generated-quantities program, and an experimental fast route.
- The scoring code of record (coverage, CRPS, LOCF, LMM by EM, events, bootstrap, strata), golden-tested.
- SBC toolkit with Bonferroni and Benjamini-Hochberg judges; posterior predictive checks.
- Governance: manifests, provenance, pre-registration freezes, deviation records, model and data cards,
  TRIPOD+AI helper, reproduction command and HTML reports.
- `symphony-dt` command line, documentation site, tutorials and logo.

### Changed
- Licence from Apache-2.0 (v1) to BSD-3-Clause.
