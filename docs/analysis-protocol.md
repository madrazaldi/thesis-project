# Implementation-stage analysis protocol

Recorded on 2026-09-06 before running the corrected pipeline, following the student's approval. This is an implementation-stage specification, not a preregistration: the proposal already reports outcome frequencies and an earlier matched count. No candidate is selected using outcome effects, p-values, or significance.

## Fixed design and finite candidate sequence

Keep the defended treatment, outcomes, covariates and timing assumptions, exact vehicle matching, greedy 1:1 matching without replacement, and 0.2 full-sample logit-SD caliper. Do not add a new common-support trimming rule: support is operationalized by availability of a same-vehicle control within the caliper. Report lack of an initially eligible control separately from exhaustion of eligible controls.

Fit unpenalized logistic models using these candidates in order:

1. `defended`: main effects, traffic squared, traffic-by-pressure, rain-by-pressure, and standardized driver-risk-by-pressure.
2. `pressure`: candidate 1 plus squared schedule pressure and dispatch delay.
3. `environment`: candidate 2 plus rain-by-traffic and rain-by-visibility.

These are finite functional-form alternatives using only defended covariates. Use seed 20260424 to select the first passing candidate. Record all three for specification sensitivity. Remove algebraically redundant columns without changing the design matrix's column space; report the removed columns and convergence. In particular, date fixed effects already encode day of week. Fit outcomes only after candidate diagnostics and primary selection are written.

## Acceptance and diagnostic rules

Use pooled treated/control within-sample SD for SMD, as in the existing implementation; explicitly distinguish pre- and post-match denominators. Require absolute SMD <0.10 for all modeled numeric terms (including transformations) and every categorical level. Require variance ratios in [0.80, 1.25] and KS distance <0.10 for continuous modeled terms. Numeric binary indicators receive SMD checks, not continuous variance-ratio checks. Identical constant distributions are exactly balanced; unequal constants or missing/nonfinite diagnostics fail closed. All original covariates remain reported even when an algebraically redundant column is removed.

Report individual SMDs within vehicle, zone, and traffic-state groups. Operationalize the proposal's undefined phrase 'no systematic imbalance' as a group-size-weighted root-mean-square SMD <0.10 for each modeled numeric term within each grouping. This is a study-specific aggregate screening rule, not an established guarantee and not a claim that every subgroup meets 0.10. RMS prevents positive and negative imbalances from canceling. Include groups with at least two observations in each arm; report smaller or one-arm groups explicitly and fail acceptance if any occur. Constant-within-group terms with identical values receive zero. Publish subgroup maxima and the proportion exceeding 0.10 alongside RMS; local failures limit subgroup interpretation even when the aggregate passes. Categorical-level subgroup diagnostics are reported separately; sparse levels are not given an invented universal cutoff.

Possible route mediators (road risk, speed limit, intersection density, grade, roadworks) are reported as diagnostics, not used to tune or reject the primary design. They are excluded from the primary adjustment by the defended timing argument. Review empirical quantiles and distribution plots alongside the numerical gate.

Stop before outcome estimation if all three candidates fail. Present the failure evidence and a concrete proposal to the student before changing covariates, matching algorithm, caliper, or acceptance thresholds. Never revise these rules retrospectively to obtain a passing result.

## Estimation and sensitivity

For a passing primary design, retain vehicle-cluster-robust paired mean-difference intervals with G/(G-1), t critical values with G-1 degrees of freedom, and Holm adjustment across crash and near miss. Naive full-sample contrasts use vehicle-clustered OLS. Report secondary lateness and fuel, exploratory moderator marginal contrasts, and pair-conditioned Rosenbaum sensitivity (exact binary tails; normal approximation for signed ranks, with zero differences excluded and ties averaged). The latter does not account for vehicle-level dependence and cannot certify robustness of the clustered ATT.

Use primary-model seeds 20260424 through 20260428 for order sensitivity. Never select the seed by results. Report retention and design acceptance for every seed; effect contrasts for failing designs, if shown, are marked diagnostic and not accepted causal estimates. Specification sensitivity uses the same primary seed for the three candidates. Changes in retained samples mean this comparison combines estimand and specification variation; it is not a confidence interval for score-estimation uncertainty.

## Reproduction and manuscript

Hash immutable input files and analysis sources; log package versions, run time, candidate settings, selection, and completion status. Generate tables and figures from the run. Preserve the revised proposal as a historical artifact; write the complete six-chapter thesis under `thesis/`. Report recomputed counts and null/inconclusive findings as obtained. Official final-defense dates, approval names and signatures remain visibly pending until supplied. No real-world effect, known causal truth, independent data generation, or unseen-outcome preregistration is claimed.
