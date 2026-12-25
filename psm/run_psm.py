"""Reproduce the finite design protocol and, only after acceptance, outcomes."""
from __future__ import annotations
import hashlib
import importlib.metadata
import json
import platform
import time
import numpy as np
import pandas as pd
from . import balance, data, design, estimation, heterogeneity, io_utils, matching, propensity, sensitivity
from .config import (CALIPER_MULT, COVARIATES, CATEGORICAL_COVARIATES,
                     CLUSTER, FIGURES_DIR, MODERATOR, OUTCOMES_BINARY, OUTCOMES_CONTINUOUS,
                     SEED, TREATMENT, SPECIFICATIONS, MATCHING_SEEDS, DATA_PATH, DICTIONARY_PATH,
                     ROOT, RESULTS_DIR)
from .plotting import apply_style

def save_report(report: design.DesignReport, prefix: str) -> None:
    for name in ('numeric', 'categorical', 'subgroups', 'subgroup_categorical', 'subgroup_summary', 'omitted'):
        io_utils.write_csv(getattr(report, name), f'{prefix}_{name}.csv')

def retention_report(df, prop, mr):
    records = []
    retained = set(mr.treated_idx)
    for vehicle, frame in df.groupby(CLUSTER):
        positions = frame.index.to_numpy()
        controls = positions[df.loc[positions, TREATMENT].to_numpy() == 0]
        logits = np.sort(prop.logit_pscore[controls])
        for pos in positions[df.loc[positions, TREATMENT].to_numpy() == 1]:
            if pos in retained:
                reason = 'retained'
            else:
                value = prop.logit_pscore[pos]
                lo = np.searchsorted(logits, value - mr.caliper, side='left')
                hi = np.searchsorted(logits, value + mr.caliper, side='right')
                reason = 'no_initial_caliper_control' if lo == hi else 'eligible_controls_exhausted'
            records.append({'source_row': int(pos), CLUSTER: vehicle, 'status': reason})
    return pd.DataFrame(records)

def main() -> None:
    apply_style()
    io_utils.ensure_dirs()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    manifest = {'status': 'running', 'primary_seed': SEED, 'specifications': list(SPECIFICATIONS),
                'versions': {'Python': platform.python_version(), **{p: importlib.metadata.version(p) for p in
                ('numpy', 'pandas', 'scipy', 'statsmodels', 'matplotlib', 'seaborn')}},
                'input_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (DATA_PATH, DICTIONARY_PATH)},
                'source_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in sorted((ROOT/'psm').glob('*.py'))},
                'protocol_sha256': hashlib.sha256((ROOT/'docs/analysis-protocol.md').read_bytes()).hexdigest()}
    io_utils.write_text(json.dumps(manifest, indent=2), 'run_manifest.json')
    io_utils.write_text('', 'run_log.txt')
    df = data.load_data().reset_index(drop=True)
    data.validate(df)
    # Treatment/covariate frame explicitly excludes all outcomes during design.
    design_columns = list(dict.fromkeys([TREATMENT, CLUSTER, *COVARIATES, *CATEGORICAL_COVARIATES,
                                         *design.BALANCE_DIAGNOSTICS]))
    covariate_frame = df[design_columns].copy()
    fitted = []
    summaries = []
    chosen = None
    for specification in SPECIFICATIONS:
        print(f'Fitting and evaluating {specification}...', flush=True)
        prop = propensity.fit_propensity(covariate_frame, COVARIATES, TREATMENT,
                                         categorical=CATEGORICAL_COVARIATES, specification=specification)
        caliper = matching.compute_caliper(prop.logit_pscore, CALIPER_MULT)
        mr = matching.match_one_to_one(prop.logit_pscore, df[TREATMENT].to_numpy(), caliper,
                                      seed=SEED, clusters=df[CLUSTER].to_numpy())
        report = design.assess(covariate_frame, prop.terms, mr.treated_idx, mr.control_idx)
        save_report(report, f'design_{specification}')
        io_utils.write_csv(prop.coef_table, f'propensity_{specification}.csv')
        io_utils.write_text(prop.summary_text, f'propensity_{specification}.txt')
        summaries.append({'specification': specification, 'accepted': report.accepted,
                          'n_matched': mr.n_matched, 'caliper': caliper,
                          'mcfadden_r2': prop.mcfadden_r2, 'dropped_aliases': '|'.join(prop.dropped_columns), **report.failures})
        fitted.append((prop, mr, report))
        print(summaries[-1], flush=True)
        if chosen is None and report.accepted:
            chosen = len(fitted) - 1
    io_utils.write_csv(pd.DataFrame(summaries), 'design_candidates.csv')
    if chosen is None:
        manifest.update(status='design_failed', elapsed_seconds=time.perf_counter()-started)
        io_utils.write_text(json.dumps(manifest, indent=2), 'run_manifest.json')
        raise RuntimeError('All predeclared candidates failed; outcomes not estimated. See design_candidates.csv')
    prop, mr, report = fitted[chosen]
    manifest['primary_specification'] = prop.specification
    manifest['status'] = 'design_accepted'
    io_utils.write_text(json.dumps(manifest, indent=2), 'run_manifest.json')
    save_report(report, 'balance_post')
    full_terms = prop.terms.copy()
    full_terms[TREATMENT] = df[TREATMENT]
    pre_balance = balance.balance_table(full_terms, list(prop.terms), TREATMENT)
    io_utils.write_csv(pre_balance, 'balance_pre.csv')
    balance.love_plot(pre_balance, report.numeric, FIGURES_DIR/'fig_love_plot.png')
    balance.overlap_histogram(prop.pscore, df[TREATMENT].to_numpy(), FIGURES_DIR/'fig_common_support.png')
    io_utils.write_csv(balance.bias_reduction(pre_balance, report.numeric), 'imbalance_reduction.csv')
    matched = matching.build_matched_frame(df, mr)
    io_utils.write_csv(matched, 'matched_pairs.csv')
    summary = {'n_treated': mr.n_treated, 'n_matched': mr.n_matched, 'n_dropped': mr.n_dropped,
               'unique_controls': len(np.unique(mr.control_idx)), 'vehicles': matched[CLUSTER].nunique(),
               'caliper': mr.caliper, 'mean_distance': np.mean(mr.distances),
               **{f'distance_q{int(q*100):02d}': np.quantile(mr.distances, q) for q in (0,.25,.5,.75,.95,.99,1)}}
    io_utils.write_csv(pd.DataFrame([summary]), 'match_summary.csv')
    retention = retention_report(df, prop, mr)
    io_utils.write_csv(retention, 'retention_records.csv')
    io_utils.write_csv(retention.groupby([CLUSTER,'status']).size().rename('n').reset_index(), 'retention_by_vehicle.csv')
    retention_rows = []
    for status, part in retention.groupby('status'):
        subset = df.iloc[part.source_row.to_numpy()]
        for col in COVARIATES:
            retention_rows.append({'status': status, 'covariate': col, 'n': len(subset),
                                   'mean': subset[col].mean(), 'sd': subset[col].std()})
    io_utils.write_csv(pd.DataFrame(retention_rows), 'treated_retained_vs_excluded.csv')
    category_rows = []
    for status, part in retention.groupby('status'):
        for col in CATEGORICAL_COVARIATES:
            counts = df.iloc[part.source_row.to_numpy()][col].value_counts()
            category_rows.extend({'status': status, 'covariate': col, 'level': level, 'n': n,
                                  'proportion': n/len(part)} for level,n in counts.items())
    io_utils.write_csv(pd.DataFrame(category_rows), 'retention_categorical.csv')
    quantiles = []
    for stage, indices in (('before', np.arange(len(df))), ('after', np.r_[mr.treated_idx,mr.control_idx])):
        for arm in (0,1):
            ix = indices[df.iloc[indices][TREATMENT].to_numpy() == arm]
            for column in prop.terms:
                values = prop.terms.iloc[ix][column]
                quantiles.append({'stage': stage, 'arm': arm, 'covariate': column,
                                  **{f'q{int(q*100):02d}': values.quantile(q) for q in (0,.01,.25,.5,.75,.99,1)}})
            quantiles.append({'stage':stage, 'arm':arm, 'covariate':'propensity_score',
                              **{f'q{int(q*100):02d}': np.quantile(prop.pscore[ix], q) for q in (0,.01,.25,.5,.75,.99,1)}})
    io_utils.write_csv(pd.DataFrame(quantiles), 'distribution_quantiles.csv')
    # Freeze every seed's diagnostics before estimating any effects.
    seed_matches = []
    seed_rows = []
    for seed in MATCHING_SEEDS:
        other = mr if seed == SEED else matching.match_one_to_one(prop.logit_pscore, df[TREATMENT].to_numpy(),
                        mr.caliper, seed, df[CLUSTER].to_numpy())
        diagnostic = report if seed == SEED else design.assess(covariate_frame, prop.terms, other.treated_idx, other.control_idx)
        seed_matches.append((seed,other,diagnostic.accepted))
        seed_rows.append({'seed':seed, 'n_matched':other.n_matched, 'accepted':diagnostic.accepted, **diagnostic.failures})
    io_utils.write_csv(pd.DataFrame(seed_rows), 'matching_seed_sensitivity.csv')
    robustness_rows = []
    print('Design and seed diagnostics frozen; estimating outcomes...', flush=True)
    for name, candidate, accepted in [(f'specification:{p.specification}', m, r.accepted) for p,m,r in fitted] + [(f'seed:{seed}', m, a) for seed,m,a in seed_matches]:
        sample = matching.build_matched_frame(df, candidate)
        for outcome in [*OUTCOMES_BINARY, *OUTCOMES_CONTINUOUS]:
            estimate = estimation.cluster_robust_att(sample, outcome)
            robustness_rows.append({'analysis':name, 'accepted_design':accepted, 'outcome':outcome,
                                    'n_pairs':candidate.n_matched, 'point':estimate.point,
                                    'ci_low':estimate.ci_low, 'ci_high':estimate.ci_high})
    io_utils.write_csv(pd.DataFrame(robustness_rows), 'robustness_estimates.csv')
    att = estimation.estimate_all(
        matched=matched,
        full_df=df,
        treatment=TREATMENT,
        outcomes_binary=OUTCOMES_BINARY,
        outcomes_continuous=OUTCOMES_CONTINUOUS,
    )
    io_utils.write_csv(att, "att_estimates.csv")

    naive_vs = (
        att.pivot_table(
            index=["outcome", "kind", "scale"],
            columns="scenario",
            values=["point", "ci_low", "ci_high"],
        )
        .reset_index()
    )
    naive_vs.columns = ["_".join(filter(None, map(str, col))).strip("_") for col in naive_vs.columns]
    io_utils.write_csv(naive_vs, "naive_vs_matched.csv")
    io_utils.append_log(f"ATT estimates written: {att.shape[0]} rows.")

    het_rows = []
    for outcome in OUTCOMES_BINARY:
        res = heterogeneity.fit_interaction(matched, outcome, "binary", TREATMENT, MODERATOR)
        io_utils.write_csv(res.coef_table, f"heterogeneity_{outcome}.csv")
        io_utils.write_csv(res.marginal_effects, f"heterogeneity_marginal_effects_{outcome}.csv")
        het_rows.append({"outcome": outcome, "kind": "binary", "tau": res.tau, "delta": res.delta, "delta_p": res.delta_p_value})
    for outcome in OUTCOMES_CONTINUOUS:
        res = heterogeneity.fit_interaction(matched, outcome, "continuous", TREATMENT, MODERATOR)
        io_utils.write_csv(res.coef_table, f"heterogeneity_{outcome}.csv")
        io_utils.write_csv(res.marginal_effects, f"heterogeneity_marginal_effects_{outcome}.csv")
        het_rows.append({"outcome": outcome, "kind": "continuous", "tau": res.tau, "delta": res.delta, "delta_p": res.delta_p_value})
    io_utils.write_csv(pd.DataFrame(het_rows), "heterogeneity_summary.csv")
    heterogeneity.plot_moderated_effect(
        matched, OUTCOMES_BINARY[0], TREATMENT, MODERATOR,
        FIGURES_DIR / f"fig_heterogeneity_{OUTCOMES_BINARY[0]}.png",
    )
    io_utils.append_log("Heterogeneity models fit.")

    rosen_rows = []
    treated = matched.loc[matched["role"] == "treated"].sort_values("pair_id")
    control = matched.loc[matched["role"] == "control"].sort_values("pair_id")
    for outcome in OUTCOMES_BINARY:
        bounds = sensitivity.rosenbaum_bounds_binary(treated[outcome].to_numpy(), control[outcome].to_numpy())
        io_utils.write_csv(bounds, f"rosenbaum_{outcome}.csv")
        rosen_rows.append(
            {
                "outcome": outcome,
                "kind": "binary",
                "gamma_star": sensitivity.find_gamma_star(bounds, alpha=0.05),
            }
        )
    for outcome in OUTCOMES_CONTINUOUS:
        bounds = sensitivity.rosenbaum_bounds_continuous(treated[outcome].to_numpy(), control[outcome].to_numpy())
        io_utils.write_csv(bounds, f"rosenbaum_{outcome}.csv")
        rosen_rows.append(
            {
                "outcome": outcome,
                "kind": "continuous",
                "gamma_star": sensitivity.find_gamma_star(bounds, alpha=0.05),
            }
        )
    io_utils.write_csv(pd.DataFrame(rosen_rows), "rosenbaum_summary.csv")
    io_utils.append_log("Rosenbaum bounds computed.")

    manifest.update(status='complete', elapsed_seconds=time.perf_counter()-started,
                    n_pairs=mr.n_matched, n_clusters=matched[CLUSTER].nunique())
    manifest['output_sha256'] = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(RESULTS_DIR.glob('*.csv'))}
    io_utils.write_text(json.dumps(manifest, indent=2), 'run_manifest.json')
    io_utils.write_text('\n'.join(f'{k} {v}' for k,v in manifest['versions'].items()), 'environment_versions.txt')
    print(f'Completed {prop.specification}: {mr.n_matched} pairs in {manifest["elapsed_seconds"]:.1f}s', flush=True)

if __name__ == '__main__':
    main()
