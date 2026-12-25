"""Outcome-independent design evaluation; see docs/analysis-protocol.md."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
from . import balance
from .config import (TREATMENT, CATEGORICAL_COVARIATES, BALANCE_DIAGNOSTICS,
                     SMD_THRESHOLD, VARIANCE_RATIO_LIMITS, KS_THRESHOLD,
                     SUBGROUP_MIN_ARM, SUBGROUP_COLUMNS)

@dataclass
class DesignReport:
    numeric: pd.DataFrame
    categorical: pd.DataFrame
    subgroups: pd.DataFrame
    subgroup_categorical: pd.DataFrame
    subgroup_summary: pd.DataFrame
    omitted: pd.DataFrame
    failures: dict[str, int]

    @property
    def accepted(self) -> bool:
        return not any(self.failures.values())

def assess(df: pd.DataFrame, terms: pd.DataFrame, treated_idx: np.ndarray,
           control_idx: np.ndarray) -> DesignReport:
    # Only treatment, covariates and group labels are accessible here.
    indices = np.r_[treated_idx, control_idx]
    frame = terms.iloc[indices].reset_index(drop=True).copy()
    frame[TREATMENT] = np.r_[np.ones(len(treated_idx)), np.zeros(len(control_idx))]
    cols = list(terms.columns)
    numeric = balance.balance_table(frame, cols, TREATMENT)
    continuous = {c for c in cols if terms[c].nunique() > 2}
    numeric['continuous'] = numeric.covariate.isin(continuous)
    # Identical constants have no dispersion to compare.
    both_constant = (numeric.var_treated == 0) & (numeric.var_control == 0) & (numeric.mean_treated == numeric.mean_control)
    numeric.loc[both_constant, 'variance_ratio'] = 1.0
    cats = df.iloc[indices][[TREATMENT, *CATEGORICAL_COVARIATES]].reset_index(drop=True)
    categorical = balance.categorical_level_balance(cats, CATEGORICAL_COVARIATES, TREATMENT)
    rows = []
    categorical_rows = []
    for grouping in SUBGROUP_COLUMNS:
        levels = df.iloc[indices][grouping].to_numpy()
        for level in pd.unique(levels):
            part = frame.loc[levels == level]
            cat_table = balance.categorical_level_balance(cats.loc[levels == level], CATEGORICAL_COVARIATES, TREATMENT)
            cat_table.insert(0, 'subgroup_level', level)
            cat_table.insert(0, 'grouping', grouping)
            categorical_rows.append(cat_table)
            table = balance.balance_table(part, cols, TREATMENT)
            table.insert(0, 'level', level)
            table.insert(0, 'grouping', grouping)
            rows.append(table)
    subgroups = pd.concat(rows, ignore_index=True)
    summaries = []
    for (grouping, covariate), part in subgroups.groupby(['grouping', 'covariate']):
        weights = part.n_treated + part.n_control
        rms = float(np.sqrt(np.average(part.smd.to_numpy() ** 2, weights=weights)))
        summaries.append({'grouping': grouping, 'covariate': covariate, 'rms_smd': rms,
                          'max_abs_smd': part.smd.abs().max(),
                          'fraction_over_threshold': (part.smd.abs() >= SMD_THRESHOLD).mean(),
                          'small_groups': int(((part.n_treated < SUBGROUP_MIN_ARM) | (part.n_control < SUBGROUP_MIN_ARM)).sum())})
    summary = pd.DataFrame(summaries)
    omitted = balance.balance_table(df.iloc[indices], BALANCE_DIAGNOSTICS, TREATMENT)
    def invalid_or_over(series, limit):
        return int((~np.isfinite(series) | (series.abs() >= limit)).sum())
    failures = {
        'numeric_smd': invalid_or_over(numeric.smd, SMD_THRESHOLD),
        'categorical_smd': invalid_or_over(categorical.smd, SMD_THRESHOLD),
        'continuous_variance_ratio': int((~numeric.loc[numeric.continuous, 'variance_ratio'].between(*VARIANCE_RATIO_LIMITS)).sum()),
        'continuous_ks': invalid_or_over(numeric.loc[numeric.continuous, 'ks_distance'], KS_THRESHOLD),
        'subgroup_rms': invalid_or_over(summary.rms_smd, SMD_THRESHOLD),
        'small_subgroups': int(summary.small_groups.sum()),
    }
    return DesignReport(numeric, categorical, subgroups, pd.concat(categorical_rows, ignore_index=True), summary, omitted, failures)
