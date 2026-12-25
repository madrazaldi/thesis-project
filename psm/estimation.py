"""ATT estimation: Scenario A (naive, full sample) vs Scenario B (matched).

Binary outcomes report the primary ATT on the probability scale as a risk
difference. The McNemar-style conditional odds ratio, OR = b / c for discordant
matched pairs, is retained as a supplemental effect measure. Continuous
outcomes use paired mean differences. Inference clusters paired differences by
vehicle.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats


@dataclass
class Estimate:
    point: float
    ci_low: float
    ci_high: float
    n: int
    scale: str  # "risk_diff", "odds_ratio", or "mean_diff"
    meta: dict


def _conditional_or(y_t: np.ndarray, y_c: np.ndarray) -> float:
    y_t = np.asarray(y_t, dtype=int)
    y_c = np.asarray(y_c, dtype=int)
    b = float(np.sum((y_t == 1) & (y_c == 0)))
    c = float(np.sum((y_t == 0) & (y_c == 1)))
    if b == 0 or c == 0:
        b += 0.5
        c += 0.5
    return b / c


def _paired_mean_diff(y_t: np.ndarray, y_c: np.ndarray) -> float:
    return float(np.mean(np.asarray(y_t, dtype=float) - np.asarray(y_c, dtype=float)))


def _pair_arrays(matched: pd.DataFrame, outcome: str) -> tuple[np.ndarray, np.ndarray]:
    treated = matched.loc[matched["role"] == "treated"].sort_values("pair_id")
    control = matched.loc[matched["role"] == "control"].sort_values("pair_id")
    y_t = treated[outcome].to_numpy()
    y_c = control[outcome].to_numpy()
    return y_t, y_c


def att_binary(matched: pd.DataFrame, outcome: str) -> float:
    y_t, y_c = _pair_arrays(matched, outcome)
    return _paired_mean_diff(y_t, y_c)


def paired_binary_or(matched: pd.DataFrame, outcome: str) -> float:
    y_t, y_c = _pair_arrays(matched, outcome)
    return _conditional_or(y_t, y_c)


def att_continuous(matched: pd.DataFrame, outcome: str) -> float:
    y_t, y_c = _pair_arrays(matched, outcome)
    return _paired_mean_diff(y_t, y_c)


def cluster_robust_att(matched: pd.DataFrame, outcome: str, cluster: str = "vehicle_id") -> Estimate:
    """Mean paired difference with vehicle-cluster-robust finite-sample inference."""
    treated = matched.loc[matched["role"] == "treated"].sort_values("pair_id")
    control = matched.loc[matched["role"] == "control"].sort_values("pair_id")
    if not np.array_equal(treated["pair_id"].to_numpy(), control["pair_id"].to_numpy()):
        raise ValueError("matched roles must contain aligned pair ids")
    if not np.array_equal(treated[cluster].to_numpy(), control[cluster].to_numpy()):
        raise ValueError("Matched pairs must remain within the same cluster")
    if not np.isfinite(np.r_[treated[outcome].to_numpy(float), control[outcome].to_numpy(float)]).all():
        raise ValueError("Nonfinite matched outcome")
    diffs = treated[outcome].to_numpy(float) - control[outcome].to_numpy(float)
    groups = treated[cluster].to_numpy()
    point = float(diffs.mean())
    unique = np.unique(groups)
    g = unique.size
    if g < 2:
        raise ValueError("cluster-robust inference requires at least two clusters")
    scores = np.asarray([np.sum(diffs[groups == value] - point) for value in unique])
    se = float(np.sqrt((g / (g - 1)) * np.sum(scores**2) / diffs.size**2))
    critical = float(stats.t.ppf(0.975, df=g - 1))
    scale = "risk_diff" if set(np.unique(np.r_[treated[outcome], control[outcome]])).issubset({0, 1}) else "mean_diff"
    return Estimate(point, point - critical * se, point + critical * se, int(diffs.size), scale,
                    {"method": "vehicle_cluster_robust_paired_difference", "cluster": cluster, "n_clusters": int(g), "se": se})


def naive_binary_risk_diff(df: pd.DataFrame, treatment: str, outcome: str, cluster: str = "vehicle_id") -> Estimate:
    y = df[outcome].to_numpy(dtype=float)
    t = df[treatment].to_numpy(dtype=int)
    y1 = y[t == 1]
    y0 = y[t == 0]
    p1 = float(np.mean(y1))
    p0 = float(np.mean(y0))
    point = p1 - p0
    X = sm.add_constant(t.astype(float))
    model = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": df[cluster].to_numpy(), "use_correction": True})
    se = float(model.bse[1]); z = float(stats.t.ppf(.975, df=df[cluster].nunique()-1))
    return Estimate(
        point=point,
        ci_low=point - z * se,
        ci_high=point + z * se,
        n=int(df.shape[0]),
        scale="risk_diff",
        meta={"method": "vehicle_cluster_robust_lpm", "cluster": cluster, "n_clusters": int(df[cluster].nunique()), "p_treated": p1, "p_control": p0, "se": se},
    )


def naive_binary_or(df: pd.DataFrame, treatment: str, outcome: str) -> Estimate:
    y = df[outcome].to_numpy(dtype=int)
    t = df[treatment].to_numpy(dtype=int)
    X = sm.add_constant(t.reshape(-1, 1).astype(float))
    model = sm.Logit(y, X).fit(disp=0, maxiter=200)
    beta = float(model.params[1])
    se = float(model.bse[1])
    z = 1.959963984540054
    or_point = float(np.exp(beta))
    or_low = float(np.exp(beta - z * se))
    or_high = float(np.exp(beta + z * se))
    return Estimate(
        point=or_point,
        ci_low=or_low,
        ci_high=or_high,
        n=int(df.shape[0]),
        scale="odds_ratio",
        meta={"method": "logistic_wald", "beta": beta, "se": se},
    )


def naive_continuous_diff(df: pd.DataFrame, treatment: str, outcome: str, cluster: str = "vehicle_id") -> Estimate:
    y = df[outcome].to_numpy(dtype=float)
    t = df[treatment].to_numpy(dtype=int)
    X = sm.add_constant(t.reshape(-1, 1).astype(float))
    model = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": df[cluster].to_numpy(), "use_correction": True})
    beta = float(model.params[1])
    se = float(model.bse[1])
    z = float(stats.t.ppf(.975, df=df[cluster].nunique()-1))
    return Estimate(
        point=beta,
        ci_low=beta - z * se,
        ci_high=beta + z * se,
        n=int(df.shape[0]),
        scale="mean_diff",
        meta={"method": "vehicle_cluster_robust_ols", "cluster": cluster, "n_clusters": int(df[cluster].nunique()), "beta": beta, "se": se},
    )


def estimate_all(
    matched: pd.DataFrame,
    full_df: pd.DataFrame,
    treatment: str,
    outcomes_binary: list[str],
    outcomes_continuous: list[str],
) -> pd.DataFrame:
    rows = []
    for outcome in outcomes_binary:
        naive_att = naive_binary_risk_diff(full_df, treatment, outcome)
        rows.append(_row("A_naive", outcome, "binary", naive_att))
        matched_att = cluster_robust_att(matched, outcome)
        rows.append(_row("B_matched", outcome, "binary", matched_att))

    for outcome in outcomes_continuous:
        naive = naive_continuous_diff(full_df, treatment, outcome)
        rows.append(_row("A_naive", outcome, "continuous", naive))
        matched_est = cluster_robust_att(matched, outcome)
        rows.append(_row("B_matched", outcome, "continuous", matched_est))

    result = pd.DataFrame(rows)
    result["p_value"] = np.nan
    clustered = result["meta_se"].notna()
    result.loc[clustered, "p_value"] = 2.0 * stats.t.sf(
        np.abs(result.loc[clustered, "point"] / result.loc[clustered, "meta_se"]),
        df=result.loc[clustered, "meta_n_clusters"] - 1,
    )
    result["holm_p_safety"] = np.nan
    safety = result["outcome"].isin(outcomes_binary) & (result["scenario"] == "B_matched")
    safety_index = result.index[safety].tolist()
    ordered = sorted(safety_index, key=lambda idx: result.at[idx, "p_value"])
    running = 0.0
    m = len(ordered)
    for rank, idx in enumerate(ordered):
        adjusted = min(1.0, (m - rank) * result.at[idx, "p_value"])
        running = max(running, adjusted)
        result.at[idx, "holm_p_safety"] = running
    return result


def _row(scenario: str, outcome: str, kind: str, est: Estimate) -> dict:
    return {
        "scenario": scenario,
        "outcome": outcome,
        "kind": kind,
        "scale": est.scale,
        "point": est.point,
        "ci_low": est.ci_low,
        "ci_high": est.ci_high,
        "n": est.n,
        **{f"meta_{k}": v for k, v in est.meta.items()},
    }
