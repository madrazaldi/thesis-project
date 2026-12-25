"""Covariate balance diagnostics: SMD, Love plot, common-support overlap."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from .config import FIGURE_WIDTH, RISKY_COLOR, SAFE_COLOR, SMD_THRESHOLD
from .plotting import save_figure


def smd(x1: np.ndarray, x0: np.ndarray) -> float:
    x1 = np.asarray(x1, dtype=float)
    x0 = np.asarray(x0, dtype=float)
    var1 = np.var(x1, ddof=1) if x1.size > 1 else 0.0
    var0 = np.var(x0, ddof=1) if x0.size > 1 else 0.0
    pooled = np.sqrt((var1 + var0) / 2.0)
    if x1.size == 0 or x0.size == 0:
        return float("nan")
    if pooled == 0.0:
        return 0.0 if np.mean(x1) == np.mean(x0) else float("inf")
    return float((np.mean(x1) - np.mean(x0)) / pooled)


def balance_table(
    df: pd.DataFrame,
    covariates: list[str],
    treatment: str,
) -> pd.DataFrame:
    treated_mask = df[treatment] == 1
    rows = []
    for col in covariates:
        x1 = df.loc[treated_mask, col].to_numpy(dtype=float)
        x0 = df.loc[~treated_mask, col].to_numpy(dtype=float)
        rows.append(
            {
                "covariate": col,
                "mean_treated": float(np.mean(x1)),
                "mean_control": float(np.mean(x0)),
                "var_treated": float(np.var(x1, ddof=1)) if x1.size > 1 else 0.0,
                "var_control": float(np.var(x0, ddof=1)) if x0.size > 1 else 0.0,
                "n_treated": int(x1.size),
                "n_control": int(x0.size),
                "smd": smd(x1, x0),
                "variance_ratio": float(np.var(x1, ddof=1) / np.var(x0, ddof=1)) if x0.size > 1 and np.var(x0, ddof=1) > 0 else np.nan,
                "ks_distance": float(stats.ks_2samp(x1, x0, method="asymp").statistic),
            }
        )
    return pd.DataFrame(rows)


def categorical_level_balance(df: pd.DataFrame, columns: list[str], treatment: str) -> pd.DataFrame:
    """Return level-specific SMDs for categorical balance diagnostics."""
    rows = []
    for column in columns:
        for level in sorted(df[column].dropna().unique(), key=str):
            indicator = (df[column] == level).astype(float)
            x1 = indicator[df[treatment] == 1].to_numpy()
            x0 = indicator[df[treatment] == 0].to_numpy()
            rows.append({"covariate": column, "level": level, "smd": smd(x1, x0)})
    return pd.DataFrame(rows)


def bias_reduction(pre: pd.DataFrame, post: pd.DataFrame) -> pd.DataFrame:
    merged = pre[["covariate", "smd"]].merge(
        post[["covariate", "smd"]],
        on="covariate",
        suffixes=("_pre", "_post"),
    )
    merged["abs_smd_pre"] = merged["smd_pre"].abs()
    merged["abs_smd_post"] = merged["smd_post"].abs()
    merged["pct_imbalance_reduction"] = np.where(
        merged["abs_smd_pre"] > 0,
        (merged["abs_smd_pre"] - merged["abs_smd_post"]) / merged["abs_smd_pre"] * 100.0,
        np.nan,
    )
    return merged


def love_plot(pre: pd.DataFrame, post: pd.DataFrame, out_path: Path) -> Path:
    merged = pre[["covariate", "smd"]].merge(
        post[["covariate", "smd"]], on="covariate", suffixes=("_pre", "_post")
    )
    merged = merged.reindex(merged["smd_pre"].abs().sort_values().index).reset_index(drop=True)

    y = np.arange(len(merged))
    fig, ax = plt.subplots(figsize=(FIGURE_WIDTH, max(3.0, 0.26 * len(merged) + 1.0)))
    ax.scatter(merged["smd_pre"].abs(), y, color=RISKY_COLOR, label="Before matching", s=36, zorder=3)
    ax.scatter(merged["smd_post"].abs(), y, color=SAFE_COLOR, label="After matching", s=36, zorder=3)
    for i, (pre_val, post_val) in enumerate(zip(merged["smd_pre"].abs(), merged["smd_post"].abs())):
        ax.plot([pre_val, post_val], [i, i], color="#888888", linewidth=0.8, zorder=2)

    ax.axvline(SMD_THRESHOLD, color="#333333", linestyle="--", linewidth=1.0, zorder=1)
    ax.axvline(0.0, color="#cccccc", linestyle="-", linewidth=0.6, zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels(merged["covariate"], fontsize=8)
    ax.set_xlabel("Absolute standardized mean difference")
    ax.set_ylabel("")
    ax.set_xlim(left=0)
    legend = ax.legend(loc="lower right", frameon=True)
    legend.get_frame().set_facecolor("white")
    legend.get_frame().set_edgecolor("white")
    sns.despine(ax=ax)
    fig.tight_layout()
    return save_figure(fig, out_path)


def overlap_histogram(
    pscore: np.ndarray,
    treatment: np.ndarray,
    out_path: Path,
    bins: int = 40,
) -> Path:
    pscore = np.asarray(pscore, dtype=float)
    treatment = np.asarray(treatment, dtype=int)
    safe = pscore[treatment == 0]
    risky = pscore[treatment == 1]

    fig, ax = plt.subplots(figsize=(FIGURE_WIDTH, 3.0))
    ax.hist(safe, bins=bins, color=SAFE_COLOR, alpha=0.55, label="Safe route (control)", density=True)
    ax.hist(risky, bins=bins, color=RISKY_COLOR, alpha=0.55, label="Risky route (treated)", density=True)
    ax.set_xlabel("Propensity score")
    ax.set_ylabel("Density")
    legend = ax.legend(frameon=True)
    legend.get_frame().set_facecolor("white")
    legend.get_frame().set_edgecolor("white")
    sns.despine(ax=ax)
    fig.tight_layout()
    return save_figure(fig, out_path)
