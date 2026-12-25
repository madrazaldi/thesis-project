"""Heterogeneous treatment effects via T x Z interaction model (thesis Section 3.4.3).

Fits logit(P(Y=1)) = alpha + tau*T + gamma*Z + delta*(T*Z) on the matched
sample for binary outcomes and OLS for continuous outcomes. Coefficient delta
captures how the treatment effect shifts with the moderator Z (driver risk
propensity).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
from scipy import stats

from .config import FIGURE_WIDTH, RISKY_COLOR, SAFE_COLOR
from .plotting import save_figure


@dataclass
class InteractionResult:
    outcome: str
    kind: str
    moderator: str
    coef_table: pd.DataFrame
    tau: float
    delta: float
    delta_p_value: float
    summary_text: str
    marginal_effects: pd.DataFrame


def fit_interaction(
    matched: pd.DataFrame,
    outcome: str,
    kind: str,
    treatment: str,
    moderator: str,
) -> InteractionResult:
    df = matched.copy()
    t = df[treatment].to_numpy(dtype=float)
    z_raw = df[moderator].to_numpy(dtype=float)
    z = (z_raw - np.mean(z_raw)) / np.std(z_raw, ddof=1)
    tz = t * z

    X = np.column_stack([np.ones_like(t), t, z, tz])
    names = ["const", f"T={treatment}", f"Z={moderator}", f"T*Z"]
    y = df[outcome].to_numpy(dtype=float)

    if kind == "binary":
        result = sm.Logit(y.astype(int), X).fit(disp=0, maxiter=200, cov_type="cluster", cov_kwds={"groups": df["vehicle_id"].to_numpy(), "use_correction": True})
    elif kind == "continuous":
        result = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": df["vehicle_id"].to_numpy(), "use_correction": True})
    else:
        raise ValueError(f"kind must be 'binary' or 'continuous', got {kind}")

    coef_table = pd.DataFrame(
        {
            "term": names,
            "coef": result.params,
            "std_err": result.bse,
            "z_or_t": result.tvalues,
            "p_value": result.pvalues,
            "ci_lower": result.conf_int()[:, 0],
            "ci_upper": result.conf_int()[:, 1],
        }
    )

    covariance = np.asarray(result.cov_params())
    critical = float(stats.t.ppf(0.975, df=df["vehicle_id"].nunique() - 1))
    marginal_rows = []
    for z_value in (-2.0, -1.0, 0.0, 1.0, 2.0):
        x0 = np.array([1.0, 0.0, z_value, 0.0])
        x1 = np.array([1.0, 1.0, z_value, z_value])
        if kind == "binary":
            y0 = float(1.0 / (1.0 + np.exp(-x0 @ result.params)))
            y1 = float(1.0 / (1.0 + np.exp(-x1 @ result.params)))
            gradient = y1 * (1 - y1) * x1 - y0 * (1 - y0) * x0
        else:
            y0 = float(x0 @ result.params)
            y1 = float(x1 @ result.params)
            gradient = x1 - x0
        effect = y1 - y0
        se = float(np.sqrt(gradient @ covariance @ gradient))
        marginal_rows.append({"moderator_sd": z_value, "effect": effect, "ci_low": effect - critical * se, "ci_high": effect + critical * se})

    return InteractionResult(
        outcome=outcome,
        kind=kind,
        moderator=moderator,
        coef_table=coef_table,
        tau=float(result.params[1]),
        delta=float(result.params[3]),
        delta_p_value=float(result.pvalues[3]),
        summary_text=str(result.summary()),
        marginal_effects=pd.DataFrame(marginal_rows),
    )


def plot_moderated_effect(
    matched: pd.DataFrame,
    outcome: str,
    treatment: str,
    moderator: str,
    out_path: Path,
    n_bins: int = 5,
) -> Path:
    effects = fit_interaction(matched, outcome, "binary", treatment, moderator).marginal_effects
    # Plot in percentage points, the scale used for binary effects in the text.
    points = 100 * effects[["effect", "ci_low", "ci_high"]]
    fig, ax = plt.subplots(figsize=(FIGURE_WIDTH, 3.0))
    ax.plot(effects["moderator_sd"], points["effect"], "-o", color=RISKY_COLOR, linewidth=1.6)
    ax.fill_between(effects["moderator_sd"], points["ci_low"], points["ci_high"], color=RISKY_COLOR, alpha=.2)
    ax.axhline(0, color="#666666", linewidth=.8)
    ax.set_xlabel(f"Standardized {moderator.replace('_latent', '').replace('_', ' ')} (SD units)")
    ax.set_ylabel(f"Marginal {outcome.replace('_', ' ')}-risk difference (pp)")
    sns.despine(ax=ax)
    fig.tight_layout()
    return save_figure(fig, out_path)
