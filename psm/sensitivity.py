"""Rosenbaum sensitivity bounds for matched-pair tests (thesis Section 3.4.4).

For Gamma >= 1, Rosenbaum's bounds give the worst-case p-value under an
unobserved binary confounder U such that the odds of treatment for two units
with the same observed covariates differ by at most Gamma.

Binary outcomes use doubled one-sided binomial bounds capped at one, with
exact McNemar at Gamma=1. Continuous outcomes exclude zero differences, average
tied absolute ranks, and use a normal approximation to doubled one-sided
Wilcoxon bounds. These pair-conditioned diagnostics do not account for the
within-vehicle dependence handled by the primary ATT analysis.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .config import (
    GAMMA_GRID_START,
    GAMMA_GRID_STEP,
    GAMMA_GRID_STOP,
)


def default_gamma_grid() -> np.ndarray:
    return np.arange(GAMMA_GRID_START, GAMMA_GRID_STOP, GAMMA_GRID_STEP)


def _p_tilt(gamma: float) -> float:
    return gamma / (1.0 + gamma)


def rosenbaum_bounds_binary(
    y_treated: np.ndarray,
    y_control: np.ndarray,
    gamma_grid: np.ndarray | None = None,
) -> pd.DataFrame:
    y_t = np.asarray(y_treated, dtype=int)
    y_c = np.asarray(y_control, dtype=int)
    b = int(np.sum((y_t == 1) & (y_c == 0)))
    c = int(np.sum((y_t == 0) & (y_c == 1)))
    n_d = b + c

    if gamma_grid is None:
        gamma_grid = default_gamma_grid()

    observed = max(b, c)

    rows = []
    for gamma in gamma_grid:
        p_plus = _p_tilt(gamma)
        p_minus = 1.0 - p_plus
        if n_d == 0:
            p_upper = 1.0
            p_lower = 1.0
        else:
            # adverse tilt: use p_plus (larger) when observed == b >= c
            # (Gamma-tilt increases the chance of a "+" discordant pair);
            # at Gamma=1 p_plus == p_minus == 0.5 so both equal the exact
            # McNemar p-value.
            p_upper = min(1.0, 2.0 * float(stats.binom.sf(observed - 1, n_d, p_plus)))
            p_lower = min(1.0, 2.0 * float(stats.binom.sf(observed - 1, n_d, p_minus)))
        rows.append(
            {
                "gamma": float(gamma),
                "b_plus": b,
                "c_minus": c,
                "n_discordant": n_d,
                "direction": "b_gt_c" if b >= c else "c_gt_b",
                "p_upper": p_upper,
                "p_lower": p_lower,
            }
        )
    return pd.DataFrame(rows)


def rosenbaum_bounds_continuous(
    y_treated: np.ndarray,
    y_control: np.ndarray,
    gamma_grid: np.ndarray | None = None,
) -> pd.DataFrame:
    diffs = np.asarray(y_treated, dtype=float) - np.asarray(y_control, dtype=float)
    nonzero = diffs[diffs != 0]
    abs_diffs = np.abs(nonzero)
    ranks = stats.rankdata(abs_diffs, method="average")
    signs = np.sign(nonzero)
    t_plus = float(np.sum(ranks[signs > 0]))
    sum_q = float(np.sum(ranks))
    sum_q2 = float(np.sum(ranks ** 2))
    null_mean = sum_q / 2.0
    direction_up = t_plus >= null_mean

    if gamma_grid is None:
        gamma_grid = default_gamma_grid()

    rows = []
    for gamma in gamma_grid:
        p_plus = _p_tilt(gamma)
        p_minus = 1.0 - p_plus

        mu_plus_tilt = sum_q * p_plus
        var_plus_tilt = sum_q2 * p_plus * (1.0 - p_plus)
        mu_minus_tilt = sum_q * p_minus
        var_minus_tilt = sum_q2 * p_minus * (1.0 - p_minus)

        if var_plus_tilt <= 0 or var_minus_tilt <= 0:
            p_upper = 1.0
            p_lower = 1.0
        elif direction_up:
            # observed effect raises Y -> adverse tilt uses p_plus
            z_adv = (t_plus - mu_plus_tilt) / np.sqrt(var_plus_tilt)
            z_fav = (t_plus - mu_minus_tilt) / np.sqrt(var_minus_tilt)
            p_upper = min(1.0, 2.0 * float(stats.norm.sf(z_adv)))
            p_lower = min(1.0, 2.0 * float(stats.norm.sf(z_fav)))
        else:
            # observed effect lowers Y -> adverse tilt uses p_minus,
            # test on lower tail
            z_adv = (t_plus - mu_minus_tilt) / np.sqrt(var_minus_tilt)
            z_fav = (t_plus - mu_plus_tilt) / np.sqrt(var_plus_tilt)
            p_upper = min(1.0, 2.0 * float(stats.norm.cdf(z_adv)))
            p_lower = min(1.0, 2.0 * float(stats.norm.cdf(z_fav)))

        rows.append(
            {
                "gamma": float(gamma),
                "t_plus": t_plus,
                "n_nonzero": int(nonzero.size),
                "direction": "upper" if direction_up else "lower",
                "p_upper": p_upper,
                "p_lower": p_lower,
            }
        )
    return pd.DataFrame(rows)


def find_gamma_star(bounds: pd.DataFrame, alpha: float = 0.05) -> float:
    failing = bounds.loc[bounds["p_upper"] > alpha, "gamma"]
    if failing.empty:
        return float("inf")
    return float(failing.iloc[0])
