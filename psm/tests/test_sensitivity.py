"""Unit tests for Rosenbaum bounds."""
from __future__ import annotations

import numpy as np
from scipy import stats

from psm.sensitivity import (
    find_gamma_star,
    rosenbaum_bounds_binary,
    rosenbaum_bounds_continuous,
)


def test_binary_gamma_one_matches_mcnemar_exact():
    rng = np.random.default_rng(0)
    n = 200
    y_t = rng.integers(0, 2, size=n)
    y_c = rng.integers(0, 2, size=n)
    bounds = rosenbaum_bounds_binary(y_t, y_c, gamma_grid=np.array([1.0]))
    b = int(np.sum((y_t == 1) & (y_c == 0)))
    c = int(np.sum((y_t == 0) & (y_c == 1)))
    n_d = b + c
    expected_p = min(1.0, 2.0 * float(stats.binom.sf(max(b, c) - 1, n_d, 0.5)))
    assert abs(float(bounds["p_upper"].iloc[0]) - expected_p) < 1e-10


def test_gamma_star_is_infinite_for_no_signal():
    y_t = np.zeros(100, dtype=int)
    y_c = np.zeros(100, dtype=int)
    bounds = rosenbaum_bounds_binary(y_t, y_c)
    assert find_gamma_star(bounds, alpha=0.05) == 1.0 or np.isinf(find_gamma_star(bounds))


def test_gamma_star_larger_when_effect_stronger():
    # Strong effect -> larger gamma_star than weak effect
    strong_t = np.concatenate([np.ones(90), np.zeros(10)]).astype(int)
    strong_c = np.concatenate([np.zeros(90), np.ones(10)]).astype(int)
    weak_t = np.concatenate([np.ones(55), np.zeros(45)]).astype(int)
    weak_c = np.concatenate([np.zeros(55), np.ones(45)]).astype(int)

    strong_star = find_gamma_star(rosenbaum_bounds_binary(strong_t, strong_c))
    weak_star = find_gamma_star(rosenbaum_bounds_binary(weak_t, weak_c))
    assert strong_star > weak_star


def test_continuous_bounds_monotonic_in_gamma():
    rng = np.random.default_rng(0)
    y_t = rng.normal(loc=0.5, size=300)
    y_c = rng.normal(loc=0.0, size=300)
    bounds = rosenbaum_bounds_continuous(y_t, y_c)
    # p_upper should be monotonically non-decreasing in gamma
    assert np.all(np.diff(bounds["p_upper"].to_numpy()) >= -1e-10)
