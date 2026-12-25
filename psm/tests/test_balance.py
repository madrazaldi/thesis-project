"""Unit tests for SMD computation."""
from __future__ import annotations

import numpy as np
import pandas as pd

from psm.balance import balance_table, categorical_level_balance, smd


def test_smd_known_values():
    x1 = np.array([1.0, 1.0, 1.0, 1.0, 1.0])  # mean 1, var 0
    x0 = np.array([0.0, 0.0, 0.0, 0.0, 0.0])  # mean 0, var 0
    # Unequal constant groups are maximally imbalanced, never silently accepted.
    assert np.isinf(smd(x1, x0))


def test_smd_unit_mean_difference_unit_variance():
    rng = np.random.default_rng(0)
    x1 = rng.normal(loc=1.0, scale=1.0, size=10_000)
    x0 = rng.normal(loc=0.0, scale=1.0, size=10_000)
    assert abs(smd(x1, x0) - 1.0) < 0.05


def test_smd_sign_positive_when_treated_larger():
    x1 = np.array([2.0, 3.0, 4.0])
    x0 = np.array([0.0, 1.0, 2.0])
    assert smd(x1, x0) > 0


def test_balance_table_shape():
    rng = np.random.default_rng(1)
    df = pd.DataFrame(
        {
            "t": rng.integers(0, 2, size=200),
            "x1": rng.normal(size=200),
            "x2": rng.normal(size=200),
        }
    )
    table = balance_table(df, ["x1", "x2"], "t")
    assert list(table["covariate"]) == ["x1", "x2"]
    assert set(table.columns) >= {"covariate", "mean_treated", "mean_control", "smd"}
    assert set(table.columns) >= {"variance_ratio", "ks_distance"}


def test_categorical_balance_reports_each_level():
    df = pd.DataFrame({"t": [1, 1, 0, 0], "state": ["a", "b", "a", "b"]})
    result = categorical_level_balance(df, ["state"], "t")
    assert set(result["level"]) == {"a", "b"}
