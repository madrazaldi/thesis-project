"""Unit tests for ATT and supplemental effect estimators."""
from __future__ import annotations

import pandas as pd

from psm.estimation import (
    att_binary,
    cluster_robust_att,
    estimate_all,
    paired_binary_or,
)


def _matched_fixture() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "pair_id": [0, 0, 1, 1, 2, 2],
            "role": ["treated", "control", "treated", "control", "treated", "control"],
            "route_risky": [1, 0, 1, 0, 1, 0],
            "crash": [1, 0, 0, 1, 1, 1],
            "lateness_min": [3.0, 1.0, 4.0, 6.0, 5.0, 2.0],
            "vehicle_id": [1, 1, 2, 2, 3, 3],
        }
    )


def test_binary_att_is_paired_risk_difference():
    matched = _matched_fixture()

    assert att_binary(matched, "crash") == 0.0
    assert paired_binary_or(matched, "crash") == 1.0


def test_clustered_binary_att_reports_risk_difference_scale():
    matched = _matched_fixture()

    estimate = cluster_robust_att(matched, "crash")

    assert estimate.scale == "risk_diff"
    assert estimate.point == 0.0
    assert estimate.meta["method"] == "vehicle_cluster_robust_paired_difference"
    assert estimate.meta["n_clusters"] == 3


def test_estimate_all_includes_clustered_binary_and_continuous_att():
    matched = _matched_fixture()
    full = matched.drop(columns=["pair_id", "role"]).copy()

    estimates = estimate_all(
        matched=matched,
        full_df=full,
        treatment="route_risky",
        outcomes_binary=["crash"],
        outcomes_continuous=["lateness_min"],
    )

    binary_scales = set(estimates.loc[estimates["outcome"] == "crash", "scale"])
    continuous_scales = set(estimates.loc[estimates["outcome"] == "lateness_min", "scale"])

    assert binary_scales == {"risk_diff"}
    assert continuous_scales == {"mean_diff"}
