"""Unit tests for the 1:1 NN caliper matcher."""
from __future__ import annotations

import numpy as np

from psm.matching import compute_caliper, match_one_to_one


def test_caliper_matches_formula():
    logit_ps = np.array([-1.0, 0.0, 1.0, 2.0], dtype=float)
    expected = 0.2 * np.std(logit_ps, ddof=1)
    assert compute_caliper(logit_ps, 0.2) == expected


def test_hand_computed_pairs_tiny():
    # Three treated at logit 0, 1, 5; three controls at logit 0.1, 0.9, 10
    # With caliper = 1.0, expected pairs: 0->0.1 (d=0.1), 1->0.9 (d=0.1);
    # 5 has nearest unused control at 10 (d=5.0) which exceeds caliper -> dropped.
    logit_ps = np.array([0.0, 1.0, 5.0, 0.1, 0.9, 10.0])
    treatment = np.array([1, 1, 1, 0, 0, 0])
    caliper = 1.0

    result = match_one_to_one(logit_ps, treatment, caliper, seed=0)

    assert result.n_treated == 3
    assert result.n_matched == 2
    assert result.n_dropped == 1
    pairs = set(zip(result.treated_idx.tolist(), result.control_idx.tolist()))
    assert pairs == {(0, 3), (1, 4)}


def test_no_replacement_forces_disjoint_controls():
    # Two treated at same logit, three controls available. Matcher must not
    # assign the same control twice.
    logit_ps = np.array([0.0, 0.0, 0.05, 0.10, 0.15])
    treatment = np.array([1, 1, 0, 0, 0])
    result = match_one_to_one(logit_ps, treatment, caliper=1.0, seed=42)

    assert result.n_matched == 2
    assert len(set(result.control_idx.tolist())) == 2


def test_zero_caliper_only_exact_ties_match():
    logit_ps = np.array([0.0, 0.0, 0.5])
    treatment = np.array([1, 0, 0])
    result = match_one_to_one(logit_ps, treatment, caliper=0.0, seed=0)

    assert result.n_matched == 1
    assert int(result.control_idx[0]) == 1


def test_seeded_tie_breaking_is_reproducible_and_randomized():
    logit_ps = np.array([0.0, -0.1, 0.1])
    treatment = np.array([1, 0, 0])

    first = match_one_to_one(logit_ps, treatment, caliper=1.0, seed=7)
    second = match_one_to_one(logit_ps, treatment, caliper=1.0, seed=7)
    choices = {
        int(match_one_to_one(logit_ps, treatment, caliper=1.0, seed=seed).control_idx[0])
        for seed in range(20)
    }

    assert int(first.control_idx[0]) == int(second.control_idx[0])
    assert choices == {1, 2}


def test_all_treated_dropped_when_controls_far():
    logit_ps = np.array([0.0, 1.0, 100.0, 101.0])
    treatment = np.array([1, 1, 0, 0])
    result = match_one_to_one(logit_ps, treatment, caliper=0.5, seed=0)

    assert result.n_matched == 0
    assert result.n_dropped == 2


def test_exact_cluster_matching_never_crosses_vehicle():
    logit_ps = np.array([0.0, 0.1, 0.01, 0.11])
    treatment = np.array([1, 1, 0, 0])
    vehicle = np.array([1, 2, 2, 1])
    result = match_one_to_one(logit_ps, treatment, 1.0, seed=0, clusters=vehicle)
    assert all(vehicle[t] == vehicle[c] for t, c in zip(result.treated_idx, result.control_idx))
