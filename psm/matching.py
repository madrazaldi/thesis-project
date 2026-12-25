"""1:1 nearest-neighbor matching without replacement with a caliper.

Algorithm (thesis Section 3.3.5):

1. Compute caliper delta = mult * SD(logit(e_hat)).
2. Shuffle treated-unit indices using a seeded RNG (reproducible).
3. Sort controls by their logit pscore; maintain a mask of used controls.
4. For each treated unit in shuffled order, expand outward from the sorted
   insertion point, step past already-used controls, and record all nearest
   unused candidates whose |delta-logit| is within the caliper. Exact ties are
   broken with the same seeded RNG. If no such control exists, drop the treated
   unit.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class MatchResult:
    treated_idx: np.ndarray
    control_idx: np.ndarray
    distances: np.ndarray
    caliper: float
    n_treated: int
    n_matched: int
    n_dropped: int


def compute_caliper(logit_pscore: np.ndarray, mult: float = 0.2) -> float:
    return float(mult * np.std(logit_pscore, ddof=1))


def match_one_to_one(
    logit_ps: np.ndarray,
    treatment: np.ndarray,
    caliper: float,
    seed: int,
    clusters: np.ndarray | None = None,
) -> MatchResult:
    logit_ps = np.asarray(logit_ps, dtype=float)
    treatment = np.asarray(treatment, dtype=int)

    if clusters is None:
        clusters = np.zeros(treatment.size, dtype=int)
    clusters = np.asarray(clusters)
    if clusters.shape[0] != treatment.shape[0]:
        raise ValueError("clusters must have one value per observation")

    treated_positions = np.flatnonzero(treatment == 1)
    control_positions = np.flatnonzero(treatment == 0)

    if logit_ps.shape != treatment.shape or not np.isfinite(logit_ps).all():
        raise ValueError("Finite scores and treatment must have identical shapes")
    if not np.isfinite(caliper) or caliper < 0 or not set(np.unique(treatment)).issubset({0, 1}):
        raise ValueError("Invalid caliper or treatment")
    # Index controls within vehicle, preserving the original global treated order
    # and random tie-breaking stream while avoiding scans of other vehicles.
    pools = {}
    for group in np.unique(clusters):
        positions = control_positions[clusters[control_positions] == group]
        positions = positions[np.argsort(logit_ps[positions], kind="stable")]
        pools[group] = (positions, logit_ps[positions], np.zeros(len(positions), dtype=bool))

    rng = np.random.default_rng(seed)
    treated_order = treated_positions.copy()
    rng.shuffle(treated_order)

    matched_treated: list[int] = []
    matched_control: list[int] = []
    distances: list[float] = []

    for t_pos in treated_order:
        sorted_positions, sorted_logits, used = pools[clusters[t_pos]]
        n_ctrl = len(sorted_positions)
        t_logit = logit_ps[t_pos]
        insertion = int(np.searchsorted(sorted_logits, t_logit))

        left = insertion - 1
        right = insertion
        best_dist = caliper  # only accept within caliper
        best_candidates: list[int] = []

        while left >= 0 or right < n_ctrl:
            d_left = (t_logit - sorted_logits[left]) if left >= 0 else np.inf
            d_right = (sorted_logits[right] - t_logit) if right < n_ctrl else np.inf

            if d_left > best_dist and d_right > best_dist:
                break

            if d_right <= d_left:
                if not used[right] and clusters[sorted_positions[right]] == clusters[t_pos] and d_right <= best_dist:
                    if np.isclose(d_right, best_dist, rtol=0.0, atol=1e-12):
                        best_candidates.append(right)
                    else:
                        best_dist = d_right
                        best_candidates = [right]
                right += 1
            else:
                if not used[left] and clusters[sorted_positions[left]] == clusters[t_pos] and d_left <= best_dist:
                    if np.isclose(d_left, best_dist, rtol=0.0, atol=1e-12):
                        best_candidates.append(left)
                    else:
                        best_dist = d_left
                        best_candidates = [left]
                left -= 1

        if best_candidates:
            best_idx = int(rng.choice(best_candidates))
            used[best_idx] = True
            matched_treated.append(int(t_pos))
            matched_control.append(int(sorted_positions[best_idx]))
            distances.append(float(best_dist))

    treated_arr = np.asarray(matched_treated, dtype=int)
    control_arr = np.asarray(matched_control, dtype=int)
    dist_arr = np.asarray(distances, dtype=float)

    return MatchResult(
        treated_idx=treated_arr,
        control_idx=control_arr,
        distances=dist_arr,
        caliper=float(caliper),
        n_treated=int(treated_positions.size),
        n_matched=int(treated_arr.size),
        n_dropped=int(treated_positions.size - treated_arr.size),
    )


def build_matched_frame(df: pd.DataFrame, match_result: MatchResult) -> pd.DataFrame:
    n_pairs = match_result.n_matched
    pair_ids = np.arange(n_pairs, dtype=int)

    treated_rows = df.iloc[match_result.treated_idx].copy()
    treated_rows["pair_id"] = pair_ids
    treated_rows["role"] = "treated"
    treated_rows["match_distance"] = match_result.distances

    control_rows = df.iloc[match_result.control_idx].copy()
    control_rows["pair_id"] = pair_ids
    control_rows["role"] = "control"
    control_rows["match_distance"] = match_result.distances

    matched = pd.concat([treated_rows, control_rows], ignore_index=True)
    return matched.sort_values(["pair_id", "role"]).reset_index(drop=True)
