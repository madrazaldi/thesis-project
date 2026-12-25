"""Unit tests for propensity-score estimation."""
from __future__ import annotations

import numpy as np
import pandas as pd

from psm.propensity import fit_propensity, logit


def test_logit_clips_extremes():
    p = np.array([0.0, 0.5, 1.0])
    assert np.all(np.isfinite(logit(p)))


def test_propensity_recovers_strong_signal():
    # Strong but non-separable logistic signal -> high McFadden R^2 and
    # pscore monotonic in the predictor.
    rng = np.random.default_rng(0)
    n = 2000
    x = rng.normal(size=n)
    logit_true = 3.0 * x
    p = 1.0 / (1.0 + np.exp(-logit_true))
    t = (rng.uniform(size=n) < p).astype(int)
    df = pd.DataFrame({"x": x, "t": t})
    result = fit_propensity(df, ["x"], "t")
    assert result.mcfadden_r2 > 0.3
    order = np.argsort(x)
    diffs = np.diff(result.pscore[order])
    assert np.all(diffs >= -1e-9)


def test_propensity_rejects_post_treatment_variables():
    df = pd.DataFrame({"t": [0, 1, 0, 1], "crash": [0, 0, 1, 1]})
    import pytest
    with pytest.raises(ValueError, match="Post-treatment"):
        fit_propensity(df, ["crash"], "t")
