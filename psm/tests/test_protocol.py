"""Independent checks of scientific safeguards and numerical inference."""
import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from psm import balance, estimation, propensity, design, matching

def test_constant_balance_distinguishes_agreement_from_separation():
    assert balance.smd(np.ones(5), np.ones(5)) == 0
    assert np.isinf(balance.smd(np.ones(5), np.zeros(5)))

def test_alias_removal_preserves_fitted_probabilities():
    rng = np.random.default_rng(21)
    x = rng.normal(size=800)
    y = rng.binomial(1, 1 / (1 + np.exp(-x)))
    df = pd.DataFrame({'x':x, 'copy':2*x + 3, 't':y})
    baseline = propensity.fit_propensity(df, ['x'], 't')
    redundant = propensity.fit_propensity(df, ['x','copy'], 't')
    assert len(redundant.dropped_columns) == 1
    np.testing.assert_allclose(baseline.pscore, redundant.pscore, atol=1e-8)

def test_clustered_paired_se_agrees_with_statsmodels_intercept_regression():
    rng = np.random.default_rng(12)
    groups = np.repeat(np.arange(9), np.arange(3,12))
    differences = rng.normal(size=len(groups)) + groups / 4
    n = len(groups)
    frame = pd.DataFrame({'pair_id':np.r_[np.arange(n),np.arange(n)],
                          'role':['treated']*n+['control']*n, 'vehicle_id':np.r_[groups,groups],
                          'y':np.r_[differences,np.zeros(n)]})
    estimate = estimation.cluster_robust_att(frame, 'y')
    reference = sm.OLS(differences, np.ones((n,1))).fit(cov_type='cluster', cov_kwds={'groups':groups,'use_correction':True})
    assert estimate.meta['se'] == pytest.approx(reference.bse[0])
    assert estimate.point == pytest.approx(reference.params[0])

def test_holm_matches_independent_library():
    from statsmodels.stats.multitest import multipletests
    rng = np.random.default_rng(31)
    n = 200
    frame = pd.DataFrame({'pair_id':np.tile(np.arange(n),2),
                          'role':['treated']*n+['control']*n,
                          'vehicle_id':np.tile(np.repeat(np.arange(20),10),2),
                          't':np.r_[np.ones(n),np.zeros(n)],
                          'crash':rng.binomial(1,.2,2*n), 'near_miss':rng.binomial(1,.5,2*n)})
    results = estimation.estimate_all(frame, frame, 't', ['crash','near_miss'], [])
    rows = results[results.scenario == 'B_matched']
    expected = multipletests(rows.p_value, method='holm')[1]
    np.testing.assert_allclose(rows.holm_p_safety, expected)

def test_design_gate_rejects_transformed_term_imbalance(monkeypatch):
    monkeypatch.setattr(design, 'CATEGORICAL_COVARIATES', ['zone'])
    monkeypatch.setattr(design, 'SUBGROUP_COLUMNS', ('zone',))
    monkeypatch.setattr(design, 'BALANCE_DIAGNOSTICS', ['diagnostic'])
    # Equal raw means but different second moments must not pass.
    x = np.r_[np.tile([-2.,2.],20),np.tile([-1.,1.],20)]
    frame = pd.DataFrame({'route_risky':np.r_[np.ones(40),np.zeros(40)], 'zone':['a']*80, 'diagnostic':np.zeros(80)})
    terms = pd.DataFrame({'x':x,'x_sq':x*x})
    report = design.assess(frame, terms, np.arange(40), np.arange(40,80))
    assert not report.accepted
    assert report.failures['numeric_smd'] > 0

def test_optimized_matcher_agrees_with_brute_force_without_ties():
    rng = np.random.default_rng(123)
    score = rng.normal(size=150)
    treatment = rng.integers(0,2,size=150)
    vehicle = rng.integers(0,5,size=150)
    seed = 51
    order = np.flatnonzero(treatment == 1)
    np.random.default_rng(seed).shuffle(order)
    available = set(np.flatnonzero(treatment == 0))
    expected = []
    for t in order:
        candidates = [c for c in available if vehicle[c] == vehicle[t] and abs(score[t]-score[c]) <= .4]
        if candidates:
            c = min(candidates, key=lambda c:abs(score[t]-score[c]))
            expected.append((t,c)); available.remove(c)
    result = matching.match_one_to_one(score,treatment,.4,seed,vehicle)
    assert list(zip(result.treated_idx,result.control_idx)) == expected
