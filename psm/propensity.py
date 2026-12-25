"""Unpenalized logistic propensity scores with explicit, auditable design terms."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import linalg
from .config import POST_TREATMENT_VARIABLES
EPS = 1e-6

@dataclass
class PropensityResult:
    pscore: np.ndarray
    logit_pscore: np.ndarray
    coef_table: pd.DataFrame
    summary_text: str
    backend: str
    mcfadden_r2: float
    terms: pd.DataFrame
    dropped_columns: list[str]
    specification: str

def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1.0 - EPS)
    return np.log(p / (1.0 - p))

def design_terms(df: pd.DataFrame, covariates: list[str], specification: str = "defended") -> pd.DataFrame:
    if specification not in ("defended", "pressure", "environment"):
        raise ValueError(f"Unknown specification: {specification}")
    numeric = df[covariates].astype(float).copy()
    if "traffic_index" in numeric:
        numeric["traffic_index_sq"] = numeric["traffic_index"] ** 2
    pressure = "time_window_tightness"
    if pressure in numeric:
        for column, name in (("traffic_index", "traffic_x_pressure"), ("rain", "rain_x_pressure")):
            if column in numeric:
                numeric[name] = numeric[column] * numeric[pressure]
        risk = "driver_risk_propensity_latent"
        if risk in numeric:
            sd = numeric[risk].std()
            standardized = (numeric[risk] - numeric[risk].mean()) / sd if sd > 0 else numeric[risk] * 0
            numeric["risk_x_pressure"] = standardized * numeric[pressure]
    if specification in ("pressure", "environment"):
        for column in (pressure, "dispatch_delay_min"):
            if column in numeric:
                numeric[column + "_sq"] = numeric[column] ** 2
    if specification == "environment" and "rain" in numeric:
        for column in ("traffic_index", "visibility_km"):
            if column in numeric:
                numeric["rain_x_" + column] = numeric["rain"] * numeric[column]
    return numeric

def fit_propensity(df: pd.DataFrame, covariates: list[str], treatment: str,
                   categorical: list[str] | None = None, specification: str = "defended") -> PropensityResult:
    categorical = categorical or []
    bad = POST_TREATMENT_VARIABLES.intersection(covariates + categorical)
    if bad:
        raise ValueError(f"Post-treatment variables cannot enter propensity model: {sorted(bad)}")
    numeric = design_terms(df, covariates, specification)
    design = numeric.copy()
    if categorical:
        design = pd.concat([design, pd.get_dummies(df[categorical].astype("string"), prefix=categorical,
                                                   drop_first=True, dtype=float)], axis=1)
    if not np.isfinite(design.to_numpy()).all():
        raise ValueError("Nonfinite propensity design")
    y = df[treatment].to_numpy(dtype=float)
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("Propensity treatment requires both binary arms")
    # Center/scale for conditioning; this preserves the unpenalized column space.
    centered = (design - design.mean()) / design.std().replace(0, 1)
    # Rank-revealing QR of the actual matrix avoids squaring its condition
    # number. Include the intercept so constant aliases are removed as well.
    full = sm.add_constant(centered.to_numpy(), has_constant="add")
    all_names = ["const", *list(design.columns)]
    _, r, piv = linalg.qr(full, mode="economic", pivoting=True)
    tolerance = max(full.shape) * np.finfo(float).eps * abs(r[0, 0])
    rank = int(np.sum(np.abs(np.diag(r)) > tolerance))
    keep = sorted(piv[:rank])
    fitted_names = [all_names[i] for i in keep]
    dropped = [name for name in all_names if name not in fitted_names]
    X = full[:, keep]
    if np.linalg.matrix_rank(X) != X.shape[1]:
        raise ValueError("Propensity design remains rank deficient")
    result = sm.Logit(y, X).fit(disp=0, maxiter=200)
    if not result.mle_retvals.get("converged", False) or not np.isfinite(result.params).all():
        raise ValueError("Propensity fit failed to converge")
    pscore = np.asarray(result.predict(X))
    coefficients = pd.DataFrame({"variable": fitted_names, "coef": result.params,
                                 "std_err": result.bse, "p_value": result.pvalues,
                                 "ci_lower": result.conf_int()[:, 0], "ci_upper": result.conf_int()[:, 1]})
    return PropensityResult(pscore, logit(pscore), coefficients,
                            str(result.summary()) + "\nDropped aliases: " + repr(dropped),
                            "statsmodels.Logit", float(result.prsquared), numeric, dropped, specification)
