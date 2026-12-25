"""Data loading and validation for the CAUSALOG dataset."""
from __future__ import annotations

import json

import pandas as pd
import numpy as np

from .config import (
    COVARIATES,
    CATEGORICAL_COVARIATES,
    DATA_PATH,
    DICTIONARY_PATH,
    OUTCOMES_BINARY,
    OUTCOMES_CONTINUOUS,
    TREATMENT,
)

EXPECTED_ROWS = 96_000
EXPECTED_COLS = 43


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    return df


def load_dictionary() -> dict:
    with DICTIONARY_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def validate(df: pd.DataFrame) -> None:
    if df.shape[0] != EXPECTED_ROWS:
        raise ValueError(f"Expected {EXPECTED_ROWS} rows, got {df.shape[0]}.")
    if df.shape[1] != EXPECTED_COLS:
        raise ValueError(f"Expected {EXPECTED_COLS} cols, got {df.shape[1]}.")

    required = [TREATMENT, *COVARIATES, *CATEGORICAL_COVARIATES, "vehicle_id", *OUTCOMES_BINARY, *OUTCOMES_CONTINUOUS]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    treatment_values = set(df[TREATMENT].unique())
    if not treatment_values.issubset({0, 1}):
        raise ValueError(f"Treatment must be binary 0/1, got {treatment_values}.")

    nulls = df[required].isna().sum()
    nulls = nulls[nulls > 0]
    if not nulls.empty:
        raise ValueError(f"Null values found in treatment/covariates: {nulls.to_dict()}")

    numeric = df.select_dtypes(include="number")
    if not np.isfinite(numeric.to_numpy()).all():
        raise ValueError("Nonfinite numeric input")
    for column in OUTCOMES_BINARY:
        if not set(df[column].unique()).issubset({0, 1}):
            raise ValueError(f"Outcome {column} must be binary")
    if df.duplicated().any():
        raise ValueError("Duplicate source records")
