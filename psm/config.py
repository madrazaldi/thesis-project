"""Central configuration for the PSM pipeline.

Single source of truth for paths, covariates, seeds, and hyperparameters so
analysis choices are reproducible and discoverable.
"""
from __future__ import annotations

from pathlib import Path

SEED: int = 20260424

ROOT: Path = Path(__file__).resolve().parents[1]
DATA_PATH: Path = ROOT / "causalog_synthetic_urban_logistics.csv"
DICTIONARY_PATH: Path = ROOT / "causalog_full_data_dictionary_v2.json"
PSM_DIR: Path = ROOT / "psm"
RESULTS_DIR: Path = PSM_DIR / "results"
FIGURES_DIR: Path = PSM_DIR / "figures"

TREATMENT: str = "route_risky"
OUTCOMES_BINARY: list[str] = ["crash", "near_miss"]
OUTCOMES_CONTINUOUS: list[str] = ["lateness_min", "fuel_liters"]
MODERATOR: str = "driver_risk_propensity_latent"

COVARIATES: list[str] = [
    "driver_risk_propensity_latent",
    "driver_skill_latent",
    "time_window_tightness",
    "maintenance_latent",
    "rain",
    "rain_intensity",
    "visibility_km",
    "traffic_index",
    "dispatch_delay_min",
    "compatibility_violation",
    "demand_size",
    "service_time_min",
    "temperature_c",
    "event_indicator",
    "eco_mode",
]

CATEGORICAL_COVARIATES: list[str] = ["date", "zone", "dow", "hour", "commodity_type", "traffic_state"]
CLUSTER: str = "vehicle_id"
BALANCE_DIAGNOSTICS: list[str] = ["intersection_density", "speed_limit_kmph", "road_grade_index", "road_risk_index", "roadworks_indicator"]
POST_TREATMENT_VARIABLES: set[str] = {
    "distance_km", "avg_speed_kmph", "travel_time_min", "harsh_events",
    "fuel_liters", "co2_kg", "risk_score", "near_miss", "crash",
    "lateness_min", "on_time",
}

CALIPER_MULT: float = 0.2

GAMMA_GRID_START: float = 1.0
GAMMA_GRID_STOP: float = 3.01
GAMMA_GRID_STEP: float = 0.05

SMD_THRESHOLD: float = 0.1

FIGURE_DPI: int = 300
# Printed text width of the thesis page (A4 with 4 cm and 3 cm side margins),
# so figures are drawn at the size they appear and their fonts print as set.
FIGURE_WIDTH: float = 5.5
SAFE_COLOR: str = "#378ADD"
RISKY_COLOR: str = "#D85A30"

SPECIFICATIONS: tuple[str, ...] = ("defended", "pressure", "environment")
MATCHING_SEEDS: tuple[int, ...] = tuple(range(SEED, SEED + 5))
VARIANCE_RATIO_LIMITS: tuple[float, float] = (0.8, 1.25)
KS_THRESHOLD: float = 0.1
SUBGROUP_MIN_ARM: int = 2
SUBGROUP_COLUMNS: tuple[str, ...] = ("vehicle_id", "zone", "traffic_state")
