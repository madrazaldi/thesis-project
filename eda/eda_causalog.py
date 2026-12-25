#!/usr/bin/env python3
"""Exploratory data analysis for the CAUSALOG synthetic urban logistics data."""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
import textwrap
from pathlib import Path


REQUIRED_PACKAGES = {
    "pandas": "pandas",
    "numpy": "numpy",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
    "scipy": "scipy",
    "PIL": "Pillow",
}


def ensure_dependencies() -> None:
    """Install missing plotting and statistics dependencies quietly."""
    missing = []
    for module_name, package_name in REQUIRED_PACKAGES.items():
        try:
            importlib.import_module(module_name)
        except ImportError:
            missing.append(package_name)

    if missing:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "--quiet", *missing]
        )


ensure_dependencies()

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "causalog_synthetic_urban_logistics.csv"
DICTIONARY_PATH = ROOT / "causalog_full_data_dictionary_v2.json"
EDA_DIR = ROOT / "eda"
FIGURE_DIR = EDA_DIR / "figures"
FIGURE_DPI = 300


SAFE_COLOR = "#378ADD"
RISKY_COLOR = "#D85A30"
MUTED_PALETTE = {0: SAFE_COLOR, 1: RISKY_COLOR, "Safe route": SAFE_COLOR, "Risky route": RISKY_COLOR}
ROUTE_ORDER = ["Safe route", "Risky route"]
DISPLAY_LABELS = {
    "driver_risk_propensity_latent": "Driver risk propensity",
    "time_window_tightness": "Schedule pressure",
    "maintenance_latent": "Maintenance condition",
    "road_risk_index": "Road risk index",
    "traffic_index": "Traffic index",
    "dispatch_delay_min": "Dispatch delay",
}
HEATMAP_LABELS = {
    "route_risky": "risky route",
    "crash": "crash",
    "near_miss": "near miss",
    "lateness_min": "lateness",
    "fuel_liters": "fuel",
    "driver_risk_propensity_latent": "driver risk",
    "driver_skill_latent": "driver skill",
    "time_window_tightness": "schedule pressure",
    "dispatch_delay_min": "dispatch delay",
    "maintenance_latent": "maintenance",
    "road_risk_index": "road risk",
    "traffic_index": "traffic",
    "rain_intensity": "rain intensity",
    "visibility_km": "visibility",
}


def save_rgb_figure(fig: plt.Figure, out_path: Path) -> None:
    """Save a white-background RGB PNG that embeds cleanly in LaTeX/PDF viewers."""
    fig.savefig(
        out_path,
        dpi=FIGURE_DPI,
        bbox_inches="tight",
        facecolor="white",
        transparent=False,
    )
    plt.close(fig)
    with Image.open(out_path) as image:
        image.convert("RGB").save(out_path, optimize=True)


def short_label(text: str, width: int = 28) -> str:
    return textwrap.fill(text, width=width)


def load_variable_dictionary() -> dict:
    with DICTIONARY_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def variable_label(data_dictionary: dict, name: str) -> str:
    info = data_dictionary.get("variables", {}).get(name, {})
    return info.get("description", name.replace("_", " ").title())


def save_summary_statistics(df: pd.DataFrame, data_dictionary: dict) -> None:
    numeric_summary = df.describe(include=[np.number]).T.reset_index()
    numeric_summary = numeric_summary.rename(columns={"index": "variable"})

    variables = data_dictionary.get("variables", {})
    numeric_summary.insert(
        1,
        "description",
        numeric_summary["variable"].map(lambda col: variables.get(col, {}).get("description", "")),
    )
    numeric_summary.insert(
        2,
        "unit",
        numeric_summary["variable"].map(lambda col: variables.get(col, {}).get("unit", variables.get(col, {}).get("value", ""))),
    )
    numeric_summary.to_csv(EDA_DIR / "summary_statistics.csv", index=False)


def print_required_diagnostics(df: pd.DataFrame) -> None:
    print("Dataset shape:")
    print(df.shape)
    print("\nColumn names:")
    print(list(df.columns))
    print("\nData types:")
    print(df.dtypes)
    print("\nMissing value counts:")
    print(df.isna().sum())

    print("\nNumeric summary statistics:")
    print(df.describe(include=[np.number]))

    binary_variables = [
        "crash",
        "near_miss",
        "route_risky",
        "eco_mode",
        "rain",
        "compatibility_violation",
    ]
    print("\nEvent rates for binary variables:")
    for col in binary_variables:
        print(f"{col}: {df[col].mean():.4f} ({df[col].mean() * 100:.2f}%)")

    categorical_variables = ["vehicle_type", "commodity_type", "traffic_state"]
    print("\nValue counts for categorical variables:")
    for col in categorical_variables:
        print(f"\n{col}:")
        print(df[col].value_counts(dropna=False))


def figure_1_outcomes_by_route(df: pd.DataFrame) -> Path:
    metrics = {
        "Crash rate": "crash",
        "Near-miss rate": "near_miss",
        "On-time rate": "on_time",
    }
    plot_data = (
        df.groupby("route_risky")[list(metrics.values())]
        .mean()
        .rename(columns={value: key for key, value in metrics.items()})
        .reset_index()
        .melt(id_vars="route_risky", var_name="Metric", value_name="Rate")
    )
    plot_data["Route choice"] = plot_data["route_risky"].map(
        {0: "Safe route", 1: "Risky route"}
    )

    fig, ax = plt.subplots(figsize=(7.1, 3.8))
    sns.barplot(
        data=plot_data,
        x="Metric",
        y="Rate",
        hue="Route choice",
        palette=MUTED_PALETTE,
        ax=ax,
    )
    ax.set_xlabel("")
    ax.set_ylabel("Rate (%)")
    ax.set_ylim(0, max(plot_data["Rate"].max() * 1.25, 0.05))
    ax.yaxis.set_major_formatter(lambda value, _: f"{value * 100:.0f}")

    for container in ax.containers:
        ax.bar_label(
            container,
            labels=[f"{bar.get_height() * 100:.1f}%" for bar in container],
            padding=3,
            fontsize=8,
        )

    legend = ax.legend(title="", loc="upper right", frameon=True, ncol=2)
    legend.get_frame().set_facecolor("white")
    legend.get_frame().set_edgecolor("white")
    sns.despine(ax=ax)
    fig.tight_layout()
    out_path = FIGURE_DIR / "fig1_outcome_by_route.png"
    save_rgb_figure(fig, out_path)
    return out_path


def figure_2_confounder_distributions(df: pd.DataFrame, data_dictionary: dict) -> Path:
    variables = [
        "driver_risk_propensity_latent",
        "time_window_tightness",
        "maintenance_latent",
        "road_risk_index",
        "traffic_index",
        "dispatch_delay_min",
    ]
    plot_df = df.copy()
    plot_df["Route choice"] = plot_df["route_risky"].map({0: "Safe route", 1: "Risky route"})

    fig, axes = plt.subplots(2, 3, figsize=(7.4, 4.9))
    axes = axes.ravel()
    for ax, col in zip(axes, variables):
        sns.violinplot(
            data=plot_df,
            x="Route choice",
            y=col,
            hue="Route choice",
            palette=MUTED_PALETTE,
            inner="quartile",
            cut=0,
            linewidth=0.9,
            order=ROUTE_ORDER,
            hue_order=ROUTE_ORDER,
            ax=ax,
            legend=False,
        )
        strip_sample = pd.concat(
            [
                plot_df.loc[plot_df["Route choice"] == route_label].sample(
                    min((plot_df["Route choice"] == route_label).sum(), 350),
                    random_state=42,
                )
                for route_label in ["Safe route", "Risky route"]
            ],
            ignore_index=True,
        )
        sns.stripplot(
            data=strip_sample,
            x="Route choice",
            y=col,
            hue="Route choice",
            palette=MUTED_PALETTE,
            order=ROUTE_ORDER,
            hue_order=ROUTE_ORDER,
            dodge=False,
            alpha=0.12,
            size=0.9,
            jitter=0.22,
            ax=ax,
            legend=False,
        )
        ax.set_title(DISPLAY_LABELS.get(col, short_label(variable_label(data_dictionary, col), 26)), fontsize=8)
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.tick_params(axis="x", labelsize=7)
        ax.tick_params(axis="y", labelsize=6.5)

    fig.tight_layout(w_pad=1.0, h_pad=1.0)
    out_path = FIGURE_DIR / "fig2_confounder_distributions.png"
    save_rgb_figure(fig, out_path)
    return out_path


def figure_3_correlation_heatmap(df: pd.DataFrame) -> Path:
    heatmap_variables = [
        "route_risky",
        "crash",
        "near_miss",
        "lateness_min",
        "fuel_liters",
        "driver_risk_propensity_latent",
        "driver_skill_latent",
        "time_window_tightness",
        "dispatch_delay_min",
        "maintenance_latent",
        "road_risk_index",
        "traffic_index",
        "rain_intensity",
        "visibility_km",
    ]
    numeric_df = df[[col for col in heatmap_variables if col in df.columns]]
    corr = numeric_df.corr(method="pearson")
    mask = np.triu(np.ones_like(corr, dtype=bool))

    fig, ax = plt.subplots(figsize=(7.4, 6.5))
    sns.heatmap(
        corr,
        mask=mask,
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        center=0,
        annot=True,
        fmt=".2f",
        annot_kws={"fontsize": 5.2},
        linewidths=0.25,
        cbar_kws={"label": "Pearson correlation", "shrink": 0.82},
        ax=ax,
    )
    ax.set_xticklabels([HEATMAP_LABELS.get(label.get_text(), label.get_text().replace("_", " ")) for label in ax.get_xticklabels()])
    ax.set_yticklabels([HEATMAP_LABELS.get(label.get_text(), label.get_text().replace("_", " ")) for label in ax.get_yticklabels()])
    ax.tick_params(axis="x", labelrotation=55, labelsize=6.2)
    ax.tick_params(axis="y", labelsize=6.2)
    fig.tight_layout()
    out_path = FIGURE_DIR / "fig3_correlation_heatmap.png"
    save_rgb_figure(fig, out_path)
    return out_path


def figure_4_crash_by_traffic_and_rain(df: pd.DataFrame) -> Path:
    traffic_order = ["low", "medium", "high"]
    crash_rates = (
        df.groupby(["traffic_state", "rain"], observed=False)["crash"]
        .mean()
        .mul(100)
        .reset_index(name="Crash rate (%)")
    )
    crash_rates["Rain"] = crash_rates["rain"].map({0: "No rain", 1: "Rain"})

    fig, ax = plt.subplots(figsize=(7.1, 3.8))
    sns.barplot(
        data=crash_rates,
        x="traffic_state",
        y="Crash rate (%)",
        hue="Rain",
        order=traffic_order,
        palette={0: SAFE_COLOR, 1: RISKY_COLOR, "No rain": SAFE_COLOR, "Rain": RISKY_COLOR},
        ax=ax,
    )
    ax.set_xlabel("Traffic state")
    ax.set_ylabel("Crash rate (%)")
    for container in ax.containers:
        ax.bar_label(
            container,
            labels=[f"{bar.get_height():.2f}%" for bar in container],
            padding=3,
            fontsize=8,
        )
    legend = ax.legend(title="", frameon=True)
    legend.get_frame().set_facecolor("white")
    legend.get_frame().set_edgecolor("white")
    sns.despine(ax=ax)
    fig.tight_layout()
    out_path = FIGURE_DIR / "fig4_crash_by_traffic_rain.png"
    save_rgb_figure(fig, out_path)
    return out_path


def figure_5_selection_bias_motivation(df: pd.DataFrame) -> Path:
    col = "driver_risk_propensity_latent"
    safe = df.loc[df["route_risky"] == 0, col]
    risky = df.loc[df["route_risky"] == 1, col]
    safe_mean = safe.mean()
    risky_mean = risky.mean()
    mean_diff = risky_mean - safe_mean
    t_result = stats.ttest_ind(risky, safe, equal_var=False)
    p_text = "p < 0.001" if t_result.pvalue < 0.001 else f"p = {t_result.pvalue:.3f}"

    fig, ax = plt.subplots(figsize=(7.1, 3.8))
    sns.kdeplot(safe, fill=True, alpha=0.28, linewidth=2, color=SAFE_COLOR, label="Safe route", ax=ax)
    sns.kdeplot(risky, fill=True, alpha=0.28, linewidth=2, color=RISKY_COLOR, label="Risky route", ax=ax)
    ax.axvline(safe_mean, color=SAFE_COLOR, linestyle="--", linewidth=1.6)
    ax.axvline(risky_mean, color=RISKY_COLOR, linestyle="--", linewidth=1.6)
    ax.set_xlabel("Driver risk propensity (latent index)")
    ax.set_ylabel("Density")
    annotation = f"Mean difference = {mean_diff:.2f}; {p_text}"
    ax.text(
        0.03,
        0.94,
        annotation,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#555555", "alpha": 0.94},
    )
    legend = ax.legend(title="", frameon=True)
    legend.get_frame().set_facecolor("white")
    legend.get_frame().set_edgecolor("white")
    sns.despine(ax=ax)
    fig.tight_layout()
    out_path = FIGURE_DIR / "fig5_selection_bias_motivation.png"
    save_rgb_figure(fig, out_path)
    return out_path


def main() -> None:
    sns.set_theme(style="whitegrid", context="paper", font_scale=0.95)
    plt.rcParams.update(
        {
            "axes.titlesize": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "font.family": "DejaVu Sans",
        }
    )
    EDA_DIR.mkdir(exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    data_dictionary = load_variable_dictionary()

    print_required_diagnostics(df)
    save_summary_statistics(df, data_dictionary)

    saved_figures = [
        figure_1_outcomes_by_route(df),
        figure_2_confounder_distributions(df, data_dictionary),
        figure_3_correlation_heatmap(df),
        figure_4_crash_by_traffic_and_rain(df),
        figure_5_selection_bias_motivation(df),
    ]

    print(f"\nEDA complete. {len(saved_figures)} figures saved to eda/figures/.")


if __name__ == "__main__":
    main()
