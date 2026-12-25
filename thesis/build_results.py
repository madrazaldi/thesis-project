"""Generate manuscript tables, macros, and publication-grade figures from a verified PSM run."""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, FuncFormatter
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from psm.config import (  # noqa: E402
    CATEGORICAL_COVARIATES,
    COVARIATES,
    DATA_PATH,
    FIGURE_WIDTH,
    RISKY_COLOR,
    SAFE_COLOR,
    TREATMENT,
)
from psm.plotting import apply_style, use_decimal_comma  # noqa: E402
from psm.propensity import design_terms  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = ROOT / 'psm/results'
TABLES = HERE / 'tables'
FIGURES = HERE / 'figures'

SPEC_LABELS = {'defended': 'Baseline', 'pressure': 'Pressure', 'environment': 'Environment'}
GROUP_LABELS = {'vehicle_id': 'Vehicle', 'zone': 'Zone', 'traffic_state': 'Traffic state'}

# Human-readable labels for figures (Unicode) and LaTeX tables.
PLOT_LABELS = {
    'driver_risk_propensity_latent': 'Driver risk propensity',
    'driver_skill_latent': 'Driver skill',
    'time_window_tightness': 'Schedule pressure',
    'maintenance_latent': 'Vehicle maintenance',
    'rain': 'Rain indicator',
    'rain_intensity': 'Rain intensity',
    'visibility_km': 'Visibility (km)',
    'traffic_index': 'Traffic index',
    'dispatch_delay_min': 'Dispatch delay (min)',
    'compatibility_violation': 'Compatibility violation',
    'demand_size': 'Demand size',
    'service_time_min': 'Service time (min)',
    'temperature_c': 'Temperature (°C)',
    'event_indicator': 'Special event',
    'eco_mode': 'Eco mode',
    'traffic_index_sq': 'Traffic index²',
    'traffic_x_pressure': 'Traffic × pressure',
    'rain_x_pressure': 'Rain × pressure',
    'risk_x_pressure': 'Driver risk × pressure',
}

TEX_LABELS = {
    'driver_risk_propensity_latent': 'Driver risk propensity (latent)',
    'driver_skill_latent': 'Driver skill (latent)',
    'time_window_tightness': 'Schedule pressure',
    'maintenance_latent': 'Vehicle maintenance (latent)',
    'rain': 'Rain indicator',
    'rain_intensity': 'Rain intensity',
    'visibility_km': 'Visibility (km)',
    'traffic_index': 'Traffic index',
    'dispatch_delay_min': 'Dispatch delay (min)',
    'compatibility_violation': 'Compatibility violation',
    'demand_size': 'Demand size',
    'service_time_min': 'Service time (min)',
    'temperature_c': r'Temperature ($^\circ$C)',
    'event_indicator': 'Special event indicator',
    'eco_mode': 'Eco mode',
    'traffic_index_sq': r'Traffic index$^2$',
    'traffic_x_pressure': r'Traffic $\times$ schedule pressure',
    'rain_x_pressure': r'Rain $\times$ schedule pressure',
    'risk_x_pressure': r'Driver risk $\times$ schedule pressure',
    'intersection_density': 'Intersection density',
    'speed_limit_kmph': 'Speed limit (km/h)',
    'road_grade_index': 'Road grade index',
    'road_risk_index': 'Road risk index',
    'roadworks_indicator': 'Roadworks indicator',
    'traffic_state_medium': 'Traffic state: medium (vs.\\ high)',
    'traffic_state_low': 'Traffic state: low (vs.\\ high)',
}


def escaped(s: object) -> str:
    return str(s).replace('_', r'\_').replace('%', r'\%').replace('&', r'\&')


def tex_label(var: str) -> str:
    if var in TEX_LABELS:
        return TEX_LABELS[var]
    if var.startswith('zone_'):
        return f'Zone {var.split("_", 1)[1]} (vs.\\ Zone 1)'
    if var.startswith('hour_'):
        return f'Hour {var.split("_", 1)[1]} (vs.\\ Hour 10)'
    return r'\var{' + escaped(var) + '}'


def fmt(x: float, digits: int = 3) -> str:
    text = f'{float(x):.{digits}f}'
    if float(text) == 0:
        text = text.lstrip('-')
    return text.replace('.', r'{,}').replace('-', r'\ensuremath{-}')


def fmt_p(p: float) -> str:
    p = float(p)
    if p < 0.001:
        return r'$< 0{,}001$'
    return fmt(p, 3)


def count(x: object) -> str:
    return f'{int(x):,}'.replace(',', '.')


def _dec_comma_fmt(digits: int):
    def _formatter(val: float, _pos: int | None = None) -> str:
        text = f'{val:.{digits}f}'
        if float(text) == 0:
            text = text.lstrip('-')
        return text.replace('.', ',').replace('-', '\u2212')
    return FuncFormatter(_formatter)


def table(
    name: str,
    caption: str,
    label: str,
    headers: list[str],
    rows: list[list[object]],
    widths: str | None = None,
    long: bool = False,
    font: str = r'\small',
    note: str | None = None,
) -> None:
    spec = widths or ('l' + 'r' * (len(headers) - 1))
    content = '\n'.join(' & '.join(map(str, row)) + r' \\' for row in rows)
    stretch = r'\renewcommand{\arraystretch}{1.15}'
    note_block = ''
    if note:
        note_block = f'\n\\par\\vspace{{3pt}}{{\\footnotesize\\raggedright\\textit{{Note:}} {note}\\par}}'
    if long:
        text = (
            f'\\begin{{singlespace}}{font}{stretch}\n'
            f'\\begin{{longtable}}{{{spec}}}\n'
            f'\\caption{{{caption}}}\\label{{{label}}}\\\\\n'
            f'\\toprule\n' + ' & '.join(headers) + r' \\ \midrule' + '\n'
            f'\\endfirsthead\n'
            f'\\toprule\n' + ' & '.join(headers) + r' \\ \midrule' + '\n'
            f'\\endhead\n'
            f'{content}\n'
            f'\\bottomrule\n'
            f'\\end{{longtable}}'
            f'{note_block}\n'
            f'\\end{{singlespace}}\n'
        )
    else:
        text = (
            f'\\begin{{table}}[htbp]\n'
            f'\\centering\n'
            f'\\caption{{{caption}}}\n'
            f'\\label{{{label}}}\n'
            f'\\begin{{singlespace}}{font}{stretch}\n'
            f'\\begin{{tabular}}{{{spec}}}\n'
            f'\\toprule\n' + ' & '.join(headers) + r' \\ \midrule' + '\n'
            f'{content}\n'
            f'\\bottomrule\n'
            f'\\end{{tabular}}'
            f'{note_block}\n'
            f'\\end{{singlespace}}\n'
            f'\\end{{table}}\n'
        )
    (TABLES / (name + '.tex')).write_text(text)


def outcome_figure(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Unadjusted full-sample outcomes by route designation (Figure 1.1)."""
    means = raw_df.groupby(TREATMENT)[['crash', 'near_miss', 'lateness_min', 'fuel_liters']].mean()
    colors = [SAFE_COLOR, RISKY_COLOR]
    arms = ['Safe route', 'Risky route']
    apply_style()
    fig, axes = plt.subplots(
        1, 3, figsize=(FIGURE_WIDTH, 2.75), gridspec_kw={'width_ratios': [1.9, 1.0, 1.0]}
    )
    panels = [
        (axes[0], ['crash', 'near_miss'], ['Crash', 'Near miss'], 100, 'Event rate (%)', 1, (0, 68), 0),
        (axes[1], ['lateness_min'], ['Lateness'], 1, 'Mean lateness (min)', 2, (0, 2.65), 1),
        (axes[2], ['fuel_liters'], ['Fuel'], 1, 'Mean fuel (L)', 2, (0, 1.75), 2),
    ]
    width = 0.36
    for ax, columns, labels, scale, ylabel, digits, ylim, ytick_digits in panels:
        x = np.arange(len(columns))
        for arm in (0, 1):
            values = scale * means.loc[arm, columns].to_numpy(float)
            bars = ax.bar(
                x + (arm - 0.5) * width,
                values,
                width,
                color=colors[arm],
                edgecolor='white',
                linewidth=0.6,
                label=arms[arm],
            )
            ax.bar_label(
                bars,
                labels=[f'{v:.{digits}f}'.replace('.', ',') for v in values],
                padding=3,
                fontsize=7.5,
            )
        ax.set_xticks(x, labels)
        ax.set_ylabel(ylabel)
        ax.set_ylim(*ylim)
        ax.yaxis.set_major_formatter(_dec_comma_fmt(ytick_digits))
        ax.grid(axis='x', visible=False)
        sns.despine(ax=ax)
    axes[1].set_yticks([0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
    axes[2].set_yticks([0.0, 0.5, 1.0, 1.5])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(FIGURES / 'fig1_outcome_by_route.png', dpi=300, facecolor='white')
    plt.close(fig)
    return means


def common_support_figure(raw_df: pd.DataFrame, matched_df: pd.DataFrame) -> None:
    """Two-panel Before vs. After matching propensity-score overlap (Figure 5.1)."""
    coef_df = pd.read_csv(RESULTS / 'propensity_defended.csv').set_index('variable')
    numeric = design_terms(raw_df, COVARIATES, 'defended')
    design = pd.concat(
        [
            numeric,
            pd.get_dummies(
                raw_df[CATEGORICAL_COVARIATES].astype('string'),
                prefix=CATEGORICAL_COVARIATES,
                drop_first=True,
                dtype=float,
            ),
        ],
        axis=1,
    )
    col_means = design.mean()
    col_stds = design.std().replace(0, 1)
    cols = [c for c in coef_df.index if c != 'const']
    betas = coef_df.loc[cols, 'coef'].to_numpy()
    intercept = float(coef_df.loc['const', 'coef'])

    def _scores(frame: pd.DataFrame) -> np.ndarray:
        num = design_terms(frame, COVARIATES, 'defended')
        risk = 'driver_risk_propensity_latent'
        num['risk_x_pressure'] = (
            (frame[risk] - raw_df[risk].mean()) / raw_df[risk].std()
        ) * frame['time_window_tightness']
        des = pd.concat(
            [
                num,
                pd.get_dummies(
                    frame[CATEGORICAL_COVARIATES].astype('string'),
                    prefix=CATEGORICAL_COVARIATES,
                    drop_first=True,
                    dtype=float,
                ),
            ],
            axis=1,
        ).reindex(columns=design.columns, fill_value=0.0)
        cent = (des - col_means) / col_stds
        eta = intercept + cent[cols].to_numpy() @ betas
        return 1.0 / (1.0 + np.exp(-eta))

    ps_pre = _scores(raw_df)
    ps_post = _scores(matched_df)

    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(FIGURE_WIDTH, 2.75), sharex=True, sharey=True)
    bins = np.linspace(0.02, 0.85, 36)
    datasets = [
        (axes[0], ps_pre, raw_df[TREATMENT].to_numpy(), 'Before matching (N = 96.000)'),
        (axes[1], ps_post, matched_df[TREATMENT].to_numpy(), 'After matching (68.054; 34.027 pairs)'),
    ]
    for ax, scores, trt, title in datasets:
        s0 = scores[trt == 0]
        s1 = scores[trt == 1]
        ax.hist(s0, bins=bins, density=True, alpha=0.52, color=SAFE_COLOR, edgecolor='white', linewidth=0.35, label='Safe route (control)')
        ax.hist(s1, bins=bins, density=True, alpha=0.52, color=RISKY_COLOR, edgecolor='white', linewidth=0.35, label='Risky route (treated)')
        ax.axvline(s0.mean(), color='#1b6ec2', linestyle='--', linewidth=1.0)
        ax.axvline(s1.mean(), color='#b83b14', linestyle='--', linewidth=1.0)
        ax.set_title(title, pad=6)
        ax.set_xlabel('Estimated propensity score')
        ax.set_xlim(0.0, 0.86)
        sns.despine(ax=ax)
    axes[0].set_ylabel('Density')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02))
    use_decimal_comma(fig)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(FIGURES / 'fig_common_support.png', dpi=300, facecolor='white')
    plt.close(fig)


def love_plot_figure(imb: pd.DataFrame) -> None:
    """Publication-grade Love plot with human-readable labels and unclipped dots (Figure 5.2)."""
    ordered = imb.sort_values('abs_smd_pre', ascending=True).reset_index(drop=True)
    y = np.arange(len(ordered))
    labels = [PLOT_LABELS.get(c, c) for c in ordered['covariate']]

    apply_style()
    fig, ax = plt.subplots(figsize=(FIGURE_WIDTH, 4.9))
    ax.hlines(y, ordered['abs_smd_post'], ordered['abs_smd_pre'], color='#9aa0a6', linewidth=0.9, zorder=1)
    ax.scatter(ordered['abs_smd_pre'], y, color=RISKY_COLOR, s=30, zorder=3, label='Before matching')
    ax.scatter(ordered['abs_smd_post'], y, color=SAFE_COLOR, s=30, zorder=4, label='After matching')
    ax.axvline(0.10, color='#222222', linestyle='--', linewidth=1.0, zorder=2)
    ax.text(0.105, 0.8, 'Threshold\n(|SMD| = 0,10)', fontsize=7.5, color='#222222', va='bottom', ha='left', zorder=5, bbox=dict(boxstyle='square,pad=0.12', facecolor='white', edgecolor='none'))
    ax.set_yticks(y, labels)
    ax.set_xlim(-0.012, 0.345)
    ax.set_xlabel('Absolute standardized mean difference (|SMD|)')
    ax.legend(frameon=True, facecolor='white', edgecolor='#dddddd', loc='lower right')
    sns.despine(ax=ax)
    use_decimal_comma(fig)
    fig.tight_layout()
    fig.savefig(FIGURES / 'fig_love_plot.png', dpi=300, facecolor='white')
    plt.close(fig)


def quantile_figure(q: pd.DataFrame) -> None:
    """Before vs. After empirical quantile agreement across key covariates (Figure 5.3)."""
    titles = {
        'traffic_index': 'Traffic index',
        'time_window_tightness': 'Schedule pressure',
        'dispatch_delay_min': 'Dispatch delay (min)',
    }
    cols = ['q01', 'q25', 'q50', 'q75', 'q99']
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(FIGURE_WIDTH, 2.65))
    for ax, cov in zip(axes, titles):
        b = q[(q.stage == 'before') & (q.covariate == cov)].set_index('arm')
        a = q[(q.stage == 'after') & (q.covariate == cov)].set_index('arm')
        xb, yb = b.loc[0, cols].to_numpy(float), b.loc[1, cols].to_numpy(float)
        xa, ya = a.loc[0, cols].to_numpy(float), a.loc[1, cols].to_numpy(float)
        lo = min(xb.min(), yb.min(), xa.min(), ya.min())
        hi = max(xb.max(), yb.max(), xa.max(), ya.max())
        pad = 0.06 * (hi - lo)
        ax.plot([lo, hi], [lo, hi], '--', color='#666666', linewidth=0.9, zorder=1, label='Equality line')
        ax.scatter(xb, yb, s=22, marker='s', facecolors='none', edgecolors=RISKY_COLOR, linewidths=1.1, zorder=3, label='Before matching')
        ax.scatter(xa, ya, s=22, marker='o', color='#1f4e79', zorder=4, label='After matching')
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_aspect('equal', adjustable='box')
        ax.set_title(titles[cov], pad=5)
        ax.set_xlabel('Control quantile')
        sns.despine(ax=ax)
    axes[0].set_ylabel('Treated quantile')
    axes[2].set_xticks([0, 5, 10, 15])
    axes[2].set_yticks([0, 5, 10, 15])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.02))
    use_decimal_comma(fig)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(FIGURES / 'fig_quantiles.png', dpi=300, facecolor='white')
    plt.close(fig)


def effects_comparison_figure(att: pd.DataFrame) -> None:
    """Naive vs. Matched effect estimates with vehicle-clustered 95% CIs (Figure 5.4)."""
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(FIGURE_WIDTH, 2.75), gridspec_kw={'width_ratios': [1.65, 1.0, 1.0]})
    specs = [
        (axes[0], [('crash', 'Crash', 100), ('near_miss', 'Near miss', 100)], 'Risk difference (pp)', 'Safety outcomes', 2),
        (axes[1], [('lateness_min', 'Lateness', 1)], 'Mean difference (min)', 'Lateness', 3),
        (axes[2], [('fuel_liters', 'Fuel', 1)], 'Mean difference (L)', 'Fuel use', 3),
    ]
    offsets = {'A_naive': -0.18, 'B_matched': 0.18}
    styles = {
        'A_naive': ('#7a7a7a', 's', 'Naive full-sample'),
        'B_matched': ('#1f4e79', 'o', 'Matched (34.027 pairs)'),
    }
    for ax, items, ylabel, title, digits in specs:
        xs = np.arange(len(items))
        ax.axhline(0.0, color='#333333', linestyle=':', linewidth=0.9, zorder=1)
        for scenario in ('A_naive', 'B_matched'):
            color, marker, lbl = styles[scenario]
            pts, lo_err, hi_err = [], [], []
            for outcome, _, scale in items:
                r = att[(att.outcome == outcome) & (att.scenario == scenario)].iloc[0]
                pt = r.point * scale
                pts.append(pt)
                lo_err.append(pt - r.ci_low * scale)
                hi_err.append(r.ci_high * scale - pt)
            xpos = xs + offsets[scenario]
            ax.errorbar(
                xpos,
                pts,
                yerr=[lo_err, hi_err],
                fmt=marker,
                color=color,
                ecolor=color,
                elinewidth=1.3,
                capsize=3.5,
                markersize=5.0,
                label=lbl,
                zorder=3,
            )
            for xi, pt, he, le in zip(xpos, pts, hi_err, lo_err):
                txt = f'{pt:+.{digits}f}'.replace('.', ',').replace('-', '\u2212')
                if pt >= 0:
                    ax.text(xi, pt + he + 0.35, txt, ha='center', va='bottom', fontsize=6.8, color=color, zorder=5, bbox=dict(boxstyle='square,pad=0.12', facecolor='white', edgecolor='none'))
                elif ylabel.endswith('(L)') and scenario == 'B_matched':
                    ax.text(xi, pt + he + 0.005, txt, ha='center', va='bottom', fontsize=6.8, color=color, zorder=5, bbox=dict(boxstyle='square,pad=0.12', facecolor='white', edgecolor='none'))
                else:
                    ax.text(xi, pt - le - (0.045 if ylabel.endswith('(min)') else 0.006), txt, ha='center', va='top', fontsize=6.8, color=color, zorder=5, bbox=dict(boxstyle='square,pad=0.12', facecolor='white', edgecolor='none'))
        ax.set_xticks(xs, [lbl for _, lbl, _ in items])
        ax.set_xlim(-0.58, len(items) - 0.42)
        ax.set_ylabel(ylabel)
        ax.set_title(title, pad=6)
        ax.grid(axis='x', visible=False)
        sns.despine(ax=ax)
    axes[0].set_ylim(-0.5, 10.2)
    axes[1].set_ylim(-0.86, 0.10)
    axes[2].set_ylim(-0.148, 0.018)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02))
    use_decimal_comma(fig)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(FIGURES / 'fig_effects_comparison.png', dpi=300, facecolor='white')
    plt.close(fig)


def heterogeneity_figure(att: pd.DataFrame) -> None:
    """Exploratory marginal crash-risk difference by standardized driver risk propensity."""
    me = pd.read_csv(RESULTS / 'heterogeneity_marginal_effects_crash.csv')
    het = pd.read_csv(RESULTS / 'heterogeneity_summary.csv').set_index('outcome')
    overall_pp = float(att[(att.outcome == 'crash') & (att.scenario == 'B_matched')].point.iloc[0]) * 100
    p_int = float(het.loc['crash', 'delta_p'])

    apply_style()
    fig, ax = plt.subplots(figsize=(FIGURE_WIDTH, 2.75))
    x = me['moderator_sd'].to_numpy(float)
    y = me['effect'].to_numpy(float) * 100
    lo = me['ci_low'].to_numpy(float) * 100
    hi = me['ci_high'].to_numpy(float) * 100

    ax.axhline(0.0, color='#333333', linewidth=0.8, zorder=1)
    ax.axhline(overall_pp, color='#1f4e79', linestyle='--', linewidth=0.95, zorder=2, label=f'Overall matched ATT ({overall_pp:.2f} pp)'.replace('.', ','))
    ax.fill_between(x, lo, hi, color=RISKY_COLOR, alpha=0.18, zorder=2, label='95% delta-method CI (vehicle-clustered)')
    ax.plot(x, y, color=RISKY_COLOR, marker='o', markersize=5.0, linewidth=1.6, zorder=3, label='Conditional crash-risk difference')
    for xi, yi in zip(x, y):
        offset_y = -13 if xi == 0 else 7
        ax.annotate(
            f'{yi:.2f}'.replace('.', ','),
            (xi, yi),
            textcoords='offset points',
            xytext=(0, offset_y),
            ha='center',
            fontsize=7.2,
            color='#7a2409',
            zorder=5,
            bbox=dict(boxstyle='square,pad=0.12', facecolor='white', edgecolor='none'),
        )
    ax.text(
        0.02,
        0.94,
        f'Log-odds interaction p = {p_int:.3f}'.replace('.', ','),
        transform=ax.transAxes,
        fontsize=7.8,
        va='top',
        ha='left',
        bbox=dict(boxstyle='round,pad=0.25', facecolor='white', edgecolor='#cccccc', alpha=0.9),
    )
    ax.set_xlim(-2.25, 2.25)
    ax.set_ylim(-0.3, 6.4)
    ax.set_xlabel('Standardized driver risk propensity (SD units)')
    ax.set_ylabel('Crash-risk difference (pp)')
    ax.legend(frameon=False, loc='lower right', fontsize=7.5)
    sns.despine(ax=ax)
    use_decimal_comma(fig)
    fig.tight_layout()
    fig.savefig(FIGURES / 'fig_heterogeneity_crash.png', dpi=300, facecolor='white')
    plt.close(fig)


def sensitivity_figure(gamma_df: pd.DataFrame) -> None:
    """Pair-conditioned Rosenbaum sensitivity curves with clear annotations."""
    names = {'crash': 'Crash', 'near_miss': 'Near miss', 'lateness_min': 'Lateness', 'fuel_liters': 'Fuel'}
    gamma_map = gamma_df.set_index('outcome')['gamma_star'].to_dict()
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(FIGURE_WIDTH, 3.15), sharey=True)
    styles = [('#1f4e79', '-', 'o'), ('#7a7a7a', '--', 's')]
    panel_meta = [
        (('crash', 'near_miss'), 'Safety outcomes (binary)'),
        (('lateness_min', 'fuel_liters'), 'Operational outcomes (continuous)'),
    ]
    for panel, (group, title) in enumerate(panel_meta):
        ax = axes[panel]
        for (color, line, marker), outcome in zip(styles, group):
            bound = pd.read_csv(RESULTS / f'rosenbaum_{outcome}.csv')
            sub = bound[bound.gamma <= 1.601]
            ax.plot(
                sub.gamma,
                sub.p_upper,
                color=color,
                linestyle=line,
                marker=marker,
                markersize=3.5,
                linewidth=1.3,
                label=f"{names[outcome]} (Γ* = {gamma_map[outcome]:.2f})".replace('.', ','),
            )
        ax.axhline(0.05, color='#222222', linestyle=':', linewidth=1.0)
        ax.text(1.59, 0.075, 'α = 0,05', fontsize=7.2, ha='right', va='bottom', color='#222222')
        ax.set(xlim=(0.98, 1.62), ylim=(-0.04, 1.06), xlabel=r'Assignment-odds distortion ($\Gamma$)', title=title)
        ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.27), ncol=1, fontsize=7.4)
        sns.despine(ax=ax)
    axes[0].set_ylabel('Upper bound on two-sided $p$')
    use_decimal_comma(fig)
    fig.tight_layout()
    fig.savefig(FIGURES / 'fig_sensitivity.png', dpi=300, facecolor='white')
    plt.close(fig)


def main() -> None:
    manifest = json.loads((RESULTS / 'run_manifest.json').read_text())
    if manifest['status'] != 'complete':
        raise RuntimeError('A complete accepted analysis is required')
    for filename, expected in manifest['input_sha256'].items():
        assert hashlib.sha256((ROOT / filename).read_bytes()).hexdigest() == expected, filename
    for filename, expected in manifest['source_sha256'].items():
        assert hashlib.sha256((ROOT / filename).read_bytes()).hexdigest() == expected, filename
    for filename, expected in manifest['output_sha256'].items():
        assert hashlib.sha256((RESULTS / filename).read_bytes()).hexdigest() == expected, filename
    assert hashlib.sha256((ROOT / 'docs/analysis-protocol.md').read_bytes()).hexdigest() == manifest['protocol_sha256']

    TABLES.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)

    read = lambda name: pd.read_csv(RESULTS / (name + '.csv'))
    att = read('att_estimates')
    match = read('match_summary').iloc[0]
    bal = read('balance_post_numeric')
    cat = read('balance_post_categorical')
    sub = read('balance_post_subgroup_summary')
    imb = read('imbalance_reduction')
    retention = read('retention_records')
    counts = retention.status.value_counts()
    robust = read('robustness_estimates')
    seeds = read('matching_seed_sensitivity')
    gamma = read('rosenbaum_summary')
    het = read('heterogeneity_summary').set_index('outcome')
    prop = read('propensity_defended')

    raw_df = pd.read_csv(DATA_PATH)
    matched_df = pd.read_csv(RESULTS / 'matched_pairs.csv')
    t_pairs = matched_df[matched_df[TREATMENT] == 1].set_index('pair_id')
    c_pairs = matched_df[matched_df[TREATMENT] == 0].set_index('pair_id')

    # Discordant crash pair counts & matched arm means
    only_t = int(((t_pairs['crash'] == 1) & (c_pairs['crash'] == 0)).sum())
    only_c = int(((t_pairs['crash'] == 0) & (c_pairs['crash'] == 1)).sum())
    both_c = int(((t_pairs['crash'] == 1) & (c_pairs['crash'] == 1)).sum())
    neither_c = int(((t_pairs['crash'] == 0) & (c_pairs['crash'] == 0)).sum())

    # Vehicle-clustering SE inflation relative to unclustered paired SE
    def _se_infl_pct(outcome: str) -> float:
        diffs = t_pairs[outcome] - c_pairs[outcome]
        unclust = float(diffs.std(ddof=1) / np.sqrt(len(diffs)))
        clust = float(att[(att.outcome == outcome) & (att.scenario == 'B_matched')].meta_se.iloc[0])
        return 100.0 * (clust / unclust - 1.0)

    names = {'crash': 'Crash', 'near_miss': 'Near miss', 'lateness_min': 'Lateness', 'fuel_liters': 'Fuel'}
    digits_map = {'crash': 2, 'near_miss': 2, 'lateness_min': 3, 'fuel_liters': 3}
    scale_map = {'crash': 100, 'near_miss': 100, 'lateness_min': 1, 'fuel_liters': 1}

    macros = {
        'MatchedPairs': count(match.n_matched),
        'MatchedRows': count(2 * match.n_matched),
        'TreatedTotal': count(match.n_treated),
        'RetainedPercent': fmt(100 * match.n_matched / match.n_treated, 2),
        'DroppedPairs': count(match.n_dropped),
        'DroppedPercent': fmt(100 * match.n_dropped / match.n_treated, 2),
        'CaliperValue': fmt(match.caliper, 5),
        'MaxNumericSMD': fmt(bal.smd.abs().max(), 4),
        'MaxCategoricalSMD': fmt(cat.smd.abs().max(), 4),
        'MinVR': fmt(bal[bal.continuous].variance_ratio.min(), 3),
        'MaxVR': fmt(bal[bal.continuous].variance_ratio.max(), 3),
        'MaxKS': fmt(bal[bal.continuous].ks_distance.max(), 4),
        'MaxVehicleRMS': fmt(sub[sub.grouping == 'vehicle_id'].rms_smd.max(), 4),
        'MaxVehicleSMD': fmt(sub[sub.grouping == 'vehicle_id'].max_abs_smd.max(), 3),
        'RunSeconds': fmt(manifest['elapsed_seconds'], 1),
        'CrashRiskyRate': fmt(100 * t_pairs['crash'].mean(), 2),
        'CrashSafeRate': fmt(100 * c_pairs['crash'].mean(), 2),
        'CrashRR': fmt(t_pairs['crash'].mean() / c_pairs['crash'].mean(), 2),
        'NearMissRiskyRate': fmt(100 * t_pairs['near_miss'].mean(), 2),
        'NearMissSafeRate': fmt(100 * c_pairs['near_miss'].mean(), 2),
        'LatenessRiskyMean': fmt(t_pairs['lateness_min'].mean(), 3),
        'LatenessSafeMean': fmt(c_pairs['lateness_min'].mean(), 3),
        'FuelRiskyMean': fmt(t_pairs['fuel_liters'].mean(), 3),
        'FuelSafeMean': fmt(c_pairs['fuel_liters'].mean(), 3),
        'CrashOnlyT': count(only_t),
        'CrashOnlyC': count(only_c),
        'CrashBoth': count(both_c),
        'CrashNeither': count(neither_c),
        'CrashSEInfl': fmt(_se_infl_pct('crash'), 1),
        'NearMissSEInfl': fmt(_se_infl_pct('near_miss'), 1),
        'CrashModP': fmt(het.loc['crash', 'delta_p'], 3),
    }

    for outcome, prefix in [
        ('crash', 'Crash'),
        ('near_miss', 'NearMiss'),
        ('lateness_min', 'Lateness'),
        ('fuel_liters', 'Fuel'),
    ]:
        row_m = att[(att.outcome == outcome) & (att.scenario == 'B_matched')].iloc[0]
        row_n = att[(att.outcome == outcome) & (att.scenario == 'A_naive')].iloc[0]
        factor = scale_map[outcome]
        dig = digits_map[outcome]
        for col, suffix in [('point', 'Effect'), ('ci_low', 'Low'), ('ci_high', 'High')]:
            macros[prefix + suffix] = fmt(row_m[col] * factor, dig)
        macros['Naive' + prefix + 'Effect'] = fmt(row_n['point'] * factor, dig)
        macros[prefix + 'Gamma'] = fmt(gamma[gamma.outcome == outcome].gamma_star.iloc[0], 2)

    (TABLES / 'results_macros.tex').write_text(
        '% Generated by build_results.py; do not edit.\n'
        + '\n'.join(f'\\newcommand{{\\{k}}}{{{v}}}' for k, v in macros.items())
        + '\n'
    )

    # 1. Candidates
    table(
        'candidates',
        'Predeclared propensity specifications and design acceptance',
        'tab:candidates',
        ['Specification', 'Pairs', 'Caliper', 'Accepted'],
        [
            [SPEC_LABELS.get(r.specification, escaped(r.specification)), count(r.n_matched), fmt(r.caliper, 5), 'Yes' if r.accepted else 'No']
            for r in read('design_candidates').itertuples()
        ],
    )

    # 2. Retention
    table(
        'retention',
        'Primary matching retention and distance diagnostics',
        'tab:retention',
        ['Measure', 'Value'],
        [
            ['Treated segments', count(match.n_treated)],
            ['Matched pairs / unique controls', count(match.n_matched)],
            ['Treated retention rate', f'{fmt(100 * match.n_matched / match.n_treated, 2)}\\%'],
            ['Retained vehicles', count(match.vehicles)],
            ['Excluded treated segments', count(match.n_dropped)],
            ['No initially eligible caliper control', count(counts.get('no_initial_caliper_control', 0))],
            ['Eligible controls exhausted', count(counts.get('eligible_controls_exhausted', 0))],
            ['Median logit distance', fmt(match.distance_q50, 5)],
            ['95th percentile distance', fmt(match.distance_q95, 5)],
            ['Maximum distance', fmt(match.distance_q100, 5)],
        ],
    )

    # 3. Primary effects (upgraded: Naive diff + CI, Matched diff + CI, Holm / p-value)
    effect_rows = []
    for o in names:
        sc = scale_map[o]
        dg = digits_map[o]
        rn = att[(att.outcome == o) & (att.scenario == 'A_naive')].iloc[0]
        rm = att[(att.outcome == o) & (att.scenario == 'B_matched')].iloc[0]
        unit = ' (pp)' if o in ('crash', 'near_miss') else (' (min)' if o == 'lateness_min' else ' (L)')
        p_cell = fmt_p(rm.holm_p_safety) + r'$^{\dagger}$' if o in ('crash', 'near_miss') else fmt_p(rm.p_value)
        effect_rows.append([
            names[o] + unit,
            f'{fmt(rn.point * sc, dg)} [{fmt(rn.ci_low * sc, dg)}; {fmt(rn.ci_high * sc, dg)}]',
            fmt(rm.point * sc, dg),
            f'[{fmt(rm.ci_low * sc, dg)}; {fmt(rm.ci_high * sc, dg)}]',
            p_cell,
        ])
    table(
        'primary_effects',
        r'Naive and matched outcome contrasts with vehicle-clustered 95\% confidence intervals',
        'tab:effects',
        ['Outcome (unit)', r'Naive difference [95\% CI]', 'Matched diff.', r'Matched 95\% CI', r'$p$-value'],
        effect_rows,
        widths='lcrcl',
        font=r'\footnotesize\setlength{\tabcolsep}{4pt}',
        note=r'Naive full-sample contrasts ($N = 96.000$) and matched-pair contrasts ($N_m = 34.027$ pairs; $G = 120$ vehicle clusters) both use vehicle-cluster-robust sandwich standard errors and $t_{119}$ critical values. $^{\dagger}$Holm-adjusted across the two confirmatory safety outcomes; secondary operational $p$-values are unadjusted.',
    )

    # 4. Matched outcome levels (replaces hand-hardcoded Table 5.7)
    matched_rate_rows = [
        ['Crash occurrence', f'{macros["CrashRiskyRate"]}\\%', f'{macros["CrashSafeRate"]}\\%', f'{macros["CrashEffect"]} pp'],
        ['Near-miss occurrence', f'{macros["NearMissRiskyRate"]}\\%', f'{macros["NearMissSafeRate"]}\\%', f'{macros["NearMissEffect"]} pp'],
        ['Mean lateness (min)', macros['LatenessRiskyMean'], macros['LatenessSafeMean'], macros['LatenessEffect']],
        ['Mean fuel (L)', macros['FuelRiskyMean'], macros['FuelSafeMean'], macros['FuelEffect']],
    ]
    table(
        'matched_rates',
        'Outcome levels in the matched risky-route and safe-route groups',
        'tab:matched-rates',
        ['Outcome', 'Risky route', 'Matched safe route', 'Difference'],
        matched_rate_rows,
        widths='lrrr',
        note=r'Group means across the 34.027 matched pairs. Differences are computed from unrounded matched-pair means prior to rounding for display (for fuel, $1{,}3068 - 1{,}4104 = -0{,}1035 \approx -0{,}104$\,L).',
    )

    # 5. Exploratory moderation summary across all four outcomes
    mod_rows = []
    for o in names:
        me = read(f'heterogeneity_marginal_effects_{o}')
        sc = scale_map[o]
        dg = digits_map[o]
        unit = 'pp' if o in ('crash', 'near_miss') else ('min' if o == 'lateness_min' else 'L')
        eff_m2 = float(me[me.moderator_sd == -2.0].effect.iloc[0]) * sc
        eff_p2 = float(me[me.moderator_sd == 2.0].effect.iloc[0]) * sc
        scale_lbl = 'Log-odds' if o in ('crash', 'near_miss') else 'Linear'
        mod_rows.append([
            f'{names[o]} ({unit})',
            scale_lbl,
            fmt(het.loc[o, 'delta'], 4),
            fmt_p(het.loc[o, 'delta_p']),
            fmt(eff_m2, dg),
            fmt(eff_p2, dg),
        ])
    table(
        'moderation_summary',
        'Exploratory effect modification across all four outcomes by standardized driver risk propensity',
        'tab:moderation-summary',
        ['Outcome (unit)', 'Model scale', r'Interaction $\hat{\delta}$', r'$p$-value', r'At $-2\,\mathrm{SD}$', r'At $+2\,\mathrm{SD}$'],
        mod_rows,
        widths='llrrrr',
        font=r'\footnotesize\setlength{\tabcolsep}{4pt}',
        note=r'Unadjusted two-sided $p$-values for the treatment-by-moderator interaction term with vehicle-clustered covariance. Columns at $-2\,\mathrm{SD}$ and $+2\,\mathrm{SD}$ report model-implied conditional contrasts on the outcome scale.',
    )

    # 6. Subgroups
    table(
        'subgroups',
        'Aggregate and local numeric balance by subgroup family',
        'tab:subgroups',
        ['Grouping', 'Largest RMS', r'Largest local $\lvert\mathrm{SMD}\rvert$', 'Largest flagged share'],
        [
            [GROUP_LABELS[g], fmt(d.rms_smd.max(), 4), fmt(d.max_abs_smd.max(), 3), f'{fmt(100 * d.fraction_over_threshold.max(), 1)}\\%']
            for g in GROUP_LABELS
            for d in [sub[sub.grouping == g]]
            if len(d)
        ],
    )

    # 7. Seeds (consistent precision: 2 for pp, 3 for min/L)
    table(
        'seeds',
        'Matching-order sensitivity under the primary propensity specification',
        'tab:seeds',
        ['Seed', 'Pairs', 'Accepted', 'Crash (pp)', 'Near miss (pp)', 'Lateness (min)', 'Fuel (L)'],
        [
            [r.seed, count(r.n_matched), 'Yes' if r.accepted else 'No']
            + [fmt(robust[(robust.analysis == f'seed:{r.seed}') & (robust.outcome == o)].point.iloc[0] * scale_map[o], digits_map[o]) for o in names]
            for r in seeds.itertuples()
        ],
        font=r'\small\setlength{\tabcolsep}{4pt}',
    )

    # 8. Specification effects (consistent precision)
    table(
        'specification_effects',
        'Outcome contrasts under the predeclared functional-form alternatives',
        'tab:spec-effects',
        ['Specification', 'Crash (pp)', 'Near miss (pp)', 'Lateness (min)', 'Fuel (L)'],
        [
            [SPEC_LABELS[sp]]
            + [fmt(robust[(robust.analysis == 'specification:' + sp) & (robust.outcome == o)].point.iloc[0] * scale_map[o], digits_map[o]) for o in names]
            for sp in ('defended', 'pressure', 'environment')
        ],
    )

    # 9. Sensitivity
    table(
        'sensitivity',
        'First grid crossing of the pair-conditioned sensitivity bound',
        'tab:sensitivity',
        ['Outcome', 'Statistic', r'First $\Gamma$ with $p > 0{,}05$'],
        [
            [names[r.outcome], 'Exact binomial (McNemar)' if r.kind == 'binary' else 'Signed-rank normal approximation', fmt(r.gamma_star, 2)]
            for r in gamma.itertuples()
        ],
        widths='lll',
    )

    # 10. Full balance & dispersion table for Appendix B (merges SMD pre/post/% reduction + VR + KS)
    bal_full = imb.merge(bal[['covariate', 'continuous', 'variance_ratio', 'ks_distance']], on='covariate', how='left')
    bal_full = bal_full.sort_values('abs_smd_pre', ascending=False)
    bal_rows = []
    for r in bal_full.itertuples():
        vr_str = fmt(r.variance_ratio, 3) if r.continuous else '---'
        ks_str = fmt(r.ks_distance, 4) if r.continuous else '---'
        bal_rows.append([
            tex_label(r.covariate),
            fmt(r.smd_pre, 4),
            fmt(r.smd_post, 4),
            f'{fmt(r.pct_imbalance_reduction, 1)}\\%',
            vr_str,
            ks_str,
        ])
    table(
        'variance',
        'Pre- and post-match numeric balance, imbalance reduction, dispersion, and empirical-distribution diagnostics',
        'tab:variance',
        ['Modeled term', 'Pre SMD', 'Post SMD', 'Red.', 'Var.\\ ratio', 'KS dist.'],
        bal_rows,
        widths='p{5.0cm}rrrrr',
        long=True,
        font=r'\footnotesize\setlength{\tabcolsep}{3.5pt}',
        note=r'Sorted by pre-match $\lvert\mathrm{SMD}\rvert$. Variance ratio and KS distance apply to continuous terms only (--- denotes binary indicators). Percentage imbalance reduction is descriptive and is not interpreted as bias reduction.',
    )

    # 11. Top propensity model predictors for Appendix B
    non_date = prop[~prop['variable'].str.startswith('date_') & (prop['variable'] != 'const')].copy()
    top_prop = non_date.reindex(non_date['coef'].abs().sort_values(ascending=False).index).head(12)
    table(
        'propensity_top',
        'Twelve largest standardized non-date coefficients in the primary propensity model',
        'tab:propensity-top',
        ['Term (standardized)', r'$\hat{\beta}$', 'SE', r'$p$-value'],
        [
            [tex_label(r.variable), fmt(r.coef, 3), fmt(r.std_err, 3), fmt_p(r.p_value)]
            for r in top_prop.itertuples()
        ],
        widths='p{6.5cm}rrr',
        font=r'\footnotesize',
        note=r'Unpenalized logistic regression on centered and scaled design columns ($N = 96.000$; McFadden $R^2 = 0{,}067$). Six algebraically redundant day-of-week columns (\texttt{dow\_1}--\texttt{dow\_6}) were removed by pivoted QR because date fixed effects determine day of week exactly.',
    )

    # 12. Omitted potential route mediators (clean human-readable labels)
    omitted = read('balance_post_omitted')
    table(
        'omitted',
        'Post-match balance diagnostics for excluded potential route mediators',
        'tab:omitted',
        ['Variable', 'SMD', 'KS distance'],
        [[tex_label(r.covariate), fmt(r.smd, 4), fmt(r.ks_distance, 4)] for r in omitted.itertuples()],
        widths='p{7.5cm}rr',
    )

    # 13. Environment (includes pytest version used to verify the 28-test suite)
    env_rows = [[escaped(k), escaped(v)] for k, v in manifest['versions'].items()]
    try:
        import pytest
        env_rows.append(['pytest', escaped(pytest.__version__)])
    except ImportError:
        pass
    table('environment', 'Recorded analysis environment', 'tab:environment', ['Component', 'Version'], env_rows, widths='ll')

    # 14. Excluded treated segments (clean human-readable labels)
    raw_excl = read('treated_retained_vs_excluded')
    selected = ['driver_risk_propensity_latent', 'time_window_tightness', 'traffic_index', 'dispatch_delay_min']
    table(
        'excluded',
        'Selected covariate means by treated retention status',
        'tab:excluded',
        ['Covariate', 'Retained ($34.027$)', 'Exhausted ($4.260$)', 'No match ($16$)'],
        [
            [tex_label(c)]
            + [fmt(raw_excl[(raw_excl.covariate == c) & (raw_excl.status == status)]['mean'].iloc[0]) for status in ('retained', 'eligible_controls_exhausted', 'no_initial_caliper_control')]
            for c in selected
        ],
        widths='lrrr',
        font=r'\footnotesize\setlength{\tabcolsep}{5pt}',
        note=r'No match denotes treated segments with no initially eligible same-vehicle control inside the caliper.',
    )

    # Generate all 7 publication-grade figures directly from verified outputs
    outcome_figure(raw_df)
    common_support_figure(raw_df, matched_df)
    love_plot_figure(imb)
    quantile_figure(read('distribution_quantiles'))
    effects_comparison_figure(att)
    heterogeneity_figure(att)
    sensitivity_figure(gamma)

    # Archive compact evidence alongside the manuscript, excluding row-level data.
    evidence = HERE / 'evidence'
    evidence.mkdir(exist_ok=True)
    for filename in (
        'run_manifest.json',
        'design_candidates.csv',
        'att_estimates.csv',
        'match_summary.csv',
        'matching_seed_sensitivity.csv',
        'robustness_estimates.csv',
        'rosenbaum_summary.csv',
        'balance_post_subgroup_summary.csv',
        'balance_post_numeric.csv',
        'balance_post_categorical.csv',
        'imbalance_reduction.csv',
        'heterogeneity_summary.csv',
    ):
        shutil.copy2(RESULTS / filename, evidence / filename)
    print('Generated verified manuscript tables, figures, and compact evidence.')


if __name__ == '__main__':
    main()
