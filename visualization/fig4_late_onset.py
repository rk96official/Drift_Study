import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from visualization.common import DBL_W, DETECTORS, FS, MUTED, SPEC_COLORS, caption, cpu_dir, save, style_axes

# Fig. 4 follows the late-onset 7-day 9 C ramp in the test period, from onset across the Sep 1 refit, for continuous updates and monthly retraining.
FIGURE = "fig4_late_onset"
FAMILY = "heat7d:9"
CONTINUOUS = ("node_local_screened:adaptive_level", "node_local_clean:adaptive_level", "frozen:level_reference")
MONTHLY = ("monthly_blind:fixed", "monthly_filtered:fixed", "monthly_oracle_pert:fixed")
SPECS = CONTINUOUS + MONTHLY
LABELS = {"node_local_screened:adaptive_level": "Local", "node_local_clean:adaptive_level": "Local, original learning data",
          "frozen:level_reference": "Calibrated frozen", "monthly_blind:fixed": "Monthly, all data", "monthly_filtered:fixed": "Monthly, self-masked",
          "monthly_oracle_pert:fixed": "Monthly, fault-excluded"}
COLORS = {"monthly_blind:fixed": "#8C61C8", "monthly_filtered:fixed": "#E6AB02", "monthly_oracle_pert:fixed": "#E0403A"}
LOCAL = ("node_local_screened:adaptive_level", "node_local_clean:adaptive_level")
DASHED = (0, (3, 1.5))
# All-data retraining is drawn over the slightly wider fault-excluded line, since both are one model until the refit, and local on top.
ZORDER = {"monthly_oracle_pert:fixed": 2.5, "monthly_blind:fixed": 3.5, "node_local_screened:adaptive_level": 4}
WIDTH = {"monthly_oracle_pert:fixed": 1.35}
LAST_DAY = 46
BAND_ALPHA = 0.12
LABEL_HALF_SPAN, LABEL_DAYS = 14, 3
FONT_SIZE = 1.3 * FS
FONT_KEYS = ("font.size", "axes.labelsize", "xtick.labelsize", "ytick.labelsize", "legend.fontsize")
# The Sep 1 refit is day 17 after the first onset on Aug 15.
REFIT_DAY = (pd.Timestamp("2026-09-01") - pd.Timestamp("2026-08-15")).days
MIN_SHARE, BOOT = 0.5, 2000


# Daily fault-attributable share of one configuration, one row per placement and one column per day since onset, keeping days with half the placements.
def placement_table(daily, spec):
    rows = daily[(daily.family == FAMILY) & (daily.spec == spec)].dropna(subset=["attr"])
    table = rows.pivot_table(index=["record", "node"], columns="day", values="attr")
    return table.loc[:, table.notna().mean() >= MIN_SHARE]


# Mean daily share with its 95 % bootstrap band, drawing rotations and then placements within each drawn rotation.
def band(table, rng):
    values, records = table.to_numpy(float), table.index.get_level_values("record")
    groups = [np.flatnonzero(records == r) for r in records.unique()]
    draws = np.empty((BOOT, values.shape[1]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for k in range(BOOT):
            picked = np.concatenate([rng.choice(groups[i], len(groups[i])) for i in rng.integers(0, len(groups), len(groups))])
            draws[k] = np.nanmean(values[picked], axis=0)
        return np.nanmean(values, axis=0), np.nanquantile(draws, 0.025, axis=0), np.nanquantile(draws, 0.975, axis=0)


def color_of(spec):
    return COLORS.get(spec, SPEC_COLORS[spec])


def line_style(spec):
    return DASHED if spec in LOCAL else "-"


def line_width(spec):
    return WIDTH.get(spec, 1.0) * plt.rcParams["lines.linewidth"]


# Height of the refit label, the one farthest from every plotted mean in the days just after the refit.
def label_height(lines):
    near = [m for x, mean in lines for k, m in zip(x, mean) if REFIT_DAY <= k <= REFIT_DAY + LABEL_DAYS and np.isfinite(m)]
    candidates = np.arange(LABEL_HALF_SPAN + 4, 100 - LABEL_HALF_SPAN, 2.0)
    return max(candidates, key=lambda c: min((abs(m - c) for m in near), default=100))


# One panel by days since onset with every configuration's mean daily share, its band and the refit line.
def draw(ax, daily, rng):
    style_axes(ax)
    lines = []
    for spec in SPECS:
        table = placement_table(daily, spec)
        x = table.columns.to_numpy()
        mean, lo, hi = (100 * v for v in band(table, rng))
        color = color_of(spec)
        ax.fill_between(x, lo, hi, color=color, alpha=BAND_ALPHA, linewidth=0)
        ax.plot(x, mean, color=color, linestyle=line_style(spec), linewidth=line_width(spec), zorder=ZORDER.get(spec, 3), clip_on=False)
        lines.append((x, mean))
    ax.axvline(REFIT_DAY, color=MUTED, linewidth=0.8, linestyle=(0, (2, 2)), zorder=1)
    ax.annotate("Sep 1 refit", (REFIT_DAY, label_height(lines)), xytext=(3, 0), textcoords="offset points", ha="left", va="center", rotation=90, color=MUTED)
    ax.set_xlim(0, LAST_DAY)
    ax.set_ylim(-2, 100)
    ax.set_xlabel("Days since fault onset")


# Legend above both panels, continuous updates on the first row and monthly retraining on the second.
def figure_legend(fig):
    handles = {s: Line2D([], [], color=color_of(s), linestyle=line_style(s), linewidth=line_width(s), label=LABELS[s]) for s in SPECS}
    order = [s for pair in zip(CONTINUOUS, MONTHLY) for s in pair]
    fig.legend(handles=[handles[s] for s in order], loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3, handlelength=2.0, frameon=False,
               columnspacing=1.6)


# The masked read holds every configuration of the late-onset read plus self-masked retraining.
def make_figure():
    rng = np.random.default_rng(0)
    with plt.rc_context({key: FONT_SIZE for key in FONT_KEYS}):
        fig, axes = plt.subplots(1, 2, figsize=(DBL_W, 3.1), sharey=True)
        for col, (det, det_name) in enumerate(DETECTORS):
            draw(axes[col], pd.read_parquet(cpu_dir(det, "test") / "onset_masked" / "onset_daily.parquet"), rng)
            caption(axes[col], "ab"[col], det_name)
        axes[0].set_ylabel("Fault-attributable\nalarm share (%)")
        figure_legend(fig)
        fig.tight_layout(rect=(0, 0, 1, 0.87), w_pad=1.2)
        save(fig, FIGURE)
