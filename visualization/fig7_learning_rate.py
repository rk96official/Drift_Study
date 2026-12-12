import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

from anomaly_detectors.data.datasets import RESULTS
from visualization.common import DETECTOR_COLORS, DETECTORS, INK, MUTED, PERIODS, SECONDARY, caption, save, style_axes

# Silent fault-days of Local at every learning rate against calibrated frozen, and the share of scored windows of the unmodified recordings
# above fixed frozen's February threshold, relative to fixed frozen's own share over Feb 10-14. The step scaled by 1/N is left out.
FIGURE = "fig7_learning_rate"
TABLE = RESULTS / "evaluation" / "cpu-partition" / "learning_rate" / "learning_rate.csv"
FR = "frozen:level_reference"
PERIOD_LINES = {"test": "-", "development": (0, (4, 2))}
PERIOD_NAMES = {"test": "Test", "development": "Development"}
REFERENCE_WIDTH = 0.7
FONT_SIZES = {key: 8 for key in ("font.size", "axes.titlesize", "axes.labelsize", "xtick.labelsize", "ytick.labelsize", "legend.fontsize")}
WIDTH, HEIGHT = 5.5, 2.2


def rates_of(table):
    return sorted(table.lr.dropna().unique())


def series(table, det, period, column):
    rows = table[(table.detector == det) & (table.period == period)]
    local = rows[rows.lr.notna()].sort_values("lr")
    return local.lr.to_numpy(float), local[column].to_numpy(float), float(rows[rows.spec == FR][column].iloc[0])


# Log learning-rate axis with the tested rates as ticks.
def rate_axis(ax, rates):
    style_axes(ax, grid="y")
    ax.set_xscale("log")
    ax.set_xticks(rates)
    ax.set_xticklabels([f"{lr:g}" for lr in rates])
    ax.minorticks_off()
    ax.set_xlim(0.00075, 0.135)
    ax.set_xlabel("Learning rate")


def draw_lines(ax, table, column, scale):
    for det, _ in DETECTORS:
        for period in PERIODS:
            x, y, _ = series(table, det, period, column)
            ax.plot(x, scale * y, color=DETECTOR_COLORS[det], marker="o", markersize=4, linewidth=1.2, linestyle=PERIOD_LINES[period], zorder=3)


# Silent fault-days with calibrated frozen as thin lines in the legend's colors and line styles, labelled once above them.
def panel_silent(ax, table):
    rate_axis(ax, rates_of(table))
    draw_lines(ax, table, "silent", 100)
    levels = []
    for det, _ in DETECTORS:
        for period in PERIODS:
            levels.append(100 * series(table, det, period, "silent")[2])
            ax.axhline(levels[-1], color=DETECTOR_COLORS[det], linewidth=REFERENCE_WIDTH, linestyle=PERIOD_LINES[period], zorder=2)
    ax.annotate("Calibrated frozen", (0.5, max(levels)), xycoords=("axes fraction", "data"), xytext=(0, 1.5), textcoords="offset points",
                ha="center", va="bottom", color=INK)
    ax.set_ylim(0, 100)
    ax.set_yticks((0, 25, 50, 75, 100))
    ax.set_ylabel("Silent fault-days (%)")
    caption(ax, "a", "Continued visibility")


# Windows above fixed frozen's February threshold relative to its own share over Feb 10-14, with that baseline at 1.
def panel_tracking(ax, table):
    rate_axis(ax, rates_of(table))
    draw_lines(ax, table, "drift_tracking", 1)
    ax.axhline(1.0, color=MUTED, linewidth=0.8, linestyle=(0, (1, 1.5)), zorder=2)
    ax.annotate("February baseline (1×)", (0.5, 1.0), xycoords=("axes fraction", "data"), xytext=(0, 2), textcoords="offset points", ha="center",
                va="bottom", color=SECONDARY)
    ax.set_ylim(0, 8)
    ax.set_yticks((0, 2, 4, 6, 8))
    ax.set_ylabel("Windows above threshold\n(× baseline)")
    caption(ax, "b", "Unmodified recordings")


def legend(fig):
    handles = [Line2D([], [], color=DETECTOR_COLORS[d], marker="o", markersize=4, linewidth=1.2) for d, _ in DETECTORS]
    handles += [Line2D([], [], color=INK, linewidth=1.2, linestyle=PERIOD_LINES[p]) for p in ("test", "development")]
    labels = [name for _, name in DETECTORS] + [PERIOD_NAMES[p] for p in ("test", "development")]
    fig.legend(handles, labels, loc="outside upper center", ncol=4, frameon=False, handlelength=2.4, columnspacing=1.4)


# Drawn at 8 pt to fit its own width.
def make_figure():
    table = pd.read_csv(TABLE)
    with plt.rc_context(FONT_SIZES):
        fig, axes = plt.subplots(1, 2, figsize=(WIDTH, HEIGHT), layout="constrained")
        panel_silent(axes[0], table)
        panel_tracking(axes[1], table)
        legend(fig)
        save(fig, FIGURE)
