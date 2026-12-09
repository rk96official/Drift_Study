import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from anomaly_detectors.data.datasets import RESULTS
from visualization.common import DETECTORS, INK, PERIODS, SECONDARY, caption, cpu_dir, save, style_axes

# Fig. 6 shows how the extra silent days of Local over calibrated frozen change with the matched alarm level and the fault size, and how shared adaptation
# changes with the number of faulty nodes.
FIGURE = "fig6_robustness"
LOCAL, FROZEN = "node_local_screened:adaptive_level", "frozen:level_reference"
SHARED_LEVELS = {"FL12": 12, "FL109": 109}
TARGETS, DOSES = (1.0, 1.5, 2.0), (3, 6, 9)
DETECTOR_COLORS = {"mlp_ae": "#004488", "gru": "#BB5566"}
OFFSETS = {"mlp_ae": -1, "gru": 1}
TEXT_W, HEIGHT = 7.0, 1.8
FONT_SIZES = {"font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
              "hatch.linewidth": 0.6}
EXTRA_LABEL = "Extra silent days vs.\ncalibrated frozen (pp)"
SHARED_LABEL = "Silent days, shared (%)"
Y_TICKS = (0, 50, 100)
PERIOD_TINT = {"development": 0.45, "test": 1.0}
PERIOD_HATCH = {"development": "///", "test": None}
PERIOD_NAMES = {"development": "Development", "test": "Test"}
BAR_W = 0.19


# Local minus calibrated frozen silent share on the seven-day ramp at each matched alarm level, in percentage points with two-stage intervals.
def burden_rows():
    out = []
    for det, _ in DETECTORS:
        for period in PERIODS:
            table = pd.read_csv(cpu_dir(det, period) / "heat9" / "screened" / "extras" / "runs" / "retention_by_family.csv")
            keep = (table.family == "heat7dk9") & (table.spec == LOCAL) & (table.versus == FROZEN) & (table.subset == "all") & (table.match == "episodes")
            for r in table[keep].itertuples():
                out.append(dict(panel=f"burden_{period}", detector=det, x=r.target, value=100 * r.vs_mean, lo=100 * r.vs_lo95_2stage, hi=100 * r.vs_hi95_2stage))
    return out


# The same difference at a 3, 6 and 9 C rise, development period, alarms matched at 1.5.
def dose_rows():
    table = pd.read_csv(RESULTS / "evaluation" / "heat_dose" / "dose_silence.csv")
    keep = (table.spec == LOCAL) & (table.versus == FROZEN) & (table.ramp_days == 7) & (table.subset == "all") & (table.match == "episodes") & np.isclose(table.target, 1.5)
    return [dict(panel="dose", detector=r.detector, x=r.rise_c, value=100 * r.vs_mean, lo=100 * r.vs_lo95_2stage, hi=100 * r.vs_hi95_2stage)
            for r in table[keep].itertuples()]


# Silent share of shared adaptation in the test period with 12 and 109 nodes stuck, over the same 12 placements.
def prevalence_rows():
    out = []
    for det, _ in DETECTORS:
        table = pd.read_csv(cpu_dir(det, "test") / "exposure_silence.csv")
        table = table[np.isclose(table.target, 1.5)]
        for key, nodes in SHARED_LEVELS.items():
            r = table[table.spec == f"{key}:own_trailing"].iloc[0]
            out.append(dict(panel="prevalence", detector=det, x=nodes, value=100 * r.silent_common, lo=100 * r.lo95, hi=100 * r.hi95))
    return out


# Colour mixed toward white, an opaque stand-in for transparency.
def tint(color, share):
    return tuple(share * c + (1 - share) * 1.0 for c in to_rgb(color))


def bar_style(color, period):
    return dict(facecolor=tint(color, PERIOD_TINT[period]), hatch=PERIOD_HATCH[period], edgecolor=color, linewidth=0.6)


# Points of each detector joined by a line with 95 % intervals, slightly offset from each other.
def draw(ax, table, panel, ticks, shift, end_labels=False):
    style_axes(ax)
    for det, _ in DETECTORS:
        rows = table[(table.panel == panel) & (table.detector == det)].sort_values("x")
        if rows.empty:
            continue
        x, color = rows.x.to_numpy(float) + OFFSETS[det] * shift, DETECTOR_COLORS[det]
        ax.errorbar(x, rows.value, yerr=[rows.value - rows.lo, rows.hi - rows.value], color=color, linewidth=1.1, elinewidth=1.0, capsize=2.2, capthick=1.0,
                    marker="o", markersize=4.2, zorder=3)
        if end_labels:
            for xi, v, side in ((x[0], rows.value.iloc[0], -1), (x[-1], rows.value.iloc[-1], 1)):
                ax.annotate(f"{v:.0f}%", (xi, v), xytext=(7 * side, 0), textcoords="offset points", ha="left" if side > 0 else "right", va="center",
                            color=SECONDARY)
    ax.set_xticks(ticks)
    ax.set_ylim(0, 100)


# Bars per alarm level for each detector and period, light and hatched for development.
def burden_bars(ax, table):
    style_axes(ax)
    slots = [(det, period) for det, _ in DETECTORS for period in PERIODS]
    for k, (det, period) in enumerate(slots):
        rows = table[(table.panel == f"burden_{period}") & (table.detector == det)].sort_values("x")
        at = np.searchsorted(TARGETS, rows.x.to_numpy()) + (k - (len(slots) - 1) / 2) * BAR_W
        ax.bar(at, rows.value, width=BAR_W, zorder=2, **bar_style(DETECTOR_COLORS[det], period))
        ax.errorbar(at, rows.value, yerr=[rows.value - rows.lo, rows.hi - rows.value], fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.5, capthick=0.6,
                    zorder=3)
    ax.set_xticks(range(len(TARGETS)))
    ax.set_xticklabels([f"{t:.1f}×" for t in TARGETS])
    ax.set_xlim(-0.5, len(TARGETS) - 0.5)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Matched alarm level (× trailing frozen)")
    ax.set_ylabel(EXTRA_LABEL)
    caption(ax, "a", "Alarm burden")


def legend(fig):
    lines = [Line2D([], [], color=DETECTOR_COLORS[d], marker="o", markersize=3.6, linewidth=1.0) for d, _ in DETECTORS]
    swatches = [tuple(Patch(**bar_style(DETECTOR_COLORS[d], p)) for d, _ in DETECTORS) for p in PERIODS]
    labels = [name for _, name in DETECTORS] + [PERIOD_NAMES[p] for p in PERIODS]
    fig.legend(lines + swatches, labels, loc="outside upper center", ncol=4, frameon=False, handlelength=2.6, handleheight=1.0, columnspacing=1.6,
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0.15)})


def draw_figure(table):
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_W, HEIGHT), layout="constrained", width_ratios=(1.5, 1, 1))
    burden_bars(axes[0], table)
    axes[1].sharey(axes[0])
    draw(axes[1], table, "dose", DOSES, 0.12)
    axes[1].set_xlim(2, 10)
    axes[1].set_xlabel("Temperature rise (°C)")
    caption(axes[1], "b", "Fault severity, development")
    draw(axes[2], table, "prevalence", tuple(SHARED_LEVELS.values()), 2, end_labels=True)
    axes[2].set_xlim(-48, 135)
    axes[2].set_xlabel("Nodes with the stuck fault (of 110)")
    axes[2].set_ylabel(SHARED_LABEL)
    caption(axes[2], "c", "Stuck-fault prevalence, test")
    for ax in axes:
        ax.set_yticks(Y_TICKS)
    legend(fig)
    save(fig, FIGURE, pad=0.01)


def make_figure():
    with plt.rc_context(FONT_SIZES):
        draw_figure(pd.DataFrame(burden_rows() + dose_rows() + prevalence_rows()))
