import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.transforms import blended_transform_factory

from visualization.common import DBL_W, DETECTORS, FS, GRID, INK, MUTED, SECONDARY, SPEC_COLORS, caption, cpu_dir, save, style_axes

# Fig. 3 compares calibrated frozen with local adaptation on the 7-day 9 C ramp, at background episodes matched to 1.5 times trailing frozen.
FIGURE = "fig3_thermal_visibility"
FAMILY = "heat7dk9"
SPECS = (("frozen:level_reference", "Calibrated frozen"), ("node_local_screened:adaptive_level", "Local"))
PANELS = (("detected", "Detected at least once (%)", "Initial detection", np.mean, 100, (0, 100), "%"),
          ("silent", "Silent fault-days (%)", "Continued visibility", np.mean, 100, (0, 100), "%"),
          ("longest", "Median longest silent interval (days)", "Longest silent interval", np.median, 1, (0, 60), " d"))
BOOT = 2000
GROUP_GAP = 0.7
FONT_SIZE = 1.3 * FS
FONT_KEYS = ("font.size", "axes.labelsize", "xtick.labelsize", "ytick.labelsize", "legend.fontsize")


def placement_rows(detector):
    rows = pd.read_parquet(cpu_dir(detector, "test") / "heat9" / "screened" / "extras" / "runs" / "retention_rows.parquet")
    keep = (rows.family == FAMILY) & (rows.match == "episodes") & np.isclose(rows.target, 1.5) & rows.spec.isin([s for s, _ in SPECS])
    return rows[keep].assign(detected=lambda f: f.detected.astype(float), silent=lambda f: f.silent_common, longest=lambda f: f.common_longest.astype(float))


# A statistic of the placements with its 95 % bootstrap interval, drawing rotations and then placements within each drawn rotation.
def two_stage(frame, value, statistic, rng):
    groups = [g[value].to_numpy(float) for _, g in frame.groupby("record")]
    draws = np.empty(BOOT)
    for k in range(BOOT):
        draws[k] = statistic(np.concatenate([rng.choice(groups[i], len(groups[i])) for i in rng.integers(0, len(groups), len(groups))]))
    return float(statistic(frame[value].to_numpy(float))), float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def summary(cells, rng):
    out = []
    for detector, rows in cells.items():
        for spec, label in SPECS:
            part = rows[rows.spec == spec]
            for value, _, _, statistic, scale, _, _ in PANELS:
                estimate, lo, hi = two_stage(part, value, statistic, rng)
                out.append(dict(detector=detector, spec=spec, configuration=label, measure=value, placements=len(part), estimate=scale * estimate,
                                lo=scale * lo, hi=scale * hi))
    return pd.DataFrame(out)


def row_positions():
    return {(det, spec): g * (len(SPECS) + GROUP_GAP) + j for g, (det, _) in enumerate(DETECTORS) for j, (spec, _) in enumerate(SPECS)}


# One panel with each row's estimate, its interval and a value label. The longest-interval panel also marks 7 days.
def draw(ax, table, measure, limits, unit, rows):
    style_axes(ax, grid="x")
    span = limits[1] - limits[0]
    for (det, spec), y in rows.items():
        r = table[(table.detector == det) & (table.spec == spec) & (table.measure == measure)].iloc[0]
        color = SPEC_COLORS[spec]
        ax.hlines(y, r.lo, r.hi, color=color, linewidth=1.4)
        ax.plot([r.estimate], [y], linestyle="none", marker="o", markersize=4.6, color=color, markeredgecolor="white", markeredgewidth=0.6)
        right = r.hi + 0.025 * span <= limits[1] - 0.12 * span
        ax.text(r.hi + 0.025 * span if right else r.lo - 0.025 * span, y, f"{r.estimate:.0f}{unit}", ha="left" if right else "right", va="center",
                color=SECONDARY, bbox=dict(boxstyle="square,pad=0.15", facecolor="white", edgecolor="none"), zorder=3)
    if measure == "longest":
        ax.axvline(7, color=MUTED, linewidth=0.7, linestyle=(0, (2, 2)), zorder=0)
        ax.text(7.8, -0.75, "7 days", color=MUTED, ha="left", va="center")
    ax.set_xlim(limits[0] - 0.02 * span, limits[1] + 0.02 * span)
    ax.set_ylim(max(rows.values()) + 0.6, -1.1)


def label_rows(axes, rows):
    first = axes[0]
    first.set_yticks(list(rows.values()))
    first.set_yticklabels([label for _ in DETECTORS for _, label in SPECS])
    first.tick_params(axis="y", length=0)
    place = blended_transform_factory(first.transAxes, first.transData)
    for det, name in DETECTORS:
        first.text(-0.03, rows[(det, SPECS[0][0])] - 0.7, name, transform=place, ha="right", va="center", color=INK, fontweight="bold")
    divider = (rows[(DETECTORS[0][0], SPECS[-1][0])] + rows[(DETECTORS[-1][0], SPECS[0][0])]) / 2
    for ax in axes:
        ax.axhline(divider, color=GRID, linewidth=0.6)


def make_figure():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        table = summary({det: placement_rows(det) for det, _ in DETECTORS}, np.random.default_rng(0))
    with plt.rc_context({key: FONT_SIZE for key in FONT_KEYS}):
        draw_figure(table)


def draw_figure(table):
    rows = row_positions()
    fig, axes = plt.subplots(1, len(PANELS), figsize=(DBL_W, 0.3 * len(rows) + 1.15), sharey=True)
    for ax, (measure, xlabel, title, _, _, limits, unit), letter in zip(axes, PANELS, "abc"):
        draw(ax, table, measure, limits, unit, rows)
        ax.set_xlabel(xlabel)
        caption(ax, letter, title)
    label_rows(axes, rows)
    fig.tight_layout(w_pad=1.6)
    save(fig, FIGURE)
