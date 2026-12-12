import matplotlib.pyplot as plt
import pandas as pd

from visualization.common import DBL_W, DETECTORS, FS, INK, SECONDARY, caption, m100_dir, save, style_axes

# Fig. 8 shows the M100 test change from trailing frozen in event recall and in the alarm-rate difference D for five configurations.
FIGURE = "fig8_m100"
ROWS = (("calibrated_frozen", "Calibrated frozen"), ("node_local", "Local"), ("fleet", "Shared"), ("monthly_blind", "Monthly, all data"),
        ("monthly_filtered", "Monthly, self-masked"))
ENDPOINTS = (("event", "Change in event recall (pp)", "Event recall"), ("pert", "Change in alarm difference $D$ (pp)", "Alarm difference $D$"))
FROZEN_COLOR, ADAPTIVE_COLOR = "#0072B2", "#8C8C8C"
BAR_HEIGHT = 0.56
FROZEN_PAIR = ("frozen:level_reference", "frozen:own_trailing", "matched 1.5")
FROZEN_EVENTS = "level:frozen @ matched"
FONT_SIZE = 1.3 * FS
FONT_KEYS = ("font.size", "axes.labelsize", "xtick.labelsize", "ytick.labelsize", "legend.fontsize")


# Calibrated frozen against trailing frozen with alarms matched at 1.5, read from the level tables.
def calibrated_row(detector):
    folder = m100_dir(detector, "levels_crossed")
    pairs, events = pd.read_csv(folder / "pairs.csv"), pd.read_csv(folder / "events.csv")
    a, b, point = FROZEN_PAIR
    p = pairs[(pairs.a == a) & (pairs.b == b) & (pairs.point == point)].iloc[0]
    e = events[events.a == FROZEN_EVENTS].iloc[0]
    return dict(pert_mean=p["mean"], pert_lo=p.lo95_node, pert_hi=p.hi95_node, event_mean=e["diff"], event_lo=e.lo95, event_hi=e.hi95)


# Both changes of every detector and configuration in percentage points with their 95 % intervals.
def endpoint_rows():
    out = []
    for det, _ in DETECTORS:
        table = pd.read_csv(m100_dir(det, "cover_crossed") / "endpoints.csv").set_index("configuration")
        calibrated = calibrated_row(det)
        for key, label in ROWS:
            r = calibrated if key == "calibrated_frozen" else dict(pert_mean=table.loc[key, "pert_mean"], pert_lo=table.loc[key, "pert_lo_node"],
                                                                     pert_hi=table.loc[key, "pert_hi_node"], event_mean=table.loc[key, "event_mean"],
                                                                     event_lo=table.loc[key, "event_lo"], event_hi=table.loc[key, "event_hi"])
            for measure, _, _ in ENDPOINTS:
                out.append(dict(detector=det, configuration=label, measure=measure, value=100 * r[f"{measure}_mean"], lo=100 * r[f"{measure}_lo"],
                                hi=100 * r[f"{measure}_hi"]))
    return pd.DataFrame(out)


# Limits around zero and every interval, padded for the value labels.
def limits(rows):
    low, high = min(rows.lo.min(), 0), max(rows.hi.max(), 0)
    pad = 0.28 * (high - low)
    return low - pad, high + pad


# A bar per configuration with its 95 % interval and a signed value label.
def draw(ax, rows, span):
    style_axes(ax, grid="x")
    ax.axvline(0, color=INK, linewidth=0.8, zorder=4)
    for j, (key, label) in enumerate(ROWS):
        r = rows[rows.configuration == label].iloc[0]
        color = FROZEN_COLOR if key == "calibrated_frozen" else ADAPTIVE_COLOR
        ax.barh(-j, r.value, height=BAR_HEIGHT, color=color, linewidth=0, zorder=2)
        ax.errorbar([r.value], [-j], xerr=[[r.value - r.lo], [r.hi - r.value]], fmt="none", ecolor=INK, elinewidth=0.8, capsize=2.0, capthick=0.8, zorder=3)
        right = r.value >= 0
        ax.annotate(f"{r.value:+.2f}".replace("-", "−"), (r.hi if right else r.lo, -j), xytext=(4 if right else -4, 0), textcoords="offset points",
                    ha="left" if right else "right", va="center", color=SECONDARY)
    ax.set_xlim(*span)
    ax.set_ylim(-len(ROWS) + 0.4, 0.6)


# Detectors as rows and the two measures as columns, with one recall scale for both detectors.
def draw_figure(table):
    fig, axes = plt.subplots(2, 2, figsize=(DBL_W, 3.15), sharey=True)
    event_span = limits(table[table.measure == "event"])
    for row, (det, det_name) in enumerate(DETECTORS):
        for col, (measure, xlabel, title) in enumerate(ENDPOINTS):
            ax = axes[row, col]
            rows = table[(table.detector == det) & (table.measure == measure)]
            draw(ax, rows, event_span if measure == "event" else limits(rows))
            ax.set_xlabel(xlabel)
            caption(ax, "abcd"[2 * row + col], f"{det_name}: {title}")
    for ax in axes[:, 0]:
        ax.set_yticks([-j for j in range(len(ROWS))])
        ax.set_yticklabels([label for _, label in ROWS])
        ax.tick_params(axis="y", length=0)
    fig.tight_layout(h_pad=1.0, w_pad=1.6)
    save(fig, FIGURE)


def make_figure():
    with plt.rc_context({key: FONT_SIZE for key in FONT_KEYS}):
        draw_figure(endpoint_rows())
