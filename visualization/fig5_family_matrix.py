import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Polygon

from evaluation.frontier import REFERENCE, frontier, interp, matched_b, paired_nodes, two_stage
from visualization.common import DBL_W, FS, INK, SECONDARY, cpu_dir, data_dir, save

# Fig. 5 shows the change in the alarm-rate difference D of every configuration against its frozen version for the general faults, in the test period at
# background alarms matched to 1.5 times the frozen rate. Detector panels split each cell between MLP-AE and GRU.
FIGURE, OUTPUT = "fig5_family_matrix", "family_matrix.csv"
TARGET = 1.5
FAMILIES = ("offset", "ramp", "variance", "stuck", "corr_break")
FROZEN = "frozen:own_trailing"
FAMILY_LABELS = {"offset": "Offset", "ramp": "Ramp", "variance": "Variance", "stuck": "Stuck", "corr_break": "Corr.\nbreak"}
CONTROLLED = ("Calibrated frozen", "Local", "Rate-matched local", "Shared", "Monthly, all data", "Monthly, self-masked", "Monthly, fault-excluded")
PUBLISHED = ("Tuned CANDI", "Tuned M2N2", "MemStream", "MemStream, unrestricted", "Le et al.", "Le et al., unrestricted")
OWN = ("MemStream", "MemStream, unrestricted", "Le et al.", "Le et al., unrestricted")
GROUP_STARTS = ("Local", "Shared", "Monthly, all data", "MemStream", "Le et al.")
ROW_LABELS = {"Calibrated frozen": "Calibrated\nfrozen", "Rate-matched local": "Local, step\nscaled by $1/N$",
              "Monthly, all data": "Monthly,\nall data", "Monthly, self-masked": "Monthly,\nself-masked", "Monthly, fault-excluded": "Monthly,\nfault-excluded",
              "Tuned CANDI": "CANDI", "Tuned M2N2": "M2N2", "MemStream, unrestricted": "MemStream,\nunrestricted", "Le et al., unrestricted": "Le et al.,\nunrestricted"}
DIVERGING = LinearSegmentedColormap.from_list("loss_gain", ["#B2182B", "#EF8A62", "#F2F2F2", "#67A9CF", "#2166AC"])
KEY_FILLS = ("#E4E4E4", "#CFCFCF")
FONT_SIZE, CELL_FONT = 1.3 * FS, 1.25 * FS
FONT_KEYS = ("font.size", "axes.labelsize", "xtick.labelsize", "ytick.labelsize", "legend.fontsize")
CELL_W, ROW_H, TOP, LEFT, LABEL_GAP, CAPTION, BAR_H, BOTTOM = 0.522, 0.36, 0.4, 1.0, 0.86, 0.32, 0.09, 0.08
COLUMN_GAP, ROW_GAP, FAMILY_GAP = 0.06, 0.08, 0.34
KEY_GAP, OWN_KEY_AT, BAR_KEY_AT, BAR_KEY_W = -0.12, 3.6, 6.9, 2.7
PAD_X, PAD_Y = 0.07, 0.09


# The colour scale runs to the largest absolute cell, rounded up to a multiple of five percentage points.
def color_limit(table):
    return 5 * np.ceil(table.delta.abs().max() / 5)


# A cell is bold when its 95 % interval excludes zero.
def established(row):
    return row.lo95_2stage > 0 or row.hi95_2stage < 0


# Cell text with one decimal. A bold difference too small for one decimal keeps two, or shows below 0.01 with its sign.
def value_text(value, settled):
    if abs(value) >= 0.05:
        return f"{value:+.1f}".replace("-", "−")
    if not settled:
        return "0.0"
    sign = "+" if value > 0 else "−"
    return f"{sign}{abs(value):.2f}" if abs(value) >= 0.005 else f"{sign}<0.01"


def cell_index(table):
    return {(r.panel, r.configuration, r.family): r for r in table.itertuples()}


# Top of every row in row units, with a small gap between rows and a larger one before each group, and the panel's height.
def row_tops(order):
    tops, y = [], 0.0
    for i, configuration in enumerate(order):
        if i:
            y += FAMILY_GAP if configuration in GROUP_STARTS else ROW_GAP
        tops.append(y)
        y += 1.0
    return tops, y


def corners(j, top):
    return j + COLUMN_GAP / 2, j + 1 - COLUMN_GAP / 2, top, top + 1


def fill_of(row, norm, limit):
    return DIVERGING(norm(row.delta)), "white" if abs(row.delta) > 0.55 * limit else INK, "bold" if established(row) else "normal"


# One cell, MLP-AE in the upper-left triangle and GRU in the lower-right, or a single value for a method with its own detector.
def cell(ax, j, top, configuration, family, cells, norm, limit):
    x0, x1, y0, y1 = corners(j, top)
    if configuration in OWN:
        row = cells.get(("own", configuration, family))
        if row is not None:
            face, ink, weight = fill_of(row, norm, limit)
            ax.add_patch(Polygon(((x0, y0), (x1, y0), (x1, y1), (x0, y1)), closed=True, facecolor=face, edgecolor="none"))
            ax.text((x0 + x1) / 2, (y0 + y1) / 2, value_text(row.delta, established(row)), ha="center", va="center", fontsize=CELL_FONT, color=ink,
                    fontweight=weight)
        return
    parts = (("mlp_ae", ((x0, y0), (x1, y0), (x0, y1)), (x0 + PAD_X, y0 + PAD_Y), ("left", "top")),
             ("gru", ((x1, y0), (x1, y1), (x0, y1)), (x1 - PAD_X, y1 - PAD_Y), ("right", "bottom")))
    for detector, shape, at, (ha, va) in parts:
        row = cells.get((detector, configuration, family))
        if row is not None:
            face, ink, weight = fill_of(row, norm, limit)
            ax.add_patch(Polygon(shape, closed=True, facecolor=face, edgecolor="none"))
            ax.text(*at, value_text(row.delta, established(row)), ha=ha, va=va, fontsize=CELL_FONT, color=ink, fontweight=weight)
    ax.plot([x0, x1], [y1, y0], color="white", linewidth=0.8, solid_capstyle="butt")


def panel(ax, order, cells, norm, limit):
    tops, total = row_tops(order)
    for configuration, top in zip(order, tops):
        for j, family in enumerate(FAMILIES):
            cell(ax, j, top, configuration, family, cells, norm, limit)
    ax.set_xlim(0, len(FAMILIES))
    ax.set_ylim(total, 0)
    ax.set_xticks([j + 0.5 for j in range(len(FAMILIES))])
    ax.set_xticklabels([FAMILY_LABELS[f] for f in FAMILIES], linespacing=0.95)
    ax.xaxis.tick_top()
    ax.set_yticks([t + 0.5 for t in tops])
    ax.set_yticklabels([ROW_LABELS.get(c, c) for c in order], linespacing=0.95)
    ax.tick_params(length=0, pad=3)
    for side in ax.spines.values():
        side.set_visible(False)
    return total


# Key explaining the split and the whole cell.
def key(ax):
    x0, x1, y0, y1 = corners(0, 0)
    ax.add_patch(Polygon(((x0, y0), (x1, y0), (x0, y1)), closed=True, facecolor=KEY_FILLS[0], edgecolor="none"))
    ax.add_patch(Polygon(((x1, y0), (x1, y1), (x0, y1)), closed=True, facecolor=KEY_FILLS[1], edgecolor="none"))
    ax.plot([x0, x1], [y1, y0], color="white", linewidth=0.8, solid_capstyle="butt")
    u0, u1, _, _ = corners(OWN_KEY_AT, 0)
    ax.add_patch(Polygon(((u0, y0), (u1, y0), (u1, y1), (u0, y1)), closed=True, facecolor=KEY_FILLS[0], edgecolor="none"))
    ax.text(1.15, 0.5, "MLP-AE upper left;\nGRU lower right", ha="left", va="center", color=SECONDARY, linespacing=0.95)
    ax.text(OWN_KEY_AT + 1.15, 0.5, "Method's own\narchitecture", ha="left", va="center", color=SECONDARY, linespacing=0.95)
    ax.set_xlim(0, BAR_KEY_AT)
    ax.set_ylim(1, 0)
    ax.axis("off")


# Two top-aligned panels with the cell key and the colour bar in one row beneath them.
def draw_figure(table):
    limit = color_limit(table)
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-limit, vmax=limit)
    cells = cell_index(table)
    width = len(FAMILIES) * CELL_W
    rows_a, rows_b = row_tops(CONTROLLED)[1], row_tops(PUBLISHED)[1]
    height = TOP + max(rows_a, rows_b) * ROW_H + CAPTION + KEY_GAP + ROW_H + BOTTOM
    top, x_b = height - TOP, LEFT + width + LABEL_GAP
    box = lambda x, y, w, h: (x / DBL_W, y / height, w / DBL_W, h / height)
    fig = plt.figure(figsize=(DBL_W, height))
    for x, order, rows, title in ((LEFT, CONTROLLED, rows_a, "(a) Controlled update configurations"), (x_b, PUBLISHED, rows_b, "(b) Published adaptive methods")):
        ax = fig.add_axes(box(x, top - rows * ROW_H, width, rows * ROW_H))
        panel(ax, order, cells, norm, limit)
        ax.set_xlabel(title, labelpad=4)
    row_y = BOTTOM
    row_x = (LEFT + x_b + width) / 2 - (BAR_KEY_AT + BAR_KEY_W) * CELL_W / 2
    key(fig.add_axes(box(row_x, row_y, BAR_KEY_AT * CELL_W, ROW_H)))
    bar_ax = fig.add_axes(box(row_x + BAR_KEY_AT * CELL_W, row_y + (ROW_H - BAR_H) / 2 - 0.04, BAR_KEY_W * CELL_W, BAR_H))
    bar = fig.colorbar(ScalarMappable(norm=norm, cmap=DIVERGING), cax=bar_ax, orientation="horizontal")
    bar.set_label("Change in $D$ (percentage points)", labelpad=2)
    bar_ax.xaxis.set_label_position("top")
    bar.outline.set_visible(False)
    bar_ax.tick_params(length=2, pad=1)
    save(fig, FIGURE, pad=0.08)


def make_figure():
    with plt.rc_context({key: FONT_SIZE for key in FONT_KEYS}):
        draw_figure(pd.read_csv(data_dir() / OUTPUT))


# Rows of the detector panels as label, adapted spec, frozen spec and source read. CANDI and M2N2 use the setting selected on development data.
def backbone_rows(candi, m2n2):
    return (("Calibrated frozen", "frozen:level_reference", FROZEN, "main"), ("Local", "node_local:own_trailing", FROZEN, "main"),
            ("Rate-matched local", "rate_matched:own_trailing", FROZEN, "main"), ("Shared", "fleet:own_trailing", FROZEN, "main"),
            ("Tuned CANDI", f"{candi}:own_trailing", FROZEN, "tuned"), ("Tuned M2N2", f"{m2n2}:own_trailing", FROZEN, "tuned"),
            ("Monthly, all data", "monthly_blind:own_trailing", FROZEN, "monthly"), ("Monthly, self-masked", "monthly_filtered:own_trailing", FROZEN, "monthly"),
            ("Monthly, fault-excluded", "monthly_oracle_pert:own_trailing", FROZEN, "monthly"))


# Rows of the methods that bring their own detector, each against its own frozen version, with MemStream writing its memory in time order.
OWN_ROWS = (("MemStream", "memstream_ordered:own_trailing", "memstream_frozen:own_trailing", "tuned"),
            ("MemStream, unrestricted", "memstream_unrestricted_ordered:own_trailing", "memstream_frozen:own_trailing", "tuned"),
            ("Le et al.", "le:own_trailing", "le_frozen:own_trailing", "tuned"), ("Le et al., unrestricted", "le_unrestricted:own_trailing", "le_frozen:own_trailing", "tuned"))


# Saved rows with and without faults of one read, main for the adapters, tuned for the published methods and monthly for retraining.
def load(detector, source):
    folder = cpu_dir(detector, "test") / ("tuned" if source == "tuned" else "")
    prefix = {"tuned": "selective_rows", "monthly": "monthly_rows"}.get(source, "rows")
    return pd.read_parquet(folder / f"{prefix}_injected.parquet"), pd.read_parquet(folder / f"{prefix}_natural.parquet")


def tuned_settings(inj):
    names = sorted({s.split(":")[0] for s in inj.spec.unique()})
    return next(n for n in names if n.startswith("candi_")), next(n for n in names if n.startswith("m2n2_"))


# The threshold margin of every spec at the burden target per rotation, and the alarm-rate difference D of every spec, family and node at that margin.
def matched_d(inj, nat, specs):
    out = []
    for rotation, record in enumerate(sorted(inj.record.unique())):
        rows, natural = inj[inj.record == record], nat[nat.record == record]
        bstar = matched_b(frontier(rows, natural), TARGET)
        part = rows[rows.spec.isin(specs)].assign(attr=lambda f: f.detected - f.twin)
        out += [dict(rotation=rotation, record=record, spec=spec, family=family, node=node, d=interp(bstar[spec], g.b, g.attr))
                for (spec, family, node), g in part.groupby(["spec", "family", "node"]) if np.isfinite(bstar.get(spec, np.nan))]
    return pd.DataFrame(out)


# Cells of one panel, the paired change in D of every row and family with its two-stage 95 % interval.
def panel_cells(panel, detector, rows, rng):
    cells = []
    for source in ("main", "tuned", "monthly"):
        chosen = [r for r in rows if r[3] == source]
        if not chosen:
            continue
        inj, nat = load(detector, source)
        specs = sorted({s for r in chosen for s in (r[1], r[2])} | {REFERENCE})
        d = matched_d(inj, nat, specs)
        for label, a, b, _ in chosen:
            for family in FAMILIES:
                part = d[d.family == family]
                wide = part.pivot_table(index="node", columns="spec", values="d").assign(rotation=part.groupby("node").rotation.first())
                if a not in wide or b not in wide:
                    continue
                p, t = paired_nodes(wide, a, b, rng), two_stage(wide, a, b, rng)
                cells.append(dict(panel=panel, configuration=label, family=family, delta=100 * p["mean"], lo95_2stage=100 * t["lo95_2stage"],
                                  hi95_2stage=100 * t["hi95_2stage"]))
    return cells


# Data step of Fig. 5, the change in D of every configuration and general fault family against its frozen version, written to family_matrix.csv.
def write_family_matrix():
    rng, cells = np.random.default_rng(0), []
    for detector in ("mlp_ae", "gru"):
        candi, m2n2 = tuned_settings(load(detector, "tuned")[0])
        cells += panel_cells(detector, detector, backbone_rows(candi, m2n2), rng)
    cells += panel_cells("own", "mlp_ae", OWN_ROWS, rng)
    pd.DataFrame(cells).to_csv(data_dir() / OUTPUT, index=False)


if __name__ == "__main__":
    write_family_matrix()
