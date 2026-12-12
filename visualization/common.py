import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

from anomaly_detectors.data.datasets import CPU_PARTITION, RESULTS

# Figures are sized for two columns of 3.5 in and a text width of 7.16 in, in Arial at one size. Arial is read from the folders in DRIFT_FONT_DIRS.
VISUALIZATION = Path(__file__).resolve().parent
DETECTORS = (("mlp_ae", "MLP-AE"), ("gru", "GRU"))
PERIODS = ("development", "test")
COL_W, DBL_W = 3.5, 7.16
CANVAS_SCALE = 8.8 / COL_W
FS = 15 / CANVAS_SCALE
FONT_STACK = ["Arial", "Liberation Sans", "Nimbus Sans", "DejaVu Sans"]
INK, SECONDARY, MUTED, GRID, BASELINE, SURFACE = "#222222", "#555555", "#8C8C8C", "#D9D9D9", "#BFBFBF", "#FFFFFF"
DETECTOR_COLORS = {"mlp_ae": "#0B2E59", "gru": "#E69F00"}
SPEC_COLORS = {"frozen:level_reference": "#0072B2", "node_local_screened:adaptive_level": "#009E73", "node_local_clean:adaptive_level": "#56B4E9",
               "monthly_blind:fixed": "#117733", "monthly_filtered:fixed": "#228877", "monthly_oracle_pert:fixed": "#6699CC"}


def plots_dir():
    folder = VISUALIZATION / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


# Outputs of the data steps of Figs. 1a and 5.
def data_dir():
    folder = VISUALIZATION / "data"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def cpu_dir(detector, period, seed=0):
    return RESULTS / "evaluation" / "cpu-partition" / f"{detector}_s{seed}" / period


def m100_dir(detector, read, seed=0):
    return RESULTS / "evaluation" / "m100" / f"{detector}_s{seed}" / read


def cpu_placements(record):
    return json.loads((CPU_PARTITION.prep / "placements" / record).read_text())


def apply_style():
    known = {Path(f.fname).name for f in font_manager.fontManager.ttflist}
    for directory in (Path(p) for p in os.getenv("DRIFT_FONT_DIRS", "").split(os.pathsep) if p):
        for path in sorted(directory.glob("Arial*.ttf")):
            if path.name not in known:
                font_manager.fontManager.addfont(str(path))
    scale = CANVAS_SCALE
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": FONT_STACK, "mathtext.fontset": "stixsans", "font.size": FS, "axes.titlesize": FS,
                         "axes.labelsize": FS, "xtick.labelsize": FS, "ytick.labelsize": FS, "legend.fontsize": FS, "axes.linewidth": 1.1 / scale,
                         "lines.linewidth": 2.0 / scale, "lines.markersize": 3.5, "lines.solid_capstyle": "round",
                         "grid.linewidth": 0.6 / scale, "grid.alpha": 0.45, "grid.color": GRID, "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK,
                         "ytick.color": INK, "xtick.major.width": 1.1 / scale, "ytick.major.width": 1.1 / scale, "xtick.major.size": 2.2, "ytick.major.size": 2.2,
                         "xtick.minor.size": 1.5, "ytick.minor.size": 1.5, "axes.labelpad": 7.0 / scale, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.axisbelow": True, "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE, "savefig.dpi": 600, "pdf.fonttype": 42, "legend.frameon": False,
                         "legend.handlelength": 1.6, "legend.columnspacing": 1.0})


# Light grid on the value axis only, no top or right spines.
def style_axes(ax, grid="y"):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if grid:
        ax.grid(True, axis=grid, color=GRID, linewidth=0.6 / CANVAS_SCALE, alpha=0.45)
    ax.set_axisbelow(True)


# Panel caption written as the last line of its x label.
def caption(ax, letter, text):
    label = ax.get_xlabel()
    line = f"({letter}) {text}"
    ax.set_xlabel(f"{label}\n{line}" if label else line, linespacing=1.6)


# Save as a 600 dpi PNG and a vector PDF, cropped to the content with a pad in inches.
def save(fig, name, pad=0.02):
    for suffix in ("png", "pdf"):
        fig.savefig(plots_dir() / f"{name}.{suffix}", bbox_inches="tight", pad_inches=pad)
    plt.close(fig)
