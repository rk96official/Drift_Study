import os
from pathlib import Path

import numpy as np
import pandas as pd

from preprocessing.tables import REPO

# Flatline holds one value too long, active flatline holds it while the node's load changes, and rate catches a one-row step above a
# reference quantile. evaluation/sensor_screen.py and evaluation/m100_screen.py fit their limits.
RULES = ("flatline", "active_flatline", "rate")
ACTIVITY = ("cpuusage", "systeminputpower")
FLAT_GRID = (5, 10, 15, 30, 60, 120, 240, 480, 960, 1440, 2880, 5760, 10080)
ACTIVE_GRID = (5, 10, 20, 30, 60, 120, 240, 480, 960, 1920)
EVALUATION_RESULTS = Path(os.getenv("DRIFT_RESULTS", REPO / "results")) / "evaluation"


# Rows each channel has kept the same value, counted at every row and reset by a change or a missing cell.
def constant_age(values):
    rows = np.arange(len(values))[:, None]
    change = np.ones(values.shape, bool)
    change[1:] = ~(values[1:] == values[:-1])
    return rows - np.maximum.accumulate(np.where(change, rows, 0), axis=0)


# How many times CPU usage or input power moved since each channel last changed. The activity channels themselves get 0.
def active_age(values, channels):
    rows = np.arange(len(values))
    act = [channels.index(c) for c in ACTIVITY if c in channels]
    moved = np.zeros(len(values), bool)
    moved[1:] = np.any(values[1:, act] != values[:-1, act], axis=1) & np.all(
        np.isfinite(values[1:, act]) & np.isfinite(values[:-1, act]), axis=1
    )
    count = np.cumsum(moved)
    change = np.ones(values.shape, bool)
    change[1:] = ~(values[1:] == values[:-1])
    last = np.maximum.accumulate(np.where(change, rows[:, None], 0), axis=0)
    out = count[:, None] - count[last]
    out[:, act] = 0
    return out


def steps(values):
    out = np.full(values.shape, np.nan, np.float32)
    out[1:] = np.abs(values[1:] - values[:-1])
    return out


# Flags of each check per row over any channel, and per channel. The value columns follow the order of limits.channel.
def flags(values, limits):
    flat_min, active_min = limits.flatline_min.to_numpy(dtype=float), limits.active_min.to_numpy(dtype=float)
    flat = constant_age(values) >= np.where(np.isfinite(flat_min), flat_min, np.inf)[None, :]
    active = active_age(values, list(limits.channel)) >= np.where(np.isfinite(active_min), active_min, np.inf)[None, :]
    with np.errstate(invalid="ignore"):
        rate = steps(values) > limits.rate_max.to_numpy()[None, :]
    per_channel = dict(flatline=flat, active_flatline=active, rate=rate)
    return {rule: m.any(axis=1) for rule, m in per_channel.items()}, per_channel


def thresholds_path(dataset="cpu-partition"):
    return EVALUATION_RESULTS / dataset / "screen" / "thresholds.csv"


# Fitted limits of one alpha in the given channel order.
def load_limits(alpha, channels, dataset="cpu-partition"):
    path = thresholds_path(dataset)
    if not path.exists():
        raise SystemExit(f"{path} missing, run the {dataset} screen read first")
    table = pd.read_csv(path)
    table = table[np.isclose(table.alpha, alpha)].set_index("channel")
    if table.empty:
        raise SystemExit(f"{path} has no rows for alpha {alpha:g}")
    return table.reindex(channels).reset_index()
