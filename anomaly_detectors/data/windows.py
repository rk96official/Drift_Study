import time

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from anomaly_detectors.data.datasets import naive_utc, naive_utc_array
from preprocessing.injection.placement import load_node

MAX_MISSING_PER_MINUTE = 0.10
MAX_MISSING_CELL_FRACTION = 0.05
NODE_REGIME_CAP = 0.2


# A window is valid when every row was observed with at most 10 % of channels missing and at most 5 % of all its cells are missing.
def window_validity(obs, values, length):
    valid, missing = np.zeros(len(obs), bool), np.zeros(len(obs), np.int32)
    if len(obs) < length:
        return valid, missing
    missing_per_row = np.isnan(values).sum(axis=1)
    row_ok = (obs > 0) & (missing_per_row <= MAX_MISSING_PER_MINUTE * values.shape[1])
    missing_windows = sliding_window_view(missing_per_row, length).sum(axis=1)
    valid[length - 1 :] = (sliding_window_view(row_ok.astype(np.int8), length).min(axis=1) > 0) & (
        missing_windows <= MAX_MISSING_CELL_FRACTION * length * values.shape[1]
    )
    missing[length - 1:] = missing_windows
    return valid, missing


def gather_windows(values, ends, length):
    return values[np.asarray(ends)[:, None] + np.arange(-length + 1, 1)[None, :]]


# True at a row when every row of the window ending there is flagged.
def window_all(flags, length):
    out = np.zeros(len(flags), bool)
    if len(flags) >= length:
        out[length - 1:] = sliding_window_view(flags.astype(np.int8), length).min(axis=1) > 0
    return out


def reference_mask(dataset):
    mask = pd.read_parquet(
        dataset.prep / "evaluation" / dataset.mask_file,
        columns=["timestamp", "node", "component", "usable_for_reference", "allocation_regime"],
    )
    mask["timestamp"] = naive_utc_array(mask.timestamp)
    return mask[(mask.component == dataset.component) & (mask.timestamp >= naive_utc(dataset.reference[0]))]


def reference_nodes(mask):
    return sorted(mask[mask.usable_for_reference].node.unique().tolist())


# Telemetry of one node over the reference period with the ends of its valid windows whose rows are all usable, and their regime and time.
def load_reference_node(dataset, node, channels, mask, window):
    stamps, obs, values = load_node(dataset, node, channels, *dataset.reference)
    rows = mask[mask.node == node].set_index("timestamp").reindex(stamps)
    valid, _ = window_validity(obs, values, window)
    usable = window_all(rows.usable_for_reference.fillna(False).to_numpy(), window)
    ends = np.flatnonzero(valid & usable)
    return values, ends, rows.allocation_regime.to_numpy()[ends], stamps[ends]


# Draw window ends per regime by the mix, with replacement when a regime is short, and let no node give more than NODE_REGIME_CAP of a
# regime.
def draw_by_regime(regimes, owner, allowed, size, mix, rng):
    picks = []
    for regime, share in mix.items():
        pool = np.flatnonzero(allowed & (regimes == regime))
        if len(pool) == 0:
            continue
        counts = np.bincount(owner[pool], minlength=owner.max() + 1)
        weight = np.minimum(1.0, NODE_REGIME_CAP * len(pool) / counts[owner[pool]])
        n = int(size * share)
        picks.append(rng.choice(pool, n, replace=len(pool) < n, p=weight / weight.sum()))
    return np.concatenate(picks)


# Training, validation and scaler draws from the candidate windows of many nodes, in a fixed order so a seed always gives the same draw.
def draw_windows(node_values, local, owner, regimes, train_part, val_part, train_size, dataset, window, rng):
    train_idx = draw_by_regime(regimes, owner, train_part, train_size, dataset.regime_mix, rng)
    val_pool = np.flatnonzero(val_part)
    val_idx = rng.choice(val_pool, min(dataset.validation_windows, len(val_pool)), replace=False)
    scaler_idx = rng.choice(np.flatnonzero(train_part), min(dataset.scaler_windows, int(train_part.sum())), replace=False)

    def gather(idx):
        return np.concatenate(
            [
                gather_windows(node_values[i], local[idx[owner[idx] == i]], window)
                for i in range(len(node_values))
                if (owner[idx] == i).any()
            ]
        )

    sets = dict(train=gather(train_idx), validation=gather(val_idx), scaler=gather(scaler_idx))
    return sets, dict(train=train_idx, validation=val_idx, scaler=scaler_idx)


# The reference draw a detector trains on. Validation windows come from the last reference days in their natural mix.
def reference_windows(dataset, nodes, channels, window, rng, mask, log=print):
    started, per_node = time.perf_counter(), []
    for node in nodes:
        values, ends, regimes, stamps = load_reference_node(dataset, node, channels, mask, window)
        per_node.append((values, ends, regimes, stamps))
        log(f"  {node}: {len(ends):,} candidate windows {dict(zip(*np.unique(regimes, return_counts=True)))}")
    regimes, stamps = np.concatenate([p[2] for p in per_node]), np.concatenate([p[3] for p in per_node])
    owner, local = np.concatenate([np.full(len(p[1]), i) for i, p in enumerate(per_node)]), np.concatenate([p[1] for p in per_node])
    train_part = stamps < naive_utc(dataset.validation_start)
    val_part = stamps >= naive_utc(dataset.validation_start) + np.timedelta64((window - 1) * dataset.step_min, "m")
    size = min(dataset.train_windows, int(train_part.sum())) if dataset.draw_without_replacement else dataset.train_windows
    sets, picked = draw_windows([p[0] for p in per_node], local, owner, regimes, train_part, val_part, size, dataset, window, rng)
    sets["train_regimes"] = {k: int(v) for k, v in zip(*np.unique(regimes[picked["train"]], return_counts=True))}
    log(
        f"  train {sets['train'].shape} regimes {sets['train_regimes']}, validation {sets['validation'].shape}, "
        f"scaler on {len(picked['scaler']):,} windows, data ready in {time.perf_counter() - started:.0f}s"
    )
    return sets
