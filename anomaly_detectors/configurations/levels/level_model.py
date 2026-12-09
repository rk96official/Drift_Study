import json
from collections import namedtuple
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from anomaly_detectors.configurations.levels.features import hour_of, hours_of, hour_columns, hour_rows
from anomaly_detectors.configurations.thresholds import trailing_taus
from preprocessing.injection import overlay
from preprocessing.injection.placement import x_columns

# Calibrated frozen keeps the frozen model and predicts each node's log threshold from its telemetry, relative to its anchor month. The
# margin is the smallest grid value whose held-out burden stays within TARGET times trailing frozen.
TARGET, GRID, TRAIL_H, Q = 1.5, np.round(np.arange(0.0, 1.5001, 0.05), 2), 168, 0.99
# Per dataset settings. Below min_windows the CPU level is undefined while M100 falls back to the fixed reference threshold.
LEVEL_SETTINGS = {
    "cpu-partition": SimpleNamespace(
        anchor=("2026-03-01", "2026-04-01"),
        load_start="2026-02-15",
        train_end="2026-08-01",
        stride=6,
        held_out_groups=5,
        live=("2026-05-01", "2026-07-01"),
        min_windows=1000,
        fallback="nan",
        hourly_pool=True,
    ),
    "m100": SimpleNamespace(
        anchor=("2020-08-01", "2020-09-01"),
        load_start="2020-08-01",
        train_end="2021-08-01",
        stride=6,
        held_out_groups=5,
        live=("2021-01-01", "2021-03-01"),
        min_windows=480,
        fallback="tau",
        hourly_pool=False,
    ),
}
# Feature rows to build for one record under one fault family, or natural for the recording without a fault.
RecordTask = namedtuple("RecordTask", "dataset_name dataset record family k nodes wanted end")


def level_regressor():
    return HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, random_state=0)


# The level model uses the detector channels without the total power columns.
def level_channels(dataset):
    return [c for c in x_columns(dataset) if not c.startswith("total")]


def stream_scores(streams, node):
    frame = pd.read_parquet(streams / f"{node}.parquet")
    frame = frame[frame.valid & np.isfinite(frame.score)]
    return frame.timestamp.to_numpy().astype("datetime64[m]"), frame.score.to_numpy(np.float64)


def natural_target(settings, streams, node, tau_fixed):
    return target_from(settings, *stream_scores(streams, node), tau_fixed)


# Hourly log trailing threshold of a score series and its median over the anchor month.
def target_from(settings, t, s, tau_fixed):
    hours = hours_of(t)
    if settings.fallback == "nan":
        grid = np.arange(hours.min(), hours.max() + 1)
        starts, ends = np.searchsorted(hours, grid), np.searchsorted(hours, grid - TRAIL_H, side="left")
        taus = np.array([np.quantile(s[a:b], Q) if b - a >= settings.min_windows else np.nan for a, b in zip(ends, starts)])
        log_tau = pd.Series(np.log(taus), index=grid)
    else:
        per_hour = trailing_taus(hours, hours + 1, s, np.ones(len(s), bool), (Q,), TRAIL_H, settings.min_windows, tau_fixed)
        log_tau = pd.Series({h: float(np.log(v[0])) for h, v in per_hour.items()})
    inside = (log_tau.index >= hour_of(settings.anchor[0])) & (log_tau.index < hour_of(settings.anchor[1]))
    return log_tau, float(np.nanmedian(log_tau[inside])) if inside.any() else np.nan


def stamp(literal):
    t = pd.Timestamp(literal)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


# Feature rows of one node at the wanted hours, with any registered fault applied.
def node_rows(settings, dataset, paths, node, wanted, end):
    stamps, _, values = overlay.load_node(dataset, node, paths, stamp(settings.load_start), stamp(end))
    return pd.DataFrame(hour_rows(stamps, values, wanted, settings.anchor), index=np.asarray(wanted), columns=hour_columns(len(paths)))


# Every hour after the anchor month, or on M100 every sixth hour plus the margin selection window.
def pool_hours(settings):
    if settings.hourly_pool:
        return np.arange(hour_of(settings.anchor[1]), hour_of(settings.train_end))
    return np.union1d(
        np.arange(hour_of(settings.anchor[1]), hour_of(settings.train_end), settings.stride),
        np.arange(hour_of(settings.live[0]), hour_of(settings.live[1])),
    )


def pool_task(task):
    dataset_name, dataset, node = task
    settings = LEVEL_SETTINGS[dataset_name]
    return (
        node_rows(settings, dataset, level_channels(dataset), node, pool_hours(settings), settings.train_end)
        .assign(node=node)
        .rename_axis("hour")
        .reset_index()
    )


# Feature rows of a record's nodes without a fault or under one fault family.
def record_task(task):
    dataset_name, dataset, record, family, k, nodes, wanted, end = task
    settings = LEVEL_SETTINGS[dataset_name]
    overlay.clear()
    if family != "natural":
        overlay.register(dataset, record, family, k)
    rows = [
        node_rows(settings, dataset, level_channels(dataset), n, wanted, end)
        .assign(node=n, family=family)
        .rename_axis("hour")
        .reset_index()
        for n in nodes
    ]
    overlay.clear()
    return pd.concat(rows, ignore_index=True)


# Pool rows that train the model are the given nodes on every sixth hour before the training end with a known target.
def training_rows(settings, rows, nodes, y):
    hour = rows.hour.to_numpy()
    return (
        rows.node.isin(nodes).to_numpy()
        & ((hour - hour_of(settings.anchor[1])) % settings.stride == 0)
        & (hour < hour_of(settings.train_end))
        & np.isfinite(y)
    )


def fit(settings, rows, y, nodes, threads):
    train = training_rows(settings, rows, nodes, y)
    columns = [c for c in rows.columns if c not in ("hour", "node", "family")]
    with threadpool_limits(threads, user_api="openmp"):
        return level_regressor().fit(rows.loc[train, columns].to_numpy(np.float32), y[train]), int(train.sum())


def predict(model, rows, threads):
    columns = [c for c in rows.columns if c not in ("hour", "node", "family")]
    with threadpool_limits(threads, user_api="openmp"):
        return model.predict(rows[columns].to_numpy(np.float32))


def pool_targets(settings, rows, targets):
    y = np.full(len(rows), np.nan, np.float32)
    for node, idx in rows.groupby("node").indices.items():
        log_tau, anchor = targets[node]
        y[idx] = (log_tau.reindex(rows.hour.to_numpy()[idx]) - anchor).to_numpy(np.float32)
    return y


# Predictions for each pool node from a model that never saw it, with the nodes split into held-out groups.
def held_out_predictions(settings, rows, y, nodes, threads):
    node_groups = {n: i % settings.held_out_groups for i, n in enumerate(sorted(nodes))}
    pred = pd.Series(np.nan, index=pd.MultiIndex.from_arrays([rows.node, rows.hour]))
    for k in range(settings.held_out_groups):
        model, _ = fit(settings, rows, y, [n for n in nodes if node_groups[n] != k], threads)
        held = rows.node.map(node_groups).to_numpy() == k
        pred[held] = predict(model, rows[held], threads)
    return pred


def node_margins(settings, streams, node, pred, target, tau_fixed):
    return margins_from(settings, *stream_scores(streams, node), pred, target, tau_fixed)


# How far each log score sits above the predicted level over the selection window, with the trailing frozen alarms for comparison.
def margins_from(settings, t, s, pred, target, tau_fixed):
    keep = (t >= np.datetime64(settings.live[0])) & (t < np.datetime64(settings.live[1]))
    hours, scores = hours_of(t[keep]), np.log(np.maximum(s[keep], 1e-12))
    log_tau, anchor = target
    if settings.fallback == "nan":
        own = log_tau.reindex(hours).to_numpy()
        admit = np.where(np.isfinite(own), scores > own, False)
    else:
        per_hour = trailing_taus(hours_of(t), hours_of(t) + 1, s, np.ones(len(s), bool), (Q,), TRAIL_H, settings.min_windows, tau_fixed)
        own = np.log(np.array([per_hour[h][0] for h in hours]))
        admit = scores > own
    p = pred.reindex(hours).to_numpy()
    return np.where(np.isfinite(p), scores - anchor - p, scores - own), admit


# Burden relative to trailing frozen at every margin, and the smallest margin within the target.
def select_margin(margins, grid=GRID, target=TARGET):
    base = float(np.mean([a.mean() for _, a in margins]))
    curve = pd.DataFrame(
        [dict(b=float(b), pool_fraction=float(np.mean([(z > b).mean() for z, _ in margins])), admit_all=base) for b in grid]
    )
    curve["ratio"] = curve.pool_fraction / curve.admit_all
    ok = curve[curve.ratio <= target]
    return (float(ok.b.min()) if len(ok) else float(grid[-1])), curve


# Hourly log threshold of each record row, the prediction plus the node's anchor and the margin.
def levels(model, rows, anchors, margin, threads):
    log_tau = predict(model, rows, threads) + rows.node.map(anchors).to_numpy() + margin
    return pd.DataFrame(dict(node=rows.node, family=rows.family, hour=rows.hour, log_tau=log_tau.astype(np.float32)))


def write_levels(folder, table, record, name="frozen_level_reference"):
    folder.mkdir(parents=True, exist_ok=True)
    table.to_parquet(folder / f"{name}.parquet", index=False)
    (folder / f"{name}.json").write_text(json.dumps(record, indent=1, default=str))
