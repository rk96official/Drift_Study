from types import SimpleNamespace

import duckdb
import numpy as np
import pandas as pd

from anomaly_detectors.data.datasets import naive_utc
from anomaly_detectors.data.windows import draw_windows, window_all, window_validity
from preprocessing.injection import overlay

DAY_MIN = 1440
# Each refit learns from the 28 days that end one day before deployment and validates on their last 4 days. Every scored month is preceded
# by a 7-day calibration week, thresholds trail 7 days and masked alarms are padded by 60 minutes.
SCHEDULE = dict(
    refit_min=28 * DAY_MIN, delay_min=DAY_MIN, validation_min=4 * DAY_MIN, seed_min=7 * DAY_MIN, trail_min=7 * DAY_MIN, pad_min=60
)
M100_DEPLOYMENTS = tuple(d.strftime("%Y-%m-%d") for d in pd.date_range("2020-08-01", "2022-09-01", freq="MS"))
# Refit data whose training or validation part holds less than this share of its expected windows is not refit.
MIN_POOL = 0.25
# The oracle that knows only the fault times leaves out injected windows and nothing else.
INJECTED = "injected"


# On the CPU partition a record covers its deployment month and the next one.
def cpu_plan(record):
    return SimpleNamespace(
        deployments=(record["deployment"], record["following"]),
        stream_end=record["horizon_end"][:10],
        step_min=1,
        min_windows=1000,
        oracle_labels=("fault",),
        frozen_from=None,
        **SCHEDULE,
    )


# On M100 every month from Aug 2020 to Sep 2022 is a deployment, so each record's two months keep the random seeds of the full plan.
def m100_plan():
    return SimpleNamespace(
        deployments=M100_DEPLOYMENTS,
        stream_end="2022-09-29",
        step_min=15,
        min_windows=480,
        oracle_labels=("fault", "ambiguous", "excluded"),
        frozen_from="2020-07-01",
        **SCHEDULE,
    )


def utc(literal):
    return pd.Timestamp(literal, tz="UTC")


def minutes(n):
    return pd.Timedelta(minutes=n)


def window_span(window, plan):
    return np.timedelta64((window - 1) * plan.step_min, "m")


# Start, validation start and end of the refit data for deployment D, which are D minus 29, 5 and 1 days.
def refit_period(deployment, plan):
    end = utc(deployment) - minutes(plan.delay_min)
    return end - minutes(plan.refit_min), end - minutes(plan.validation_min), end


# Calibration week start, scored start and scored end of deployment D. The last deployment runs to the stream end.
def segment_bounds(deployment, plan):
    d = utc(deployment)
    later = [utc(x) for x in plan.deployments if utc(x) > d]
    return d - minutes(plan.seed_min), d, later[0] if later else utc(plan.stream_end)


# The frozen detector scores one long segment from the first deployment to the stream end.
def frozen_segment(plan):
    first = utc(plan.deployments[0])
    return (utc(plan.frozen_from) if plan.frozen_from else first - minutes(plan.seed_min)), first, utc(plan.stream_end)


def deployment_key(deployment):
    return utc(deployment).strftime("%Y%m%d")


# Regime, fault flag and oracle flag of every node minute in [start, end). The oracle flag marks the labels the plan's oracle leaves out.
def minute_labels(dataset, start, end, oracle_labels):
    quoted = ", ".join(f"'{label}'" for label in oracle_labels)
    frame = duckdb.connect().execute(f"""
        select node, cast("timestamp" at time zone 'UTC' as timestamp) ts, regime, ("label" = 'fault') fault, ("label" in ({quoted})) oracle
        from '{dataset.prep / "evaluation" / f"sample_labels_{dataset.component}.parquet"}'
        where "timestamp" >= '{start.isoformat()}' and "timestamp" < '{end.isoformat()}'""").df()
    frame["ts"] = frame.ts.astype("datetime64[ns]")
    return {node: group.set_index("ts") for node, group in frame.groupby("node")}


# Candidate windows of one node for a refit, after the arm drops what it must. The oracle drops labelled or fault windows, the fault-only
# oracle drops injected windows and the filtered arm drops windows touching a flagged alarm minute.
def load_refit_node(dataset, node, channels, window, start, end, labels, exclude, flagged):
    stamps, obs, values = overlay.load_node(dataset, node, channels, start, end)
    valid = window_validity(obs, values, window)[0]
    rows = labels.get(node)
    regime = rows.regime.reindex(stamps).fillna("idle").to_numpy() if rows is not None else np.full(len(stamps), "idle", object)
    per_row = lambda col: rows[col].reindex(stamps).fillna(False).to_numpy(bool) if rows is not None else np.zeros(len(stamps), bool)
    injected, injected_fault = overlay.episode_flags(dataset.component, node, stamps)
    fault_touch = valid & ~window_all(~(per_row("fault") | injected_fault), window)
    oracle_touch = valid & ~window_all(~(per_row("oracle") | injected_fault), window)
    injected_touch = valid & ~window_all(~injected, window)
    flag = np.isin(stamps, flagged.get(node, np.array([], "datetime64[ns]"))) if flagged is not None else np.zeros(len(stamps), bool)
    alarm_touch = valid & ~window_all(~flag, window)
    keep = valid & ~(injected_touch if exclude == INJECTED else oracle_touch if exclude else False) & ~alarm_touch
    ends = np.flatnonzero(keep)
    return dict(
        values=values,
        ends=ends,
        regime=regime[ends],
        stamps=stamps[ends],
        fault=fault_touch[ends],
        event=oracle_touch[ends],
        injected=injected_touch[ends],
        alarm_removed=int(alarm_touch.sum()),
        injected_removed=int(injected_touch.sum()),
    )


# The refit draw of deployment D, with the same regime mix and node cap as the reference draw. Returns None with the counts when a part is
# too small.
def refit_windows(dataset, plan, window, nodes, channels, deployment, rng, exclude, train_windows, flagged=None):
    start, validation_start, end = refit_period(deployment, plan)
    labels = minute_labels(dataset, start, end, plan.oracle_labels)
    # The summaries store the refit period under the key corpus.
    per_node = [load_refit_node(dataset, node, channels, window, start, end, labels, exclude, flagged) for node in nodes]
    injected_removed, alarm_removed = sum(p["injected_removed"] for p in per_node), sum(p["alarm_removed"] for p in per_node)
    per_node = [p for p in per_node if len(p["ends"])]
    if not per_node:
        return None, dict(corpus=[start.isoformat(), end.isoformat()], candidate_windows=0, nodes=0)
    joined = {key: np.concatenate([p[key] for p in per_node]) for key in ("ends", "regime", "stamps", "fault", "event", "injected")}
    owner = np.concatenate([np.full(len(p["ends"]), i) for i, p in enumerate(per_node)])
    boundary, stamps = naive_utc(validation_start), joined["stamps"]
    train_part, val_part = stamps < boundary, stamps >= boundary + window_span(window, plan)
    step = np.timedelta64(plan.step_min, "m")
    expected_train, expected_val = len(nodes) * ((boundary - naive_utc(start)) // step), len(nodes) * ((naive_utc(end) - boundary) // step)
    if train_part.sum() < MIN_POOL * expected_train or val_part.sum() < MIN_POOL * expected_val:
        return None, dict(
            corpus=[start.isoformat(), end.isoformat()],
            candidate_windows=int(len(stamps)),
            train_pool=int(train_part.sum()),
            validation_pool=int(val_part.sum()),
        )
    sets, picked = draw_windows([p["values"] for p in per_node], joined["ends"], owner, joined["regime"], train_part, val_part,
                                min(train_windows, int(train_part.sum())), dataset, window, rng)
    kinds = ("fault", "event") + (("injected",) if overlay.active() else ())
    exposure = {
        f"{part}_{kind}_windows": int(joined[kind][idx].sum())
        for part, idx in (("train", picked["train"]), ("scaler", picked["scaler"]), ("validation", picked["validation"]))
        for kind in kinds
    }
    stats = dict(
        corpus=[start.isoformat(), end.isoformat()],
        validation_start=validation_start.isoformat(),
        exclusion=str(exclude),
        candidate_windows=int(len(stamps)),
        alarm_touched_windows_removed=int(alarm_removed),
        injected_touched_windows_removed=int(injected_removed) if exclude == INJECTED else 0,
        train_pool=int(train_part.sum()),
        validation_pool=int(val_part.sum()),
        train_regimes={k: int(v) for k, v in zip(*np.unique(joined["regime"][picked["train"]], return_counts=True))},
        exposure=exposure,
        nodes=len(per_node),
    )
    return sets, stats
