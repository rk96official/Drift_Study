from collections import namedtuple
from types import SimpleNamespace

import duckdb
import numpy as np
import pandas as pd

from preprocessing.cpu_partition.config import REFERENCE_WINDOW
from preprocessing.injection.families import AGGREGATES
from preprocessing.m100.build import DEVELOPMENT, REFERENCE, STEP_MIN, TEST, group_root
from preprocessing.tables import CPU_OUT, load_node, master_nodes, x_columns

DAY_MIN, MAX_MISSING_PER_MINUTE = 1440, 0.10
# Shared schedule in grid minutes, the delay before a deployment, the validation tail and the calibration week.
SCHEDULE = dict(delay_min=DAY_MIN, validation_min=4 * DAY_MIN, seed_min=7 * DAY_MIN)
# Monthly deployments, stream end and development span of each fleet. A placement must avoid minutes with the oracle labels.
CPU_PLAN = SimpleNamespace(
    deployments=("2026-03-01", "2026-04-01", "2026-05-01", "2026-06-01", "2026-07-01", "2026-08-01"),
    stream_end="2026-09-01",
    development=("2026-03-01", "2026-08-01"),
    step_min=1,
    benign="non_event",
    oracle_labels=("fault",),
    **SCHEDULE,
)
M100_PLAN = SimpleNamespace(
    deployments=tuple(d.strftime("%Y-%m-%d") for d in pd.date_range("2020-08-01", "2022-09-01", freq="MS")),
    stream_end=TEST[1],
    development=DEVELOPMENT,
    step_min=STEP_MIN,
    benign="supported_benign",
    oracle_labels=("fault", "ambiguous", "excluded"),
    **SCHEDULE,
)
# A fault episode lasts 6 hours on both fleets, and each fleet is split into 12 placement blocks.
EPISODE_MIN, FLEET_UNITS = 360, 12
Fleet = namedtuple("Fleet", "name component prep reference plan")


def cpu_fleet():
    return Fleet("zen4", "zen4", CPU_OUT, REFERENCE_WINDOW, CPU_PLAN)


def m100_fleet(group):
    return Fleet("m100", "m100", group_root(group), REFERENCE, M100_PLAN)


def utc(literal):
    return pd.Timestamp(literal, tz="UTC")


def naive(ts):
    return ts.tz_convert("UTC").tz_localize(None).to_datetime64()


def minutes(n):
    return pd.Timedelta(minutes=n)


# Calibration week start, scored start and scored end of deployment D. The last deployment runs to the stream end.
def segment_bounds(deployment, plan):
    d = utc(deployment)
    later = [utc(x) for x in plan.deployments if utc(x) > d]
    return d - minutes(plan.seed_min), d, later[0] if later else utc(plan.stream_end)


# Channels a general fault changes, M100 processor socket 0 and CPU partition socket 1 with its DIMMs.
M100_SOCKET = "p0_"
CPU_SOCKET = ("cpupower__cpusocket1", "drampwr__cpusocket1", "temperaturereading__cpu1temp", "temperaturereading__dimmsocketa")


# Metrics of the M100 socket group, each with its aggregate columns.
def socket_metrics(channels):
    names = sorted({c.rsplit("_", 1)[0] for c in channels if c.startswith(M100_SOCKET) and c.rsplit("_", 1)[1] in AGGREGATES})
    metrics = []
    for n in names:
        present = {a: f"{n}_{a}" for a in AGGREGATES if f"{n}_{a}" in channels}
        metrics.append(dict(name=n, **{a: present.get(a) for a in AGGREGATES}) if "avg" in present or len(present) > 1
                       else dict(name=n, avg=next(iter(present.values())), min=None, max=None, std=None))
    return metrics


# A node's faulted metrics, the reference spread of each, and the metric the correlation break delays, the one with the largest spread.
def channel_group(fleet, node):
    channels = x_columns(fleet)
    if fleet.component == "m100":
        metrics = socket_metrics(channels)
    else:
        metrics = [dict(name=c, avg=c, min=None, max=None, std=None) for c in channels if c.startswith(CPU_SOCKET)]
    columns = [m["avg"] for m in metrics]
    sigma = dict(zip(columns, np.nanstd(load_node(fleet, node, columns, *fleet.reference)[2], axis=0).astype(float)))
    return metrics, sigma, max(metrics, key=lambda m: (sigma[m["avg"]], m["name"]))["name"]


# For every grid slot in [lo, hi), whether the row is usable with at most 10 % of channels missing, inside a labelled event and inside the
# background set.
def slot_flags(fleet, node, lo, hi):
    plan = fleet.plan
    grid = np.arange(naive(lo), naive(hi), np.timedelta64(plan.step_min, "m"))
    stamps, obs, values = load_node(fleet, node, x_columns(fleet), lo, hi)
    ok_rows = stamps[(obs > 0) & (np.isnan(values).sum(axis=1) <= MAX_MISSING_PER_MINUTE * values.shape[1])]
    columns = '"label"' if plan.benign == "non_event" else '"label", event_interpretation'
    labels = duckdb.connect().execute(f"""
        select cast("timestamp" at time zone 'UTC' as timestamp) ts, {columns}
        from '{fleet.prep / "evaluation" / f"sample_labels_{fleet.component}.parquet"}'
        where node = '{node}' and "timestamp" >= '{lo.isoformat()}' and "timestamp" < '{hi.isoformat()}'""").df()
    labels = labels.set_index(labels.ts.astype("datetime64[ns]")).reindex(grid)
    label = labels["label"].fillna("unlabeled").to_numpy()
    if plan.benign == "non_event":
        burden = np.isin(label, ["unlabeled", "benign_drift"])
    else:
        burden = (label == "benign_drift") & (labels.event_interpretation.to_numpy() == "supported_benign")
    return grid, np.isin(grid, ok_rows), np.isin(label, list(plan.oracle_labels)), burden


# Start of the latest or earliest eligible fault inside [a, b), with usable benign rows and no event within one episode length on either
# side.
def find_stretch(fleet, node, a, b, latest):
    step = fleet.plan.step_min
    length = EPISODE_MIN // step
    grid, usable, event, burden = slot_flags(fleet, node, a - minutes(EPISODE_MIN), b + minutes(EPISODE_MIN))
    clean = np.r_[0, np.cumsum(usable & ~event)]
    benign = np.r_[0, np.cumsum(burden & usable)]
    starts = np.flatnonzero((grid >= naive(a)) & (grid + np.timedelta64(EPISODE_MIN, "m") <= naive(b)))
    good = [i for i in starts if i >= length and i + 2 * length <= len(grid)
            and clean[i + 2 * length] - clean[i - length] == 3 * length and benign[i + length] - benign[i] == length]
    return pd.Timestamp(grid[good[-1] if latest else good[0]], tz="UTC") if good else None


# Placement of one node, an onset before D's validation tail and a recurrence in the first half of D's scored month.
def node_placement(fleet, node, previous, deployment):
    plan = fleet.plan
    validation_start = utc(deployment) - minutes(plan.delay_min) - minutes(plan.validation_min)
    first = find_stretch(fleet, node, utc(previous), validation_start - minutes(EPISODE_MIN), latest=True)
    _, start, end = segment_bounds(deployment, plan)
    recurrence = find_stretch(fleet, node, start, start + (end - start) / 2, latest=False)
    if first is None or recurrence is None:
        return None
    metrics, sigma, corr = channel_group(fleet, node)
    return dict(node=node, first=first.isoformat(), recurrence=recurrence.isoformat(), metrics=metrics, sigma=sigma, corr=corr)


def placement_task(task):
    fleet, node, previous, deployment = task
    return node, node_placement(fleet, node, previous, deployment)


# The sorted nodes cut into 12 equal blocks. Trailing nodes fall outside every block.
def node_blocks(fleet):
    nodes = master_nodes(fleet)
    stride = max(1, len(nodes) // FLEET_UNITS)
    return [nodes[i * stride:(i + 1) * stride] for i in range(FLEET_UNITS)]


# Candidate development deployments with their neighbours, the middle one first and then by distance from it.
def candidate_deployments(plan):
    a, b = (utc(x) for x in plan.development)
    development = [d for d in plan.deployments if a <= utc(d) < b]
    middle = (len(development) - 1) // 2
    inner = sorted(range(1, len(development) - 1), key=lambda i: (abs(i - middle), i))
    return [(development[i - 1], development[i], development[i + 1]) for i in inner]


# Rotation 0 of the development period, the first eligible node of each of the 12 blocks at the first deployment that has any.
def development_record(fleet):
    blocks, tried = node_blocks(fleet), []
    for previous, deployment, following in candidate_deployments(fleet.plan):
        tried.append(deployment)
        placements, skipped = [], []
        for block in blocks:
            for node in block:
                found = node_placement(fleet, node, previous, deployment)
                if found is not None:
                    placements.append(found)
                    break
                skipped.append(node)
        if placements:
            return dict(entity=fleet.name, component=fleet.component, previous=previous, deployment=deployment, following=following,
                        horizon_end=segment_bounds(following, fleet.plan)[2].isoformat(), episode_min=EPISODE_MIN, step_min=fleet.plan.step_min,
                        placements=placements, skipped=skipped, tried=tried)
    raise SystemExit(f"{fleet.name}: no eligible placement at any candidate deployment {tried}")
