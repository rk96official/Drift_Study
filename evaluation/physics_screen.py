import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from anomaly_detectors.data.datasets import CPU_PARTITION, RESULTS
from preprocessing.injection import overlay, physical
from preprocessing.injection.physical import ensure_ceilings
from preprocessing.tables import load_node, x_columns
from runs.cpu_partition import PERIODS
from runs.cpu_partition_extras import HEAT_CONFIRM

# The physics rule, fitted on recordings without faults from Feb 15 to Apr 10. It flags a CPU temperature above the fleet's temperature at the
# same socket power, relative to its rack, as a 6 h trailing mean above the 1e-5 quantile of the fit span. The flags step writes the flagged
# minutes of every 9 C ramp placement, with and without its fault, and of the fleet without faults.
FIT = ("2026-02-15", "2026-04-10")
SPANS = {"development": ("2026-05-01", "2026-07-01"), "test": ("2026-08-01", "2026-10-01")}
SIGNALS = {"cpu1": ("temperaturereading__cpu1temp", "cpupower__cpusocket1"),
           "cpu2": ("temperaturereading__cpu2temp", "cpupower__cpusocket2")}
BIN_W, MIN_BIN_ROWS, MIN_RACK_NODES, NODE_Q, SMOOTH, ALPHA = 10.0, 500, 5, 0.9, 360, 1e-5
INJECTS = ("heat7d:3", "heat7d:6", "heat7d:9", "heat28d:9", "tim7d:9", "airflow7d:9")
OUT = RESULTS / "evaluation" / "cpu-partition" / "physics_screen"
FLAGS = OUT / "flags"


def utc(literal):
    stamp = pd.Timestamp(literal)
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


def node_racks():
    topo = pd.read_csv(CPU_PARTITION.prep / "master" / "topology.csv")
    topo = topo[topo.component == CPU_PARTITION.component]
    return dict(zip(topo.node, topo.rack))


def rack_groups(racks):
    return [sorted(n for n in racks if racks[n] == r) for r in sorted(set(racks.values()))]


# Observed minutes of one node, with the registered fault applied when injected. The temperature channels are loaded too, since they decide
# which minutes count as observed.
def node_frame(node, start, end, injected=False):
    names = list(dict.fromkeys([c for pair in SIGNALS.values() for c in pair] + physical.temperature_channels(x_columns(CPU_PARTITION))))
    stamps, obs, values = (overlay.load_node if injected else load_node)(CPU_PARTITION, node, names, utc(start), utc(end))
    return pd.DataFrame(values, index=pd.DatetimeIndex(stamps), columns=names)[obs > 0]


def fit_task(node):
    frame = node_frame(node, *FIT)
    return {s: frame[[p, t]].dropna().to_numpy(np.float32) for s, (t, p) in SIGNALS.items()}


# Fleet temperature curve over socket-power bins and node offsets per signal, fitted as bin medians and node medians twice.
def fit_curves(nodes, workers):
    with ProcessPoolExecutor(workers) as ex:
        parts = dict(zip(nodes, ex.map(fit_task, nodes, chunksize=1)))
    model = {}
    for s in SIGNALS:
        rows = [pd.DataFrame(parts[n][s], columns=["power", "temp"]).assign(node=n) for n in nodes if len(parts[n][s])]
        rows = pd.concat(rows, ignore_index=True)
        rows["bin"] = np.floor(rows.power / BIN_W).astype(int)
        rows = rows[rows.bin.map(rows.bin.value_counts()) >= MIN_BIN_ROWS]
        curve = rows.groupby("bin").temp.median()
        offset = (rows.temp - rows.bin.map(curve)).groupby(rows.node).median()
        curve = (rows.temp - rows.node.map(offset)).groupby(rows.bin).median()
        offset = (rows.temp - rows.bin.map(curve)).groupby(rows.node).median()
        model[s] = dict(centres=((curve.index + 0.5) * BIN_W).tolist(), temps=curve.round(3).tolist(), low=float(curve.index.min() * BIN_W),
                        high=float((curve.index.max() + 1) * BIN_W), offsets=offset.round(3).to_dict(), fit_rows=int(len(rows)))
    return model


# Temperature minus the node's offset and the fleet curve at the same socket power, missing outside the curve's power range.
def residual(frame, node, signal, model):
    t, p = SIGNALS[signal]
    m = model[signal]
    power = frame[p].to_numpy(float)
    out = frame[t].to_numpy(float) - np.interp(power, m["centres"], m["temps"]) - m["offsets"].get(node, np.nan)
    out[(power < m["low"]) | (power >= m["high"])] = np.nan
    return pd.Series(out, index=frame.index)


# Residual of every node of a rack minus the rack median at the same minute, as a 6 h trailing mean with at least half of it observed.
def rack_excess(frames, model):
    out = {}
    for s in SIGNALS:
        table = pd.DataFrame({n: residual(f, n, s, model) for n, f in frames.items()}).sort_index()
        median = table.median(axis=1).where(table.notna().sum(axis=1) >= MIN_RACK_NODES)
        out[s] = table.sub(median, axis=0).rolling(f"{SMOOTH}min", min_periods=SMOOTH // 2).mean()
    return out


def rack_flags(frames, model, limits):
    excess = rack_excess(frames, model)
    first = excess[next(iter(SIGNALS))]
    return pd.DataFrame(np.logical_or.reduce([excess[s].to_numpy() > limits[s] for s in SIGNALS]), index=first.index, columns=first.columns)


# Each node's 1 - alpha quantile of its smoothed excess over the fit span.
def fit_rack(task):
    nodes, model = task
    excess = rack_excess({n: node_frame(n, *FIT) for n in nodes}, model)
    return [dict(signal=s, node=n, value=float(v)) for s, table in excess.items() for n, v in table.quantile(1 - ALPHA).items()]


# Flags of every placement node of one record and fault, with and without the fault, over its rack from a day before start_of(record).
def placement_racks(record_name, inject, model, limits, racks, start_of):
    record = json.loads((CPU_PARTITION.prep / "placements" / record_name).read_text())
    family, k = inject.split(":")
    overlay.register(CPU_PARTITION, record, family, int(k))
    placed = {p["node"]: utc(p["first"]).tz_localize(None) for p in record["placements"]}
    start, out = start_of(record, placed) - pd.Timedelta(days=1), []
    for rack in sorted({racks[n] for n in placed}):
        members = [n for n, r in racks.items() if r == rack]
        injected = rack_flags({n: node_frame(n, start, record["horizon_end"], injected=True) for n in members}, model, limits)
        twin = rack_flags({n: node_frame(n, start, record["horizon_end"]) for n in members}, model, limits)
        out += [(node, placed[node], injected, twin) for node in members if node in placed]
    overlay.clear()
    return out


# Whether the rule flags each placement of one record and fault after onset, and how many hours that takes.
def catch_task(task):
    record_name, inject, model, limits, racks = task
    rows = []
    for node, onset, inj, twin in placement_racks(record_name, inject, model, limits, racks, lambda record, placed: min(placed.values())):
        hit = (inj[node] & ~twin[node].reindex(inj.index, fill_value=False)).to_numpy()
        age = np.asarray((inj.index - onset) / pd.Timedelta(days=1))
        on = np.flatnonzero(hit & (age >= 0))
        rows.append(dict(record=record_name, inject=inject, node=node, flagged=bool(len(on)), first_hours=float(age[on[0]] * 24) if len(on) else np.nan))
    return rows


def load_rule():
    table = pd.read_csv(OUT / "thresholds.csv")
    return json.loads((OUT / "curves.json").read_text()), dict(zip(table.signal, table.threshold))


def fit(workers):
    OUT.mkdir(parents=True, exist_ok=True)
    physical.ensure_model(CPU_PARTITION, workers)
    ensure_ceilings(CPU_PARTITION, workers)
    racks = node_racks()
    model = fit_curves(sorted(racks), workers)
    (OUT / "curves.json").write_text(json.dumps(model, indent=1))
    with ProcessPoolExecutor(workers) as ex:
        quantiles = pd.DataFrame([row for rows in ex.map(fit_rack, [(g, model) for g in rack_groups(racks)], chunksize=1) for row in rows])
        thresholds = quantiles.groupby("signal").value.agg(threshold=lambda v: float(np.nanquantile(v, NODE_Q)), nodes="count").reset_index()
        limits = dict(zip(thresholds.signal, thresholds.threshold))
        tasks = [(r, i, model, limits, racks) for r in PERIODS["development"] for i in INJECTS]
        caught = pd.DataFrame([r for rows in ex.map(catch_task, tasks, chunksize=1) for r in rows])
    thresholds.assign(smooth_min=SMOOTH, alpha=ALPHA).to_csv(OUT / "thresholds.csv", index=False)
    caught.to_csv(OUT / "placements.csv", index=False)


def flag_path(record, inject):
    return FLAGS / f"{record.removesuffix('.json')}_{inject.replace(':', 'k')}.parquet"


# Flagged minutes of every placement of one record and fault, with and without the fault, from a day before the earlier of onset and
# deployment.
def flag_task(task):
    record_name, inject, model, limits, racks = task
    if flag_path(record_name, inject).exists():
        return
    start_of = lambda record, placed: min(min(placed.values()), utc(record["deployment"]).tz_localize(None))
    rows = [pd.DataFrame(dict(node=node, side=side, timestamp=t.index[t[node].to_numpy()]))
            for node, _, injected, twin in placement_racks(record_name, inject, model, limits, racks, start_of)
            for side, t in (("injected", injected), ("twin", twin))]
    frame = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["node", "side", "timestamp"])
    frame.to_parquet(flag_path(record_name, inject), index=False)


def natural_task(task):
    nodes, period, model, limits = task
    flags = rack_flags({n: node_frame(n, *SPANS[period]) for n in nodes}, model, limits)
    frames = [pd.DataFrame(dict(node=n, timestamp=flags.index[flags[n].to_numpy()])) for n in nodes]
    return pd.concat(frames, ignore_index=True).assign(period=period)


def write_flags(workers):
    ensure_ceilings(CPU_PARTITION, workers)
    FLAGS.mkdir(parents=True, exist_ok=True)
    (model, limits), racks = load_rule(), node_racks()
    records = [r for period in PERIODS.values() for r in period]
    with ProcessPoolExecutor(workers) as ex:
        if not (FLAGS / "natural.parquet").exists():
            natural = ex.map(natural_task, [(g, p, model, limits) for p in SPANS for g in rack_groups(racks)], chunksize=1)
            pd.concat(natural, ignore_index=True).to_parquet(FLAGS / "natural.parquet", index=False)
        list(ex.map(flag_task, [(r, i, model, limits, racks) for r in records for i in HEAT_CONFIRM], chunksize=1))


# Flagged minutes of every placement node with and without its fault, empty when the flags were not written.
def placement_flags(record, inject):
    path = flag_path(record, inject)
    if not path.exists():
        return {}
    frame = pd.read_parquet(path)
    nodes = [p["node"] for p in json.loads((CPU_PARTITION.prep / "placements" / record).read_text())["placements"]]
    minutes = lambda g, side: np.sort(g.timestamp[g.side == side].to_numpy().astype("datetime64[m]"))
    groups = dict(tuple(frame.groupby("node")))
    empty = (np.array([], "datetime64[m]"),) * 2
    return {node: (minutes(groups[node], "injected"), minutes(groups[node], "twin")) if node in groups else empty for node in nodes}


# Flagged minutes per node of a period without faults.
def natural_flags(period):
    frame = pd.read_parquet(FLAGS / "natural.parquet", filters=[("period", "==", period)])
    return {node: np.sort(g.timestamp.to_numpy().astype("datetime64[m]")) for node, g in frame.groupby("node")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="the physics rule of the CPU partition, its fit and catch, or its flagged minutes")
    parser.add_argument("--step", choices=("fit", "flags"), required=True)
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    if args.step == "fit":
        fit(args.workers)
    else:
        write_flags(args.workers)
