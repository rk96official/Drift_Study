import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from anomaly_detectors.configurations.run_replay import FAMILIES
from anomaly_detectors.configurations.screened import SCREEN_ALPHA
from anomaly_detectors.data.datasets import CPU_PARTITION, RESULTS
from preprocessing.injection import overlay
from preprocessing.injection.physical import ensure_ceilings
from preprocessing.sensor_checks import ACTIVE_GRID, ACTIVITY, FLAT_GRID, RULES, active_age, constant_age, flags, steps
from preprocessing.tables import load_node, x_columns
from runs.cpu_partition import PERIODS

# Sensor check of the CPU partition. Flatline, active flatline and rate rules per detector channel, each fitted to fire on at most alpha of
# the usable reference minutes on 90 % of nodes, then the first flag of every development placement of the general faults.
NODE_Q = 0.9
OUT = RESULTS / "evaluation" / "cpu-partition" / "screen"


def utc(literal):
    return pd.Timestamp(literal, tz="UTC") if pd.Timestamp(literal).tzinfo is None else pd.Timestamp(literal).tz_convert("UTC")


# Observed usable rows, rows at each flatline age and the steps of every channel of one node over the reference.
def reference_task(task):
    node, channels, mask = task
    stamps, _, values = load_node(CPU_PARTITION, node, channels, *(utc(t) for t in CPU_PARTITION.reference))
    usable = np.isin(stamps.astype("datetime64[ns]"), mask)
    age, active = constant_age(values)[usable], active_age(values, channels)[usable]
    return (np.isfinite(values[usable]).sum(axis=0), np.stack([(age >= f).sum(axis=0) for f in FLAT_GRID]),
            np.stack([(active >= a).sum(axis=0) for a in ACTIVE_GRID]), steps(values)[usable])


# Shortest flatline length, smallest active-flatline count and largest step per channel whose flagged share of reference minutes stays
# within alpha.
def thresholds(channels, workers, alpha=SCREEN_ALPHA):
    mask = pd.read_parquet(CPU_PARTITION.prep / "evaluation" / CPU_PARTITION.mask_file, columns=["timestamp", "node", "component", "usable_for_reference"])
    mask = mask[mask.usable_for_reference & (mask.component == CPU_PARTITION.component)]
    by_node = {n: g.timestamp.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy().astype("datetime64[ns]") for n, g in mask.groupby("node")}
    with ProcessPoolExecutor(workers) as ex:
        parts = list(ex.map(reference_task, [(n, channels, m) for n, m in by_node.items()], chunksize=1))
    observed, flat, active = (np.stack([p[i] for p in parts]) for i in range(3))
    step = np.concatenate([p[3] for p in parts])
    rows = []
    for j, channel in enumerate(channels):
        seen = observed[:, j] > 0
        share = lambda counts: np.quantile(counts[seen, :, j] / observed[seen, None, j], NODE_Q, axis=0) if seen.any() else np.ones(counts.shape[1])
        rate, active_rate = share(flat), share(active)
        active_min = None if channel in ACTIVITY else next((a for a, r in zip(ACTIVE_GRID, active_rate) if r <= alpha), None)
        rows.append(dict(alpha=alpha, channel=channel, flatline_min=next((f for f, r in zip(FLAT_GRID, rate) if r <= alpha), None), active_min=active_min,
                         rate_max=float(np.nanquantile(step[:, j], 1 - alpha)), reference_minutes=int(observed[:, j].sum())))
    return pd.DataFrame(rows)


# First fault-attributable flag after onset of every placement of one record and fault, per rule and for any rule.
def placement_task(task):
    record_name, inject, channels, limits = task
    record = json.loads((CPU_PARTITION.prep / "placements" / record_name).read_text())
    family, k = inject.split(":")
    overlay.register(CPU_PARTITION, record, family, int(k))
    horizon, rows = utc(record["horizon_end"]), []
    for placement in record["placements"]:
        node, first = placement["node"], utc(placement["first"])
        stamps, _, injected = overlay.load_node(CPU_PARTITION, node, channels, first - pd.Timedelta(days=1), horizon)
        _, _, clean = load_node(CPU_PARTITION, node, channels, first - pd.Timedelta(days=1), horizon)
        age = (stamps - first.tz_localize(None).to_datetime64()) / np.timedelta64(1, "D")
        (inj, _), (twin, _) = flags(injected, limits), flags(clean, limits)
        for rule in (*RULES, "any"):
            hit = np.logical_or.reduce([inj[r] & ~twin[r] for r in RULES]) if rule == "any" else inj[rule] & ~twin[rule]
            on = np.flatnonzero(hit & (age >= 0))
            rows.append(dict(alpha=SCREEN_ALPHA, record=record_name, inject=inject, family=family, node=node, rule=rule, flagged=bool(len(on)),
                             first_hours=float(age[on[0]] * 24) if len(on) else np.nan))
    overlay.clear()
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="sensor check of the CPU partition and its catch of the general faults")
    parser.add_argument("--workers", type=int, default=24)
    workers, channels = parser.parse_args().workers, x_columns(CPU_PARTITION)
    OUT.mkdir(parents=True, exist_ok=True)
    ensure_ceilings(CPU_PARTITION, workers)
    limits = thresholds(channels, workers)
    limits.to_csv(OUT / "thresholds.csv", index=False)
    with ProcessPoolExecutor(workers) as ex:
        tasks = [(r, i, channels, limits) for r in PERIODS["development"] for i in FAMILIES]
        pd.DataFrame([row for rows in ex.map(placement_task, tasks, chunksize=1) for row in rows]).to_csv(OUT / "placements.csv", index=False)
