import json
import os
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from preprocessing.injection.families import UNIT_MIN, raised, temperature_metric
from preprocessing.tables import load_node, master_nodes, x_columns

# Thermal interface faults (tim) raise CPU1 temperature in proportion to socket power, and airflow loss raises every temperature, both by k
# degrees C. The fans respond through the fleet's temperature-to-fan slope, and their extra power shows in the system power channels.
PHYSICAL = re.compile(r"(tim|airflow)(\d+)([hd])")
CPU_TEMPS = ("temperaturereading__cpu1temp", "temperaturereading__cpu2temp")
SOCKET_POWER, FAN_POWER = "cpupower__cpusocket1", "totalfanpower"
SYSTEM_POWER = ("systeminputpower", "systemoutputpower", "systempowerconsumption")
# The fan model is fitted separately on the development and test periods.
SPANS = {"development": ("2026-05-01", "2026-07-01"), "test": ("2026-08-01", "2026-10-01")}
MIN_FIT_ROWS, MIN_TEMP_RANGE = 1000, 5.0
WHOLE_RECORD = (pd.Timestamp("2000-01-01", tz="UTC"), pd.Timestamp("2100-01-01", tz="UTC"))


def physical(family):
    match = PHYSICAL.fullmatch(family)
    return (match.group(1), int(match.group(2)) * UNIT_MIN[match.group(3)]) if match else None


# Temperature channels by their sensor table, since a name test for temp also matches systempowerconsumption.
def temperature_channels(channels):
    return [c for c in channels if c.startswith("temperaturereading__")]


def channel_sets(channels):
    fans = [c for c in channels if c.startswith("rpmreading__")] + [FAN_POWER]
    return temperature_channels(channels), fans, [c for c in SYSTEM_POWER if c in channels]


# Fit a fleet file once and swap it in whole, so no job reads a partial file.
def fitted(path, fit):
    if not path.exists():
        part = path.with_suffix(f".{os.getpid()}.tmp")
        part.write_text(json.dumps(fit(), indent=1))
        part.replace(path)
    return json.loads(path.read_text())


def node_max(task):
    fleet, node, columns = task
    _, obs, values = load_node(fleet, node, columns, *WHOLE_RECORD)
    return pd.DataFrame(values[obs > 0], columns=columns).max().to_dict()


# The ceiling of a temperature column is the highest reading reached on at least two nodes, so one node's glitch does not count.
def ensure_ceilings(fleet, workers):
    def fit():
        columns = [c for c in x_columns(fleet) if temperature_metric(c)]
        with ProcessPoolExecutor(workers) as ex:
            parts = list(ex.map(node_max, [(fleet, n, columns) for n in master_nodes(fleet)], chunksize=1))
        return {c: float(v) for c, v in pd.DataFrame(parts).apply(lambda col: col.nlargest(2).min()).items() if pd.notna(v)}
    return fitted(fleet.prep / "placements" / "temperature_ceilings.json", fit)


def load_ceilings(fleet):
    return json.loads((fleet.prep / "placements" / "temperature_ceilings.json").read_text())


# One node's slope of every fan channel against the hotter CPU temperature, and its highest reading of every channel.
def node_fit(task):
    fleet, node, span = task
    temps, fans, _ = channel_sets(x_columns(fleet))
    _, obs, values = load_node(fleet, node, temps + fans, pd.Timestamp(span[0], tz="UTC"), pd.Timestamp(span[1], tz="UTC"))
    frame = pd.DataFrame(values[obs > 0], columns=temps + fans)
    hottest = frame[list(CPU_TEMPS)].max(axis=1)
    slopes = {}
    for fan in fans:
        ok = hottest.notna() & frame[fan].notna()
        x, y = hottest[ok].to_numpy(float), frame.loc[ok, fan].to_numpy(float)
        wide = len(x) >= MIN_FIT_ROWS and np.quantile(x, 0.95) - np.quantile(x, 0.05) >= MIN_TEMP_RANGE
        slopes[fan] = float(np.polyfit(x, y, 1)[0]) if wide else np.nan
    return slopes, frame.max().to_dict()


# The fleet's fan model per period, the median slope over nodes, never negative, and the highest reading of every channel.
def ensure_model(fleet, workers):
    def fit():
        out = {}
        with ProcessPoolExecutor(workers) as ex:
            for period, span in SPANS.items():
                parts = list(ex.map(node_fit, [(fleet, n, span) for n in master_nodes(fleet)], chunksize=1))
                out[period] = dict(slope=pd.DataFrame([p[0] for p in parts]).median().clip(lower=0).to_dict(),
                                   ceiling=pd.DataFrame([p[1] for p in parts]).max().to_dict())
        return out
    return fitted(fleet.prep / "placements" / "physical_model.json", fit)


def load_model(fleet):
    return json.loads((fleet.prep / "placements" / "physical_model.json").read_text())


# Injected telemetry of one placement under a physical fault, from its onset to the record's end.
def inject_node(fleet, record, placement, family, k, model, ceilings):
    kind, length = physical(family)
    temps, fans, system = channel_sets(x_columns(fleet))
    late = pd.Timestamp(record["horizon_end"]) > pd.Timestamp(SPANS["development"][1], tz="UTC")
    node, period = placement["node"], model["test" if late else "development"]
    first, horizon = pd.Timestamp(placement["first"]).tz_convert("UTC"), pd.Timestamp(record["horizon_end"]).tz_convert("UTC")
    columns = temps + fans + system
    stamps, _, values = load_node(fleet, node, columns + [SOCKET_POWER], first, horizon)
    frame = {c: values[:, j].astype(np.float64) for j, c in enumerate(columns + [SOCKET_POWER])}
    out = {c: frame[c].copy() for c in columns}
    ramp = np.minimum(1.0, ((stamps - first.tz_localize(None).to_datetime64()) / np.timedelta64(1, "m") + 1.0) / length)
    if kind == "tim":
        power = frame[SOCKET_POWER]
        mean = np.nanmean(power) if np.isfinite(power).any() else np.nan
        load = np.where(np.isfinite(power) & (mean > 0), power / mean, 1.0)
        out[CPU_TEMPS[0]] = raised(frame[CPU_TEMPS[0]], ramp * k * load, ceilings.get(CPU_TEMPS[0], np.inf))
    else:
        for c in temps:
            out[c] = raised(frame[c], ramp * k, ceilings.get(c, np.inf))
    rise = np.nan_to_num(np.fmax(out[CPU_TEMPS[0]], out[CPU_TEMPS[1]]) - np.fmax(frame[CPU_TEMPS[0]], frame[CPU_TEMPS[1]]))
    for c in fans:
        out[c] = raised(frame[c], np.nan_to_num(period["slope"].get(c, np.nan)) * rise, period["ceiling"].get(c, np.inf))
    added = np.nan_to_num(out[FAN_POWER] - frame[FAN_POWER])
    for c in system:
        out[c] = frame[c] + added
    return np.asarray(stamps, "datetime64[ns]"), columns, np.stack([out[c] for c in columns], axis=1).astype(np.float32)
