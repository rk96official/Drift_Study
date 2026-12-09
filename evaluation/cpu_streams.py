import json

import numpy as np
import pandas as pd

from anomaly_detectors.data.datasets import CPU_PARTITION
from evaluation.cpu_rotations import MIN_WINDOWS
from evaluation.frontier import hours_of, trailing
from preprocessing.injection.families import is_heat
from preprocessing.injection.physical import physical
from runs.cpu_partition_extras import HEAT, HEAT_CONFIRM, PHYSICAL_FAMILIES

# Window helpers of the CPU placement reads. Calibrated frozen alarms above its level plus a development margin.
FR_MARGIN = 0.35
LEVEL_FILES = {"frozen": "frozen_level_reference", "node_local": "node_local_adaptive_level", "fleet": "fleet_adaptive_level"}
DECLARED_RULES = {"frozen": ("level_reference", "fixed", "own_trailing"), "node_local": ("adaptive_level",),
                  "node_local_clean": ("adaptive_level",), "fleet": ("adaptive_level",), "fleet_clean": ("adaptive_level",),
                  "rate_matched": ("fixed",)}
# The configurations behind the sensor check use the rules and level tables of their base configuration.
SCREENED_RULES = {"frozen_screened": DECLARED_RULES["frozen"], "node_local_screened": ("adaptive_level",),
                  "fleet_screened": ("adaptive_level",)}
NL, FL = "node_local:adaptive_level", "fleet:adaptive_level"
MERGE_GAP_MIN, DETECT_MIN, WINDOWS_PER_DAY = 30, 0.05, 1440
# Fault sets of the placement reads, each written to its own folder under the period. heat holds the 3, 6 and 9 C ramps, heat9 the 9 C ramps
# with the stuck sensor and physical9 the physically coupled faults beside the plain seven-day ramp.
INJECT_SETS = {"heat": HEAT, "heat9": (*HEAT_CONFIRM, "stuck:0"), "physical9": ("heat7d:9", *PHYSICAL_FAMILIES)}
HOUR, DAY = np.timedelta64(1, "h"), np.timedelta64(1, "D")


# Level-table tag of a fault, empty for the general families at their usual size.
def tag_of(inject):
    family, k = inject.split(":")[0], int(inject.split(":")[1])
    if physical(family):
        return f"_physical{k}"
    if is_heat(family):
        return f"_heat{k}"
    return "" if k in (0, 2) else f"_k{k}"


# Row label of a fault, the family name with its size unless the size is the usual one.
def label_of(inject):
    family, k = inject.split(":")[0], int(inject.split(":")[1])
    return family if k in (0, 2) else f"{family}k{k}"


def onsets_of(record):
    placements = json.loads((CPU_PARTITION.prep / "placements" / record).read_text())["placements"]
    return {p["node"]: np.datetime64(pd.Timestamp(p["first"]).tz_convert("UTC").tz_localize(None), "m") for p in placements}


# Shared adaptation runs without faults once per period, on the period's first record.
def natural_record(record, configuration):
    if not configuration.startswith("fleet"):
        return record
    return "zen4_test.json" if record.startswith("zen4_test") else "zen4.json"


# Base configuration whose level tables a variant uses.
def base_name(configuration):
    return configuration.removesuffix("_clean").removesuffix("_screened")


# Hourly log levels of a record for one fault and for the run without faults, keyed by configuration, node and family.
def levels_of(root, record, family, tag=""):
    out = {}
    for configuration, file in LEVEL_FILES.items():
        path = root / record.removesuffix(".json") / "levels" / f"{file}{tag}.parquet"
        if path.exists():
            frame = pd.read_parquet(path, filters=[("family", "in", [family, "natural"])])
            out.update({(configuration, node, fam): g.set_index("hour").log_tau for (node, fam), g in frame.groupby(["node", "family"])})
    return out


def tau_of(folder):
    return float(json.loads((folder / "summary.json").read_text())["tau"])


# Log alarm base of a rule. A missing calibrated level never alarms and a missing adaptive level falls back to the trailing threshold.
def alarm_base(rule, scores, stamps, level, tau, margin=FR_MARGIN):
    if rule == "fixed":
        return np.full(len(stamps), np.log(tau))
    h = hours_of(stamps)
    if rule == "own_trailing":
        return np.log(trailing(scores, h, tau, MIN_WINDOWS))
    lv = level.reindex(h).to_numpy(np.float64) if level is not None else np.full(len(h), np.nan)
    if rule == "level_reference":
        return lv + margin
    missing = ~np.isfinite(lv)
    return np.where(missing, np.log(trailing(scores, h, tau, MIN_WINDOWS)), lv) if missing.any() else lv


def log_of(x):
    return np.log(np.maximum(x, 1e-12))


# Episode index of every sorted alarm minute and the episode durations, a gap above 30 min starting a new episode.
def episodes(alarm_times):
    if len(alarm_times) == 0:
        return np.zeros(0, int), np.zeros(0)
    split = np.diff(alarm_times) / np.timedelta64(1, "m") > MERGE_GAP_MIN
    ids = np.concatenate([[0], np.cumsum(split)])
    starts = np.flatnonzero(np.concatenate([[True], split]))
    ends = np.concatenate([starts[1:] - 1, [len(alarm_times) - 1]])
    return ids, (alarm_times[ends] - alarm_times[starts]) / np.timedelta64(1, "m") + 1.0


# Background alarm episodes and node-days of a stream without faults over the scored span.
def background(stamps, alarm, live):
    in_live = (stamps >= live[0]) & (stamps < live[1])
    return dict(node_days=float(in_live.sum() / WINDOWS_PER_DAY), episodes=int(len(episodes(stamps[in_live & alarm])[1])))


# Days after the first detection, the silent ones among them and the longest run of silent days in a row.
def lost_days(stamps, attr, first):
    days = stamps.astype("datetime64[D]")
    after = days > first.astype("datetime64[D]")
    uniq = np.unique(days[after])
    if len(uniq) == 0:
        return 0, 0, 0
    hit = np.isin(uniq, np.unique(days[after & attr]))
    longest, run, previous = 0, 0, None
    for day, h in zip(uniq, hit):
        run = 0 if h else (run + 1 if previous is not None and day - previous == DAY and run > 0 else 1)
        longest, previous = max(longest, run), day
    return len(uniq), int((~hit).sum()), longest


# Silent fault-days counted from the first fault window, so a fault never detected is silent on every day.
def common_silence(t, ls, lt, base, sel):
    attr = (ls > base) & ~(lt > base)
    days, lost, _ = lost_days(t[sel], attr[sel], t[sel][0])
    return days, lost


def common_runs(t, ls, lt, base, sel):
    attr = (ls > base) & ~(lt > base)
    return lost_days(t[sel], attr[sel], t[sel][0])


# D in the earliest two weeks of fault age that hold scored windows, ages bucketed at 14, 28 and 42 days.
def initial_attr(t, ls, lt, base, clean, onset):
    if not clean.any():
        return np.nan
    age = np.digitize((t - onset) / DAY, (14, 28, 42))
    first = clean & (age == age[clean].min())
    return float((ls > base)[first].mean() - (lt > base)[first].mean())
