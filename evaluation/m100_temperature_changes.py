import argparse
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from anomaly_detectors.data.datasets import RESULTS
from evaluation.m100_common import TEST_SPAN, load_record
from preprocessing.injection import overlay
from preprocessing.injection.m100_records import SEGMENTS
from preprocessing.injection.placement import m100_fleet
from preprocessing.m100.build import GROUPS, group_root
from preprocessing.tables import load_node, x_columns

# Mean core temperature changes on M100 at recorded Nagios events, on the unmodified recordings and under the injected faults. A change is
# the median of a 6 h window at onset or ending 7 days later, less the median of the 7 days before onset or of the original window.
FAMILIES = ("offset:2", "ramp:2", "variance:2", "stuck:0", "corr_break:0", "heat7d:9", "heat28d:9")
WINDOW, PRIOR, STEP = np.timedelta64(6, "h"), np.timedelta64(7, "D"), np.timedelta64(15, "m")
MIN_PRIOR_ROWS, MAX_MISSING, CORE_MEAN = 96, 0.1, "cores_temp_mean_avg"
SOCKET = re.compile(r"^p[01]_(cores_temp_max_max|cores_temp_mean_avg|vdd_temp_avg|power_avg|io_power_avg|mem_power_avg)$")
OUT = RESULTS / "evaluation" / "m100" / "temperature_changes"


def naive(ts):
    return pd.Timestamp(ts).tz_convert("UTC").tz_localize(None).to_datetime64()


# Socket temperature and power channels. A row counts only when most of them are present.
def socket_columns(fleet):
    return [c for c in x_columns(fleet) if SOCKET.match(c)]


# Reference standard deviation of every channel of one node, the unit the fault strengths are given in.
def reference_sigma(fleet, node, columns):
    sigma = np.nanstd(load_node(fleet, node, columns, *fleet.reference)[2], axis=0)
    return np.where(sigma > 0, sigma, np.nan)


# Change of the mean core temperature on the socket where it is larger, in degrees C and in that channel's reference SD.
def core_change(change, sigma, columns, prefix):
    idx = [i for i, c in enumerate(columns) if c.endswith(CORE_MEAN) and np.isfinite(change[i])]
    if not idx:
        return {}
    j = max(idx, key=lambda i: abs(change[i]))
    return {f"{prefix}core_mean_c": float(change[j]), f"{prefix}core_mean_z": float(change[j] / sigma[j])}


# Change of one window against the 7 days before onset.
def describe(stamps, obs, values, onset, start, sigma, columns):
    usable = (obs > 0) & (np.isnan(values).mean(axis=1) <= MAX_MISSING)
    prior = usable & (stamps >= onset - PRIOR) & (stamps < onset)
    window = usable & (stamps >= start) & (stamps < start + WINDOW)
    if window.sum() < 2 or prior.sum() < MIN_PRIOR_ROWS:
        return {}
    return core_change(np.nanmedian(values[window], axis=0) - np.nanmedian(values[prior], axis=0), sigma, columns, "")


# Size of the injected change itself in one window, the faulty median less the unmodified median.
def effect(stamps, faulty, clean, start, sigma, columns):
    window = (stamps >= start) & (stamps < start + WINDOW)
    return core_change(np.nanmedian(faulty[window] - clean[window], axis=0), sigma, columns, "effect_") if window.any() else {}


# Every headline event of one node that starts in the test span, at its onset.
def event_task(task):
    group, node, events = task
    fleet = m100_fleet(group)
    columns = socket_columns(fleet)
    sigma = reference_sigma(fleet, node, columns)
    stamps, obs, values = load_node(fleet, node, columns, pd.Timestamp(TEST_SPAN[0], tz="UTC") - pd.Timedelta(days=8))
    return [dict(source="Nagios event", window="onset", group=group, node=node, **describe(stamps, obs, values, naive(ev.start), naive(ev.start), sigma, columns))
            for ev in events.itertuples()]


# Every placement of one test segment with one fault, or without one when family is None, at onset and 7 days later.
def placement_task(task):
    group, record_name, family = task
    fleet, record = m100_fleet(group), load_record(group, record_name)
    columns = socket_columns(fleet)
    if family:
        name, k = family.split(":")
        overlay.register(fleet, record, name, int(k))
    rows = []
    for p in record["placements"]:
        onset = naive(p["first"])
        bounds = (pd.Timestamp(onset - PRIOR - STEP, tz="UTC"), pd.Timestamp(onset + PRIOR + STEP, tz="UTC"))
        stamps, obs, clean = load_node(fleet, p["node"], columns, *bounds)
        values = overlay.load_node(fleet, p["node"], columns, *bounds)[2] if family else clean
        sigma = reference_sigma(fleet, p["node"], columns)
        for window, start in (("onset", onset), ("day 7", onset + PRIOR - WINDOW)):
            rows.append(dict(source=family or "no fault", window=window, group=group, node=p["node"], **describe(stamps, obs, values, onset, start, sigma, columns),
                             **(effect(stamps, values, clean, start, sigma, columns) if family else {})))
    overlay.clear()
    return rows


# Median magnitude of every change per source and window, with the 90th percentile of the changes against the 7 days before onset.
def summarise(rows):
    g = rows.groupby(["source", "window"], sort=False)
    out = g.agg(episodes=("node", "size"))
    for column in ("core_mean_c", "core_mean_z", "effect_core_mean_c", "effect_core_mean_z"):
        if column in rows:
            out[f"{column}_median"] = g[column].apply(lambda x: x.abs().median())
    out["core_mean_c_p90"] = g["core_mean_c"].apply(lambda x: x.abs().quantile(0.9))
    return out.reset_index()


def main():
    parser = argparse.ArgumentParser(description="temperature changes of recorded M100 events and of the injected faults")
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    tasks = []
    for group in range(GROUPS):
        events = pd.read_csv(group_root(group) / "events" / "m100_events.csv").query("cls == 'headline'")
        starts = pd.to_datetime(events.start, utc=True).dt.tz_localize(None)
        events = events[(starts >= TEST_SPAN[0]) & (starts < TEST_SPAN[1])]
        tasks += [(event_task, (group, node, g)) for node, g in events.groupby("node")]
        tasks += [(placement_task, (group, f"m100_test_seg{k}.json", f)) for k in range(1, len(SEGMENTS) + 1) for f in (None, *FAMILIES)]
    with ProcessPoolExecutor(args.workers) as ex:
        futures = [ex.submit(fn, task) for fn, task in tasks]
        rows = pd.DataFrame([r for f in futures for r in f.result()])
    OUT.mkdir(parents=True, exist_ok=True)
    rows.to_parquet(OUT / "rows.parquet", index=False)
    summary = summarise(rows)
    summary.to_csv(OUT / "summary.csv", index=False)
    print(summary.round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
