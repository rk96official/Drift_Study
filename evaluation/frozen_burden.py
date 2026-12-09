import argparse
import json
from multiprocessing import Pool

import numpy as np
import pandas as pd

from anomaly_detectors.data.datasets import RESULTS
from evaluation.cpu_rotations import PERIODS
from evaluation.cpu_streams import WINDOWS_PER_DAY, episodes, onsets_of

# Background alarm episodes per node-day of the frozen detector at its fixed threshold, without the sensor check, from the validation days
# through the test period, on the test placement nodes. Scores before Aug 1 come from the frozen score streams, later ones from the replay.
DETECTORS = ("mlp_ae", "gru")
SPANS = (("validation (Feb 10-14)", "2026-02-10", "2026-02-15"), ("Feb 15-28", "2026-02-15", "2026-03-01")) + tuple(
    (f"2026-{m:02d}", f"2026-{m:02d}-01", f"2026-{m + 1:02d}-01") for m in range(3, 10))
SWITCH, END = np.datetime64("2026-08-01"), np.datetime64("2026-10-01")
OUT = RESULTS / "evaluation" / "cpu-partition" / "frozen_burden"


# First test rotation that places each node.
def node_records():
    out = {}
    for record in PERIODS["test"][2]:
        for node in sorted(onsets_of(record)):
            out.setdefault(node, record)
    return out


def scores(detector, node, record):
    root = RESULTS / "configurations" / "cpu-partition" / f"{detector}_s0"
    s = pd.read_parquet(root / "streams" / "natural" / f"{node}.parquet", columns=["timestamp", "score", "valid"])
    s = s[s.valid & np.isfinite(s.score) & (s.timestamp >= pd.Timestamp(SPANS[0][1]))]
    led = pd.read_parquet(root / record.removesuffix(".json") / "natural" / "frozen" / "ledger.parquet", columns=["timestamp", "score"],
                          filters=[("node", "==", node)])
    led = led[np.isfinite(led.score)]
    t_s, t_l = s.timestamp.to_numpy().astype("datetime64[m]"), led.timestamp.to_numpy().astype("datetime64[m]")
    keep_s, keep_l = t_s < SWITCH, (t_l >= SWITCH) & (t_l < END)
    return np.r_[t_s[keep_s], t_l[keep_l]], np.r_[s.score.to_numpy(np.float64)[keep_s], led.score.to_numpy(np.float64)[keep_l]]


# Windows, alarm windows and episodes of one node per day from the validation days on, an episode counting on the day of its first window.
def node_task(task):
    detector, node, record, tau = task
    t, s = scores(detector, node, record)
    alarm = s > tau
    ids, _ = episodes(t[alarm])
    first = np.zeros(len(t), bool)
    first[np.flatnonzero(alarm)[np.flatnonzero(np.r_[True, np.diff(ids) > 0]) if len(ids) else np.zeros(0, int)]] = True
    keep = t >= np.datetime64(SPANS[0][1])
    frame = pd.DataFrame(dict(day=t[keep].astype("datetime64[D]"), windows=1, alarm_windows=alarm[keep].astype(int), episodes=first[keep].astype(int)))
    return frame.groupby("day", as_index=False).sum().assign(node=node, variant="all", detector=detector)


# Episodes per node-day of every span and its ratio to the validation days, per detector.
def monthly(days):
    rows = []
    for detector, g in days.groupby("detector", sort=False):
        day = pd.to_datetime(g.day).to_numpy().astype("datetime64[D]")
        for label, a, b in SPANS:
            part = g[(day >= np.datetime64(a)) & (day < np.datetime64(b))]
            rows.append(dict(detector=detector, variant="all", span=label, regime="all", node_days=part.windows.sum() / WINDOWS_PER_DAY,
                             episodes_per_node_day=part.episodes.sum() / (part.windows.sum() / WINDOWS_PER_DAY)))
    table = pd.DataFrame(rows)
    base = table[table.span == SPANS[0][0]].set_index("detector").episodes_per_node_day
    return table.assign(vs_validation=table.episodes_per_node_day / table.detector.map(base))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="background burden of the frozen detector by month, CPU partition")
    parser.add_argument("--workers", type=int, default=48)
    records = node_records()
    tasks = []
    for det in DETECTORS:
        summary = json.loads((RESULTS / "anomaly_detectors" / "cpu-partition" / f"{det}_s0" / "training_summary.json").read_text())
        tasks += [(det, node, records[node], float(summary["thresholds"]["q0.99"])) for node in sorted(records)]
    with Pool(min(parser.parse_args().workers, len(tasks))) as pool:
        days = pd.concat(pool.map(node_task, tasks, chunksize=1), ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    days.to_csv(OUT / "daily.csv", index=False)
    monthly(days).to_csv(OUT / "monthly.csv", index=False)
