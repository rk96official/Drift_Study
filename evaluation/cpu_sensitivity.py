import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from anomaly_detectors.data.datasets import RESULTS
from evaluation.cpu_retention import episode_task, placement_task, streams, summaries
from evaluation.cpu_rotations import FR, PERIODS, case_folder, cases_dir
from evaluation.cpu_selective import BACKBONE
from evaluation.cpu_streams import FR_MARGIN, WINDOWS_PER_DAY, background, episodes, log_of, onsets_of, tau_of
from runs.cpu_partition_sensitivity import LEARNING_RATES, name_of

# Reads of the sensitivity runs of the 7-day 9 C ramp, with background episodes matched to 1.5 times trailing frozen.
FAMILY, TARGET, SEEDS = "heat7d:9", 1.5, (0, 1, 2, 3, 4)
LOCAL = "node_local_screened:adaptive_level"
VALIDATION = (np.datetime64("2026-02-10"), np.datetime64("2026-02-15"))
REFERENCES = (("frozen:fixed", "Fixed frozen"), ("frozen:own_trailing", "Trailing frozen"), (FR, "Calibrated frozen"),
              ("rate_matched:fixed", "Local, step scaled by 1/N"))
OUT = RESULTS / "evaluation" / "cpu-partition"


def spec_of(lr):
    return f"{name_of(lr)}_screened:adaptive_level"


def period_setup(detector, seed, period):
    start, end, records = PERIODS[period]
    root = cases_dir(detector, seed)
    return (start, end), root, records, tau_of(case_folder(root, records[0], None, "frozen"))


# Background episodes and node-days of every spec on one record, at margin 0 or calibrated frozen's own margin.
def natural_rate_task(task):
    root, record, methods, tau, live = task
    rows = []
    for method in methods:
        for node, (t, s, _, bases) in (streams(root, record, method, None, tau, BACKBONE) or {}).items():
            for spec, base in bases.items():
                rows.append(dict(record=record, spec=spec, node=node, **background(t, log_of(s) > base + (FR_MARGIN if spec == FR else 0.0), live)))
    return pd.DataFrame(rows)


# Windows above fixed frozen's threshold and background episodes at that threshold of every method's scores on one record.
def fixed_rate_task(task):
    root, record, methods, tau, live = task
    rows = []
    for method in methods:
        for node, (t, s, _, _) in (streams(root, record, method, None, tau, BACKBONE) or {}).items():
            above, in_live = log_of(s) > np.log(tau), (t >= live[0]) & (t < live[1])
            rows.append(dict(record=record, method=method, node=node, above=int((above & in_live).sum()), windows=int(in_live.sum()),
                             **background(t, above, live)))
    return pd.DataFrame(rows)


# Fixed frozen's episodes per node-day and share of windows above its threshold over Feb 10-14 on the period's placement nodes.
def validation_rate(root, records, tau):
    total, node_days, above, windows = 0, 0.0, 0, 0
    for node in sorted(set().union(*(onsets_of(r) for r in records))):
        s = pd.read_parquet(root / "streams" / "natural" / f"{node}.parquet", columns=["timestamp", "score", "valid"])
        t = s.timestamp.to_numpy().astype("datetime64[m]")
        keep = s.valid.to_numpy(bool) & np.isfinite(s.score.to_numpy()) & (t >= VALIDATION[0]) & (t < VALIDATION[1])
        alarm = s.score.to_numpy()[keep] > tau
        total += len(episodes(t[keep][alarm])[1])
        node_days += keep.sum() / WINDOWS_PER_DAY
        above, windows = above + int(alarm.sum()), windows + int(keep.sum())
    return total / node_days, above / windows


# Silent fault-days, background rate and threshold crossings of every rate and reference on one detector and period, with the matched margins.
def learning_rate_cell(detector, period, ex):
    live, root, records, tau = period_setup(detector, 0, period)
    methods = ["frozen", "rate_matched", *[f"{name_of(lr)}_screened" for lr in LEARNING_RATES]]
    bstar = pd.concat(ex.map(episode_task, [(root, r, methods, tau, live, BACKBONE) for r in records]), ignore_index=True)
    bstar = bstar[np.isclose(bstar.target, TARGET) & ~bstar.spec.str.contains("_clean")]
    rows = pd.concat(ex.map(placement_task, [(root, r, FAMILY, methods, bstar[bstar.record == r], tau, live, BACKBONE) for r in records]), ignore_index=True)
    rates = pd.concat(ex.map(natural_rate_task, [(root, r, methods, tau, live) for r in records]), ignore_index=True).groupby("spec")[["episodes", "node_days"]].sum()
    fixed = pd.concat(ex.map(fixed_rate_task, [(root, r, methods, tau, live) for r in records]), ignore_index=True)
    fixed = fixed.groupby("method")[["episodes", "node_days", "above", "windows"]].sum()
    episode_rate, window_share = validation_rate(root, records, tau)
    labels = {spec_of(lr): (f"Local, lr {lr:g}", lr) for lr in LEARNING_RATES} | {s: (label, np.nan) for s, label in REFERENCES}
    table = pd.DataFrame([dict(detector=detector, period=period, spec=spec, label=label, lr=lr, placements=int((rows.spec == spec).sum()),
                               silent=float(rows[rows.spec == spec].silent_common.mean()),
                               episode_rate=float(rates.loc[spec, "episodes"] / rates.loc[spec, "node_days"]), validation_rate=episode_rate)
                          for spec, (label, lr) in labels.items()])
    method = table.spec.str.split(":").str[0]
    table = table.assign(drift_tracking=method.map(fixed.above / fixed.windows / window_share),
                         episode_tracking=method.map(fixed.episodes / fixed.node_days / episode_rate))
    margins = bstar[bstar.spec.isin(labels)].assign(detector=detector, period=period)[["detector", "period", "record", "spec", "b", "unit"]]
    return table, margins


# Silent fault-days of both configurations and their paired difference on one detector, seed and period.
def seed_cell(detector, seed, period, ex):
    live, root, records, tau = period_setup(detector, seed, period)
    methods = ("frozen", "node_local_screened")
    bstar = pd.concat(ex.map(episode_task, [(root, r, methods, tau, live, BACKBONE) for r in records]), ignore_index=True)
    bstar = bstar[np.isclose(bstar.target, TARGET)]
    rows = pd.concat(ex.map(placement_task, [(root, r, FAMILY, methods, bstar[bstar.record == r], tau, live, BACKBONE) for r in records]), ignore_index=True)
    out = []
    for subset, g in summaries(rows, records, np.random.default_rng(0)).groupby("subset"):
        local, frozen = g[(g.spec == LOCAL) & (g.versus == FR)].iloc[0], g[(g.spec == FR) & (g.versus == "")].iloc[0]
        out.append(dict(detector=detector, seed=seed, period=period, subset=subset, placements=int(local.placements), local=local.silent_common,
                        frozen=frozen.silent_common, difference=local.vs_mean, lo95=local.vs_lo95_2stage, hi95=local.vs_hi95_2stage))
    return out


# Mean and range over seeds of every column, per detector, period and subset.
def seed_summary(table):
    g = table.groupby(["detector", "period", "subset"])
    out = g[["local", "frozen", "difference"]].agg(["mean", "min", "max"])
    out.columns = [f"{c}_{s}" for c, s in out.columns]
    return out.assign(seeds=g.size(), lo95_min=g.lo95.min()).reset_index()


def main():
    parser = argparse.ArgumentParser(description="learning-rate and training-seed reads of the 7-day 9 C ramp")
    parser.add_argument("--part", choices=("learning_rate", "seeds"), required=True)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    cells = [(d, p) for d in ("mlp_ae", "gru") for p in ("development", "test")]
    with ProcessPoolExecutor(args.workers) as ex:
        if args.part == "learning_rate":
            parts = [learning_rate_cell(d, p, ex) for d, p in cells]
            tables = {"learning_rate": pd.concat([t for t, _ in parts], ignore_index=True), "margins": pd.concat([m for _, m in parts], ignore_index=True)}
        else:
            seeds = pd.DataFrame([row for d in ("mlp_ae", "gru") for s in SEEDS for p in ("development", "test") for row in seed_cell(d, s, p, ex)])
            tables = {"seeds": seeds, "summary": seed_summary(seeds)}
    folder = OUT / args.part
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(folder / f"{name}.csv", index=False)
    print(next(iter(tables.values())).round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
