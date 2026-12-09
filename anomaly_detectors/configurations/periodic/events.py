import argparse
import json
import os
import time
from collections import namedtuple
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
import torch

from anomaly_detectors.configurations.periodic.refit_data import refit_period, frozen_segment, segment_bounds, utc
from anomaly_detectors.configurations.periodic.refit import live_model, make_retrain_setup, model_folder, score_segment, train_one
from anomaly_detectors.configurations.thresholds import ledger_alarms, padded_minutes
from anomaly_detectors.data.datasets import master_nodes, naive_utc
from anomaly_detectors.train import DETECTORS

# Monthly retraining over the whole M100 release, scored against the recorded availability events. Frozen keeps the reference detector,
# blind and oracle retrain fresh each month and filtered also drops windows near its own alarms.
ARMS = ("frozen", "blind", "oracle", "filtered")
ChainTask = namedtuple("ChainTask", "group detector seed arm threads")


def chain_dir(retrain_setup, arm):
    return retrain_setup.case_root / "events" / "natural" / arm


def write_ledger(retrain_setup, arm, parts, segments, started):
    out = chain_dir(retrain_setup, arm)
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(parts, ignore_index=True).to_parquet(out / "ledger.parquet", index=False)
    (out / "summary.json").write_text(
        json.dumps(
            dict(
                dataset="m100",
                group=retrain_setup.dataset.prep.name,
                detector=retrain_setup.detector,
                seed=retrain_setup.seed,
                arm=arm,
                segments=segments,
                seconds=round(time.perf_counter() - started),
            ),
            indent=1,
        )
    )
    return out


def trailing_alarms(frame, segments, plan, live_calib=False):
    return ledger_alarms(frame, segments, plan.min_windows, live_calib, plan.trail_min // 60)


# Run one arm of a group's chain. Blind and oracle train every month first. Filtered trains month by month because each mask needs the
# previous model's alarms.
def run_arm(task):
    group, detector, seed, arm, threads = ChainTask(*task)
    torch.manual_seed(0)
    torch.set_num_threads(threads)
    started = time.perf_counter()
    retrain_setup = make_retrain_setup("m100", group, detector, seed, None)
    retrain_setup.root = retrain_setup.case_root / "events"
    if (chain_dir(retrain_setup, arm) / "ledger.parquet").exists():
        return f"g{group} {detector} s{seed} {arm}: done before"
    nodes, plan, parts, segments = master_nodes(retrain_setup.dataset), retrain_setup.plan, [], []
    if arm == "frozen":
        frame, record = score_segment(retrain_setup, "frozen", retrain_setup.reference, *frozen_segment(plan), nodes)
        write_ledger(retrain_setup, arm, [frame], [record], started)
        return f"g{group} {detector} s{seed} frozen: {record['windows']:,} windows"
    if arm in ("blind", "oracle"):
        for deployment in plan.deployments:
            train_one(retrain_setup, arm, deployment, nodes)
    alarms = None
    if arm == "filtered":
        frozen = chain_dir(retrain_setup, "frozen")
        alarms = trailing_alarms(
            pd.read_parquet(frozen / "ledger.parquet"), json.loads((frozen / "summary.json").read_text())["segments"], plan, live_calib=True
        )
        alarms = alarms[alarms.timestamp < naive_utc(utc(plan.deployments[0]))]
    for deployment in plan.deployments:
        if arm == "filtered":
            c0, _, c1 = refit_period(deployment, plan)
            train_one(retrain_setup, arm, deployment, nodes, flagged=padded_minutes(alarms, c0, c1, plan.step_min, plan.pad_min))
        model = live_model(retrain_setup, arm, deployment)
        frame, record = score_segment(retrain_setup, deployment, model, *segment_bounds(deployment, plan), nodes)
        parts.append(frame)
        segments.append(record)
        if arm == "filtered":
            alarms = pd.concat([alarms, trailing_alarms(frame, [record], plan)], ignore_index=True)
    write_ledger(retrain_setup, arm, parts, segments, started)
    return f"g{group} {detector} s{seed} {arm}: {sum(s['windows'] for s in segments):,} windows, {round(time.perf_counter() - started)} s"


# Natural alarms of a group's filtered chain, cached. The M100 filtered arm under injected faults masks them.
def chain_alarms(retrain_setup):
    folder = retrain_setup.case_root / "events" / "natural" / "filtered"
    path = folder / "alarms.parquet"
    if path.exists():
        return pd.read_parquet(path)
    led = pd.read_parquet(folder / "ledger.parquet", columns=["node", "timestamp", "score", "calib", "deployment"])
    alarms = trailing_alarms(led, json.loads((folder / "summary.json").read_text())["segments"], retrain_setup.plan)
    tmp = path.with_suffix(f".{os.getpid()}.parquet")
    alarms.to_parquet(tmp, index=False)
    os.replace(tmp, path)
    return alarms


def chain_segment(retrain_setup, deployment):
    folder = retrain_setup.case_root / "events" / "natural" / "filtered"
    segment = next(s for s in json.loads((folder / "summary.json").read_text())["segments"] if s["deployment"] == deployment)
    return segment, model_folder(retrain_setup.case_root / "events", "filtered", deployment)


def main():
    parser = argparse.ArgumentParser(description="monthly retraining chains over the M100 release, scored against recorded events")
    parser.add_argument("--groups", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--detectors", default=",".join(DETECTORS))
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--arms", default=",".join(ARMS))
    parser.add_argument("--parallel", type=int, default=8)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    base = [
        ChainTask(int(g), d, int(s), a, args.threads)
        for g in args.groups.split(",")
        for d in args.detectors.split(",")
        for s in args.seeds.split(",")
        for a in args.arms.split(",")
    ]
    for wave in ([t for t in base if t.arm == "frozen"], [t for t in base if t.arm != "frozen"]):
        with ProcessPoolExecutor(max(1, min(args.parallel, len(wave) or 1))) as ex:
            for line in ex.map(run_arm, wave, chunksize=1):
                print(line, flush=True)


if __name__ == "__main__":
    main()
