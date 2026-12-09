import argparse
import fcntl
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

from anomaly_detectors.configurations.levels import adaptive_levels, calibrated_frozen
from anomaly_detectors.configurations.periodic import monthly
from anomaly_detectors.configurations.run_replay import SCREENED, case_dir
from anomaly_detectors.data.datasets import CONFIGURATION_RESULTS, CPU_PARTITION
from preprocessing.injection import cpu_records
from preprocessing.injection.physical import ensure_ceilings
from preprocessing.injection.placement import cpu_fleet
from runs.cpu_partition import VARIANTS, case, run_all, shared_features
from runs.cpu_partition_extras import HEAT_CONFIRM, HEAT_TAG
from runs.cpu_partition_methods import periodic_tasks

# Late onset on the CPU partition for one period, detector and seed. The 9 C ramps start on or after May 15 in development and Aug 15 in test, so each
# configuration meets the fault after it has adapted on fault-free data and monthly retraining refits once inside it. Finished cases are skipped.
LATE = {"development": dict(records=["zen4_late.json"] + [f"zen4_late_rot{r}.json" for r in range(1, 8)], live=("2026-05-01", "2026-07-01"), refit="2026-06-01"),
        "test": dict(records=["zen4_test_late.json"] + [f"zen4_test_late_rot{r}.json" for r in range(1, 8)], live=("2026-08-01", "2026-10-01"), refit="2026-09-01")}
RECORDS, TEST_RECORDS = LATE["development"]["records"], LATE["test"]["records"]
CORE = ("frozen", "node_local", "fleet")
ARMS = ("blind", "oracle_pert")


# Late onset records of a period, written under a lock when missing since both detector jobs may start together.
def ensure_records(period, workers):
    folder = CPU_PARTITION.prep / "placements"
    with open(folder / f".late_{period}.lock", "w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        if not all((folder / name).exists() for name in LATE[period]["records"]):
            cpu_records.late_onset(cpu_fleet(), workers, period)
        fcntl.flock(handle, fcntl.LOCK_UN)


# A late record has the same nodes as its source rotation and no fault before onset, so its natural folder links to the rotation's.
def link_natural(detector, seed, records):
    root = CONFIGURATION_RESULTS / "cpu-partition" / f"{detector}_s{seed}"
    for name in records:
        source = json.loads((CPU_PARTITION.prep / "placements" / name).read_text())["source_record"].removesuffix(".json")
        target, link = root / source / "natural", root / name.removesuffix(".json") / "natural"
        if not target.is_dir():
            raise SystemExit(f"{target} missing, run the source period of {detector} seed {seed} first")
        if not link.exists():
            link.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(os.path.join("..", source, "natural"), link)


def replay_cases(detector, seed, threads, records):
    out = [case(detector, seed, record, name, family, variant, threads) for name in CORE for record in records for family in HEAT_CONFIRM
           for variant in VARIANTS.get(name, ("faulty_data",))]
    out += [case(detector, seed, record, name, family, "faulty_data", threads) for name in SCREENED for record in records for family in HEAT_CONFIRM]
    out.sort(key=lambda c: not c.configuration.startswith("fleet"))
    return [c for c in out if not (case_dir(c) / "summary.json").exists()]


def level_tables(detector, seed, parallel, threads, records):
    shared_features(records, parallel * 2, HEAT_CONFIRM, HEAT_TAG)
    calibrated_frozen.fit_cpu(detector, seed, records, parallel * 2, threads * 2, HEAT_TAG)
    for method in adaptive_levels.METHODS:
        adaptive_levels.run_cpu(detector, seed, method, records, threads * 2, HEAT_TAG)


def main():
    parser = argparse.ArgumentParser(description="late onset 9 C ramps on the CPU partition for one period, detector and seed")
    parser.add_argument("--detector", choices=("mlp_ae", "gru"), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--period", choices=sorted(LATE), default="development")
    parser.add_argument("--stages", default="records,levels,replay,monthly")
    parser.add_argument("--parallel", type=int, default=16)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--arms", default=",".join(ARMS), help="comma list of monthly arms out of blind, oracle_pert and filtered")
    args = parser.parse_args()
    started, stages, records = time.perf_counter(), args.stages.split(","), LATE[args.period]["records"]
    stamp = lambda name: print(f"=== {name} done ({time.perf_counter() - started:.0f} s) ===", flush=True)
    ensure_ceilings(CPU_PARTITION, args.parallel)
    if "records" in stages:
        ensure_records(args.period, args.parallel)
        link_natural(args.detector, args.seed, records)
        stamp("records")
    if "levels" in stages:
        level_tables(args.detector, args.seed, args.parallel, args.threads, records)
        stamp("levels")
    if "replay" in stages:
        todo = replay_cases(args.detector, args.seed, args.threads, records)
        print(f"{len(todo)} late-onset replay cases, {args.parallel} parallel x {args.threads} threads", flush=True)
        run_all(todo, args.parallel)
        stamp("replay")
    if "monthly" in stages:
        todo = periodic_tasks(args.detector, args.seed, max(1, args.threads // 2), records, HEAT_CONFIRM, args.arms.split(","))
        print(f"{len(todo)} late-onset monthly tasks", flush=True)
        with ProcessPoolExecutor(max(1, min(args.parallel, len(todo) or 1))) as ex:
            for line in ex.map(monthly.run_task, todo, chunksize=1):
                print(line, flush=True)
        stamp("monthly")


if __name__ == "__main__":
    main()
