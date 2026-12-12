import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor

from anomaly_detectors.configurations import linear_adapter, run_replay
from anomaly_detectors.configurations.levels import adaptive_levels, calibrated_frozen
from anomaly_detectors.configurations.run_replay import case_dir, run_case
from anomaly_detectors.data.datasets import CPU_PARTITION, detector_root
from evaluation import cpu_streams
from preprocessing.injection.physical import ensure_ceilings
from runs.cpu_partition import PERIODS, case

# Sensitivity runs of the 7-day 9 C ramp on the CPU partition.
LEARNING_RATES = (0.1, 0.03, 0.01, 0.003, 0.001)
FAMILY, TAG = "heat7d:9", "_heat9"
SEED_LEVELS = {"frozen_level_reference": "margin", "node_local_adaptive_level": "bstar"}


def name_of(lr):
    return "node_local" if lr == 0.1 else f"node_local_lr{str(lr).replace('.', 'p')}"


# A Local adapter at its own learning rate. Momentum and the four steps per hour stay as in the main runs.
def build(case_setup, lr):
    adapter = linear_adapter.LinearAdapter(case_setup.base_model, case_setup.forecaster, lr=lr)
    return linear_adapter.AdapterPolicy(adapter, linear_adapter.SETTING["steps"])


def layout(lr):
    return linear_adapter.layout("node_local")


# The pool run of a new rate sits beside the main Local pool run under its own name.
def method_ledger(dataset_name, detector, seed, method):
    path = MAIN_LEDGER(dataset_name, detector, seed, "node_local")
    return MAIN_LEDGER(dataset_name, detector, seed, method) if method in adaptive_levels.METHODS else path.parent.parent / f"{method}_pool" / path.name


# The new rates join the replay registry, the adaptive level fit and the reads of any process that imports this module. Screened Local
# reads the level tables of its unscreened base, as in the main runs.
MAIN_LEDGER = adaptive_levels.method_ledger
adaptive_levels.method_ledger = method_ledger
for rate in LEARNING_RATES[1:]:
    run_replay.CONFIGURATIONS[name_of(rate)] = (sys.modules[__name__], dict(lr=rate))
    run_replay.SCREENED[f"{name_of(rate)}_screened"] = name_of(rate)
    cpu_streams.LEVEL_FILES[name_of(rate)] = f"{name_of(rate)}_adaptive_level"
    cpu_streams.SCREENED_RULES[f"{name_of(rate)}_screened"] = ("adaptive_level",)


def pending(cases):
    return [c for c in cases if not (case_dir(c) / "summary.json").exists()]


# Pool run, natural runs and ramp runs of every new rate on one period, the pool runs first.
def rate_cases(detector, period, threads):
    out = []
    for lr in LEARNING_RATES[1:]:
        out.append(case(detector, 0, PERIODS["development"][0], name_of(lr), None, "faulty_data", threads, scope="pool"))
        out += [case(detector, 0, r, f"{name_of(lr)}_screened", f, "faulty_data", threads) for r in PERIODS[period] for f in (None, FAMILY)]
    return sorted(pending(out), key=lambda c: c.scope != "pool")


# Adaptive level tables of every new rate for the natural runs and for the ramp.
def rate_levels(detector, period, threads):
    records = PERIODS[period]
    for lr in LEARNING_RATES[1:]:
        for tag in ("", TAG):
            last = detector_root("cpu-partition", 1, detector, 0) / records[-1].removesuffix(".json") / "levels" / f"{name_of(lr)}_adaptive_level{tag}.parquet"
            if not last.exists():
                adaptive_levels.run_cpu(detector, 0, name_of(lr), records, threads, tag)


# Test ramp runs of frozen and Local, and Local's natural test runs, for one detector and seed.
def seed_cases(detector, seed, threads):
    out = []
    for record in PERIODS["test"]:
        out.append(case(detector, seed, record, "frozen", FAMILY, "faulty_data", threads))
        out += [case(detector, seed, record, "node_local_screened", f, "faulty_data", threads) for f in (None, FAMILY)]
    return pending(out)


# Test ramp levels of frozen and Local, then a check that they carry the development margins unchanged.
def seed_levels(detector, seed, workers, threads):
    records, root = PERIODS["test"], detector_root("cpu-partition", 1, detector, seed)
    last = root / records[-1].removesuffix(".json") / "levels"
    if not (last / f"frozen_level_reference{TAG}.parquet").exists():
        calibrated_frozen.fit_cpu(detector, seed, records, workers, threads, TAG)
    if not (last / f"node_local_adaptive_level{TAG}.parquet").exists():
        adaptive_levels.run_cpu(detector, seed, "node_local", records, threads, TAG)
    for name in records:
        development = json.loads((CPU_PARTITION.prep / "placements" / name).read_text())["development_record"]
        for file, key in SEED_LEVELS.items():
            test, dev = (json.loads((root / r.removesuffix(".json") / "levels" / f"{file}{TAG}.json").read_text())[key] for r in (name, development))
            if test != dev:
                raise RuntimeError(f"{detector} s{seed} {name} {file}: {key} {test} differs from {development}'s {dev}")
    print(f"  {detector} s{seed}: test levels{TAG} carry the development margins", flush=True)


def main():
    parser = argparse.ArgumentParser(description="learning-rate and training-seed runs of the 7-day 9 C ramp")
    parser.add_argument("--part", choices=("learning_rate", "test_seeds"), required=True)
    parser.add_argument("--detector", choices=("mlp_ae", "gru"), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--period", choices=sorted(PERIODS), default="development")
    parser.add_argument("--stages", default="replay,levels")
    parser.add_argument("--parallel", type=int, default=16)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    stages = args.stages.split(",")
    if "replay" in stages:
        if args.part == "test_seeds":
            ensure_ceilings(CPU_PARTITION, args.parallel)
        todo = rate_cases(args.detector, args.period, args.threads) if args.part == "learning_rate" else seed_cases(args.detector, args.seed, args.threads)
        print(f"{len(todo)} cases, {args.parallel} parallel x {args.threads} threads", flush=True)
        with ProcessPoolExecutor(max(1, min(args.parallel, len(todo) or 1))) as ex:
            for line in ex.map(run_case, todo, chunksize=1):
                print(line, flush=True)
    if "levels" in stages:
        if args.part == "learning_rate":
            rate_levels(args.detector, args.period, args.threads * 2)
        else:
            seed_levels(args.detector, args.seed, args.parallel, args.threads)


if __name__ == "__main__":
    main()
