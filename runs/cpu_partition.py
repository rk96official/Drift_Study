import argparse
import fcntl
import json
import time
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

from anomaly_detectors.configurations.levels import adaptive_levels, calibrated_frozen, score_streams
from anomaly_detectors.configurations.run_replay import FAMILIES, case_dir, run_case
from anomaly_detectors.data.datasets import CONFIGURATION_RESULTS, CPU_PARTITION, detector_root

# One CPU partition period for one detector and seed, with the natural streams, level features, every replay case of rotations 0 to 7 and the levels.
# The test period applies the thresholds fitted on development data to its own records.
PERIODS = {"development": ["zen4.json"] + [f"zen4_rot{r}.json" for r in range(1, 8)], "test": ["zen4_test.json"] + [f"zen4_test_rot{r}.json" for r in range(1, 8)]}
RECORDS = PERIODS["development"]
CONFIGURATIONS = ("fleet", "node_local", "frozen", "rate_matched")
VARIANTS = {"fleet": ("faulty_data", "clean"), "node_local": ("faulty_data", "clean")}
LEVEL_FILES = {"frozen_level_reference": "margin", "fleet_adaptive_level": "bstar", "node_local_adaptive_level": "bstar"}


def case(detector, seed, record, configuration, family, variant, threads, scope=""):
    return SimpleNamespace(dataset="cpu-partition", group=1, detector=detector, seed=seed, record=record, configuration=configuration, family=family, variant=variant,
                           threads=threads, smoke=False, scope=scope)


# Natural runs and the five fault families on every rotation, with the shared model's natural run once. Finished cases are skipped.
def replay_cases(detector, seed, threads, records):
    out = []
    for configuration in CONFIGURATIONS:
        for record in records:
            natural = configuration != "fleet" or record == records[0]
            out += [case(detector, seed, record, configuration, None, "faulty_data", threads)] if natural else []
            out += [case(detector, seed, record, configuration, f, v, threads) for f in FAMILIES for v in VARIANTS.get(configuration, ("faulty_data",))]
    if records == RECORDS:
        out.append(case(detector, seed, records[0], "node_local", None, "faulty_data", threads, scope="pool"))
    return [c for c in out if not (case_dir(c) / "summary.json").exists()]


def run_all(cases, parallel):
    with ProcessPoolExecutor(max(1, min(parallel, len(cases)))) as ex:
        for line in ex.map(run_case, cases, chunksize=1):
            print(line, flush=True)


# Level features under a lock, since both detector jobs share them. Families and tag select an extra fault set.
def shared_features(records, workers, families=FAMILIES, tag=""):
    lock = CONFIGURATION_RESULTS / "cpu-partition" / "levels" / ".lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with open(lock, "w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        calibrated_frozen.stage_features("cpu-partition", 1, records, families, workers, tag)
        fcntl.flock(handle, fcntl.LOCK_UN)


# Test levels must carry the margins of their development record unchanged.
def check_test_levels(detector, seed, records, tag=""):
    root = detector_root("cpu-partition", 1, detector, seed)
    for name in records:
        development = json.loads((CPU_PARTITION.prep / "placements" / name).read_text())["development_record"]
        for file, key in LEVEL_FILES.items():
            test, dev = (json.loads((root / r.removesuffix(".json") / "levels" / f"{file}{tag}.json").read_text())[key] for r in (name, development))
            if test != dev:
                raise RuntimeError(f"{name} {file}: {key} {test} differs from {development}'s {dev}")
    print(f"  test levels{tag} carry the development margins on {len(records)} records", flush=True)


def main():
    parser = argparse.ArgumentParser(description="one CPU partition period for one detector and seed")
    parser.add_argument("--detector", choices=("mlp_ae", "gru"), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--period", choices=sorted(PERIODS), default="development")
    parser.add_argument("--stages", default="streams,features,replay,levels")
    parser.add_argument("--parallel", type=int, default=16)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    stages, started, records = args.stages.split(","), time.perf_counter(), PERIODS[args.period]
    stamp = lambda name: print(f"=== {name} done ({time.perf_counter() - started:.0f} s) ===", flush=True)
    if "streams" in stages:
        score_streams.main_for("cpu-partition", [1], args.detector, args.seed, args.parallel, max(1, args.threads // 2))
        stamp("streams")
    if "features" in stages:
        shared_features(records, args.parallel * 2)
        stamp("features")
    if "replay" in stages:
        todo = replay_cases(args.detector, args.seed, args.threads, records)
        print(f"{len(todo)} replay cases, {args.parallel} parallel x {args.threads} threads", flush=True)
        run_all(todo, args.parallel)
        stamp("replay")
    if "levels" in stages:
        calibrated_frozen.fit_cpu(args.detector, args.seed, records, args.parallel * 2, args.threads * 2)
        for method in adaptive_levels.METHODS:
            adaptive_levels.run_cpu(args.detector, args.seed, method, records, args.threads * 2)
        if args.period == "test":
            check_test_levels(args.detector, args.seed, records)
        stamp("levels")


if __name__ == "__main__":
    main()
