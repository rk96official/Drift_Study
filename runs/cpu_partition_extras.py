import argparse
import time

from anomaly_detectors.configurations.levels import adaptive_levels, calibrated_frozen
from anomaly_detectors.configurations.run_replay import FAMILIES, SCREENED, case_dir
from anomaly_detectors.data.datasets import CPU_PARTITION
from preprocessing.injection import cpu_records, physical
from preprocessing.injection.physical import ensure_ceilings
from preprocessing.injection.placement import cpu_fleet
from runs.cpu_partition import CONFIGURATIONS, PERIODS, VARIANTS, case, check_test_levels, run_all, shared_features

# Extra CPU partition cases for one detector and seed.
#   exposure      shared adaptation with the stuck fault on 12, 54 or 109 nodes at once
#   screened      frozen, Local and Shared behind the sensor check, natural and under the five fault families
#   heat          heat ramps of 3, 6 and 9 C over 7 and 28 days for every configuration
#   heat_confirm  the 9 C ramps on test seed 0 and on development seeds 1 to 4
#   physical      thermal interface and airflow faults at 9 C with the fan response
EXPOSURE = {"development": ("zen4_mix12.json", "zen4_mix54.json", "zen4_mix109.json"), "test": ("zen4_test_mix12.json", "zen4_test_mix109.json")}
# Every node gets the same rise, capped at the fleet's temperature ceiling.
HEAT_SETS = ((("heat7d:3", "heat28d:3"), "_heat3"), (("heat7d:6", "heat28d:6"), "_heat6"), (("heat7d:9", "heat28d:9"), "_heat9"))
HEAT = tuple(f for families, _ in HEAT_SETS for f in families)
HEAT_CONFIRM, HEAT_TAG = HEAT_SETS[-1]
PHYSICAL_FAMILIES, PHYSICAL_TAG = ("tim7d:9", "airflow7d:9"), "_physical9"
EXTRA_SETS = {"heat": HEAT_SETS, "physical": ((PHYSICAL_FAMILIES, PHYSICAL_TAG),)}
# Period, seeds and whether only the core set runs. Seeds 1 to 4 skip the slow shared cases.
CONFIRM_PLAN = (("test", (0,), False), ("development", (1, 2, 3, 4), True))
CORE = ("frozen", "node_local")


# Exposure cases of a period. The records are written first when missing.
def exposure_cases(detector, seed, period, threads):
    if not all((CPU_PARTITION.prep / "placements" / name).exists() for names in EXPOSURE.values() for name in names):
        cpu_records.exposure(cpu_fleet())
    out = [case(detector, seed, name, "fleet", "stuck:0", "faulty_data", threads) for name in EXPOSURE[period]]
    return [c for c in out if not (case_dir(c) / "summary.json").exists()]


def extra_cases(detector, seed, threads, families):
    out = [case(detector, seed, record, configuration, family, variant, threads) for configuration in CONFIGURATIONS for record in PERIODS["development"]
           for family in families for variant in VARIANTS.get(configuration, ("faulty_data",))]
    return [c for c in out if not (case_dir(c) / "summary.json").exists()]


# Sensor check cases with the shared model's natural run once, the slow shared cases first.
def screened_cases(detector, seed, threads, records=PERIODS["development"], families=FAMILIES):
    out = []
    for name in SCREENED:
        for record in records:
            natural = not name.startswith("fleet") or record == records[0]
            out += ([case(detector, seed, record, name, None, "faulty_data", threads)] if natural else [])
            out += [case(detector, seed, record, name, f, "faulty_data", threads) for f in families]
    out.sort(key=lambda c: not c.configuration.startswith("fleet"))
    return [c for c in out if not (case_dir(c) / "summary.json").exists()]


# Cases of the 9 C confirmation plan, with the screened stuck fault beside the full test set.
def confirm_cases(detector, threads, families):
    out = []
    for period, seeds, core in CONFIRM_PLAN:
        records = PERIODS[period]
        for seed in seeds:
            out += [case(detector, seed, record, configuration, f, variant, threads) for configuration in CONFIGURATIONS if not core or configuration in CORE
                    for record in records for f in families for variant in VARIANTS.get(configuration, ("faulty_data",))]
            out += screened_cases(detector, seed, threads, records, (*families, *(() if core else ("stuck:0",))))
    out.sort(key=lambda c: not c.configuration.startswith("fleet"))
    return [c for c in out if not (case_dir(c) / "summary.json").exists()]


def confirm_levels(detector, parallel, threads, families, tag):
    for period, seeds, _ in CONFIRM_PLAN:
        records = PERIODS[period]
        shared_features(records, parallel * 2, families, tag)
        for seed in seeds:
            calibrated_frozen.fit_cpu(detector, seed, records, parallel * 2, threads * 2, tag)
            for method in adaptive_levels.METHODS:
                adaptive_levels.run_cpu(detector, seed, method, records, threads * 2, tag)
            if period == "test":
                check_test_levels(detector, seed, records, tag)


def main():
    parser = argparse.ArgumentParser(description="extra CPU partition cases for one detector and seed")
    parser.add_argument("--part", choices=("exposure", "screened", "heat_confirm", *EXTRA_SETS), required=True)
    parser.add_argument("--detector", choices=("mlp_ae", "gru"), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--period", choices=sorted(PERIODS), default="development")
    parser.add_argument("--parallel", type=int, default=16)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    started = time.perf_counter()
    if args.part in ("heat_confirm", *EXTRA_SETS):
        ensure_ceilings(CPU_PARTITION, args.parallel)
    if args.part == "heat_confirm":
        confirm_levels(args.detector, args.parallel, args.threads, HEAT_CONFIRM, HEAT_TAG)
        print(f"=== {args.part} levels done ({time.perf_counter() - started:.0f} s) ===", flush=True)
        todo = confirm_cases(args.detector, args.threads, HEAT_CONFIRM)
    elif args.part == "exposure":
        todo = exposure_cases(args.detector, args.seed, args.period, args.threads)
    elif args.period != "development":
        raise SystemExit(f"the {args.part} cases cover the development period only")
    elif args.part == "screened":
        todo = screened_cases(args.detector, args.seed, args.threads)
    else:
        families = [f for sets, _ in EXTRA_SETS[args.part] for f in sets]
        todo = extra_cases(args.detector, args.seed, args.threads, families)
        if args.part == "physical":
            physical.ensure_model(CPU_PARTITION, args.parallel)
        todo = sorted(todo + screened_cases(args.detector, args.seed, args.threads, families=families), key=lambda c: not c.configuration.startswith("fleet"))
    print(f"{len(todo)} {args.period} {args.part} cases, {args.parallel} parallel x {args.threads} threads", flush=True)
    run_all(todo, args.parallel)
    if args.part in EXTRA_SETS:
        records = PERIODS["development"]
        for families, tag in EXTRA_SETS[args.part]:
            shared_features(records, args.parallel * 2, families, tag)
            calibrated_frozen.fit_cpu(args.detector, args.seed, records, args.parallel * 2, args.threads * 2, tag)
            for method in adaptive_levels.METHODS:
                adaptive_levels.run_cpu(args.detector, args.seed, method, records, args.threads * 2, tag)
    print(f"=== {args.part} done ({time.perf_counter() - started:.0f} s) ===", flush=True)


if __name__ == "__main__":
    main()
