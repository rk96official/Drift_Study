import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

from anomaly_detectors.configurations.periodic import monthly, triggered
from anomaly_detectors.configurations.run_replay import FAMILIES, case_dir, run_case
from anomaly_detectors.data.datasets import CPU_PARTITION, RESULTS
from evaluation.cpu_selective import METHOD_SETS
from preprocessing.injection.physical import ensure_ceilings
from runs.cpu_partition import PERIODS
from runs.cpu_partition_extras import HEAT_CONFIRM

# Published methods and retraining on the CPU partition for one detector, seed and period. Finished cases are skipped.
#   selective   CANDI and three M2N2 settings, with Le et al. and MemStream on their own detectors under MLP-AE seed 0
#   monthly     monthly retraining on all data, self-masked, fault-excluded and without faulty or labelled windows
#   tuning      the CANDI and M2N2 settings grids and MemStream with time-ordered memory on development data
#   tuned       the settings selected on development data, on the test period
#   tuned_heat, monthly_heat, triggered   the selected settings, monthly retraining and drift-triggered retraining under the 9 C ramps
SELECTIVE = ("candi", "m2n2_swat", "m2n2_smd14", "m2n2_smd21")
OWN = ("le", "le_unrestricted", "le_frozen", "memstream_frozen")
FLEET_WIDE = ("le", "le_unrestricted")
PARTS = ("selective", "monthly", "tuning", "tuned", "tuned_heat", "monthly_heat", "triggered")


def case(detector, seed, record, configuration, family, threads):
    return SimpleNamespace(dataset="cpu-partition", group=1, detector=detector, seed=seed, record=record, configuration=configuration, family=family,
                           variant="faulty_data", threads=threads, smoke=False, scope="")


# Natural runs and the five fault families on every rotation, the fleet-wide methods first, then CANDI.
def selective_cases(detector, seed, threads, records, names=None, fleet_wide=FLEET_WIDE):
    names = names or SELECTIVE + (OWN if detector == "mlp_ae" and seed == 0 else ())
    out = []
    for name in names:
        for record in records:
            natural = name not in fleet_wide or record == records[0]
            out += ([case(detector, seed, record, name, None, threads)] if natural else []) + [case(detector, seed, record, name, f, threads) for f in FAMILIES]
    order = {n: i for i, n in enumerate(fleet_wide)}
    out.sort(key=lambda c: order.get(c.configuration, len(order) - 0.5 if c.configuration.startswith("candi") else len(order)))
    return [c for c in out if not (case_dir(c) / "summary.json").exists()]


# Seed 0 runs the 9 C ramps on both periods, the other seeds on development only.
def heat_periods(seed):
    return ("development", "test") if seed == 0 else ("development",)


# CANDI and M2N2 settings selected on the development data of seed 0. The other seeds rerun that choice.
def primaries(detector):
    path = RESULTS / "evaluation" / "cpu-partition" / f"{detector}_s0" / "development" / "tuned" / "selective_points.json"
    if not path.exists():
        raise SystemExit(f"{path} missing, run the development read with --methods tuned first")
    primary = json.loads(path.read_text())["primary"]
    return list(dict.fromkeys(p.split(":")[0] for m, p in primary.items() if m in METHOD_SETS["tuned"]["tuned"]))


# Le et al. and frozen MemStream are unchanged by tuning, so their selective runs are reused.
def tuned_names(part, detector, seed):
    methods = METHOD_SETS["tuned"]
    own = [a for a in methods["own"]["memstream"] if a != "memstream_frozen"] if detector == "mlp_ae" and seed == 0 else []
    if part == "tuning":
        return [*methods["backbone"], *own]
    return [*primaries(detector), *own]


# Selected settings under the 9 C ramps. Seeds 1 to 4 also run natural and the five families.
def heat_cases(detector, seed, threads):
    families = HEAT_CONFIRM if seed == 0 else (None, *FAMILIES, *HEAT_CONFIRM)
    out = [case(detector, seed, record, name, family, threads) for period in heat_periods(seed) for record in PERIODS[period]
           for name in primaries(detector) for family in families]
    out.sort(key=lambda c: not c.configuration.startswith("candi"))
    return [c for c in out if not (case_dir(c) / "summary.json").exists()]


# Retraining tasks of every arm on every rotation, self-masked first since it takes longest.
def periodic_tasks(detector, seed, threads, records, families=FAMILIES, arms=monthly.ARMS):
    out = []
    for record in records:
        args = SimpleNamespace(dataset="cpu-partition", group=1, detector=detector, seed=seed, record=record, arms=",".join(arms), families=",".join(families), smoke=False)
        out += monthly.tasks(args, threads)
    return sorted(out, key=lambda t: t[5] != "filtered")


def part_tasks(part, detector, seed, threads, records, only):
    if part == "tuned_heat":
        return heat_cases(detector, seed, threads), run_case
    if part == "monthly_heat":
        return [t for p in heat_periods(seed) for t in periodic_tasks(detector, seed, threads, PERIODS[p], HEAT_CONFIRM)], monthly.run_task
    if part == "triggered":
        return [t for p in heat_periods(seed) for t in periodic_tasks(detector, seed, threads, PERIODS[p], (*FAMILIES, *HEAT_CONFIRM), ("triggered",))], triggered.run_task
    if part in ("tuning", "tuned"):
        names = [n for n in tuned_names(part, detector, seed) if not only or n.startswith(tuple(only.split(",")))]
        return selective_cases(detector, seed, threads, records, names, METHOD_SETS["tuned"]["fleet_wide"]), run_case
    if part == "selective":
        return selective_cases(detector, seed, threads, records), run_case
    return periodic_tasks(detector, seed, threads, records), monthly.run_task


def main():
    parser = argparse.ArgumentParser(description="published methods and retraining on the CPU partition for one detector, seed and period")
    parser.add_argument("--part", choices=PARTS, required=True)
    parser.add_argument("--detector", choices=("mlp_ae", "gru"), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--period", choices=sorted(PERIODS), default="development")
    parser.add_argument("--parallel", type=int, default=16)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--only", default="", help="comma list of configuration name prefixes, to split the tuning grid over jobs")
    args = parser.parse_args()
    started, records = time.perf_counter(), PERIODS[args.period]
    if (args.part, args.period) in (("tuning", "test"), ("tuned", "development")):
        raise SystemExit("tuning runs on the development period, tuned on the test period")
    heat = args.part in ("tuned_heat", "monthly_heat", "triggered")
    if heat:
        ensure_ceilings(CPU_PARTITION, args.parallel)
    todo, worker = part_tasks(args.part, args.detector, args.seed, args.threads, records, args.only)
    periods = heat_periods(args.seed) if heat else (args.period,)
    print(f"{len(todo)} {' + '.join(periods)} {args.part} tasks, {args.parallel} parallel x {args.threads} threads", flush=True)
    # Retraining runs the natural tasks of each period's first rotation alone first, since every rotation shares those models.
    firsts = {PERIODS[p][0] for p in periods}
    first_natural = lambda t: t[4] in firsts and t[6] == [None]
    retraining = args.part in ("monthly", "monthly_heat", "triggered")
    waves = [[t for t in todo if first_natural(t)], [t for t in todo if not first_natural(t)]] if retraining else [todo]
    for wave in waves:
        with ProcessPoolExecutor(max(1, min(args.parallel, len(wave) or 1))) as ex:
            for line in ex.map(worker, wave, chunksize=1):
                print(line, flush=True)
    print(f"=== {args.part} done ({time.perf_counter() - started:.0f} s) ===", flush=True)


if __name__ == "__main__":
    main()
