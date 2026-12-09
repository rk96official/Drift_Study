import argparse
import fcntl
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from types import SimpleNamespace

from anomaly_detectors.configurations.levels import adaptive_levels, calibrated_frozen, score_streams
from anomaly_detectors.configurations.periodic import events, monthly
from anomaly_detectors.configurations.run_replay import FAMILIES, POOL_PARTS, SCREENED, case_dir, run_case
from anomaly_detectors.data.datasets import CONFIGURATION_RESULTS, group_dataset
from evaluation.m100_tuned import GRID_NAMES, primary_configurations
from preprocessing.injection.physical import ensure_ceilings
from preprocessing.injection.m100_records import cells
from preprocessing.m100.build import DEVELOPMENT_GROUP

# M100 for one detector and seed over a list of rack groups, by stage. A cell is the development record of group 1 or one of the seven test segments of a
# group, with 12 placements each. Seeds above 0 skip the stages from heat on. Finished cases are skipped.
#   harness        Shared, Local, frozen and Local with step scaled by 1/N, natural and under the five families, plus their natural runs over the continuous record
#   features, levels   calibrated frozen and adaptive level tables
#   chains         natural monthly retraining chains for the recorded events
#   selective      CANDI and M2N2 per cell, on the continuous record, the test cut and the development pool
#   monthly        the four retraining arms per cell
#   heat           the 9 C ramps under the harness, the published methods and monthly retraining, with their level tables
#   tuning, tuned, tuned_events   the CANDI and M2N2 settings grid on development data, then the selected settings on every cell and the recorded events
#   screened       frozen, Local and Shared behind the sensor check
STAGES = ("streams", "harness", "features", "levels", "chains", "selective", "monthly", "heat", "tuning", "tuned", "tuned_events", "screened")
HARNESS = ("fleet", "node_local", "frozen", "rate_matched")
SELECTIVE = ("candi", "m2n2_swat", "m2n2_smd14", "m2n2_smd21")
CLEAN = ("fleet", "node_local")
CONTINUOUS, TEST_CUT, DEVELOPMENT = "m100_test_continuous.json", "m100_test_testcut.json", "m100.json"
# Every node gets the same 9 C rise, capped at the rack group's temperature ceiling.
HEAT, HEAT_TAG = ("heat7d:9", "heat28d:9"), "_heat9"


def case(group, detector, seed, record, configuration, family, variant, threads, scope=""):
    return SimpleNamespace(dataset="m100", group=group, detector=detector, seed=seed, record=record, configuration=configuration, family=family, variant=variant,
                           threads=threads, smoke=False, scope=scope)


def record_cases(group, detector, seed, record, configurations, threads, families=FAMILIES, natural=True):
    out = []
    for name in configurations:
        out += [case(group, detector, seed, record, name, None, "faulty_data", threads)] if natural else []
        out += [case(group, detector, seed, record, name, f, v, threads) for f in families for v in (("faulty_data", "clean") if name in CLEAN else ("faulty_data",))]
    return out


def cell_records(group):
    return [name for _, name in cells(group)]


def stage_cases(stage, group, detector, seed, threads):
    records, out = cell_records(group), []
    if seed and stage in ("heat", "tuning", "tuned", "tuned_events", "screened"):
        return []
    if stage == "harness":
        for record in records:
            out += record_cases(group, detector, seed, record, HARNESS, threads)
        out += [case(group, detector, seed, CONTINUOUS, name, None, "faulty_data", threads) for name in HARNESS] if not seed else []
        # Every seed needs the frozen continuous run of the development group, where its alarm levels are selected.
        out += [case(group, detector, seed, CONTINUOUS, "frozen", None, "faulty_data", threads)] if seed and group == DEVELOPMENT_GROUP else []
        out += [case(group, detector, seed, DEVELOPMENT, "node_local", None, "faulty_data", threads, scope="pool")] if group == DEVELOPMENT_GROUP else []
    elif stage == "selective":
        for record in records:
            out += record_cases(group, detector, seed, record, SELECTIVE, threads)
        out += [case(group, detector, seed, CONTINUOUS, name, None, "faulty_data", threads) for name in SELECTIVE] if not seed else []
        out += [case(group, detector, seed, TEST_CUT, "candi", None, "faulty_data", threads)] if not seed else []
        if group == DEVELOPMENT_GROUP:
            out += [case(group, detector, seed, DEVELOPMENT, name, None, "faulty_data", threads, scope=f"pool{k}") for name in SELECTIVE for k in range(POOL_PARTS)]
    elif stage == "heat":
        for record in records:
            out += record_cases(group, detector, seed, record, HARNESS + SELECTIVE, threads, HEAT, natural=False)
    elif stage == "tuning" and group == DEVELOPMENT_GROUP:
        out += record_cases(group, detector, seed, DEVELOPMENT, GRID_NAMES, threads)
        out += [case(group, detector, seed, DEVELOPMENT, name, None, "faulty_data", threads, scope=f"pool{k}") for name in GRID_NAMES for k in range(POOL_PARTS)]
    elif stage == "tuned":
        primaries = primary_configurations(detector, seed)
        if not primaries:
            raise SystemExit("selected settings missing, run the M100 tuned read on the development period first")
        for record in records:
            out += record_cases(group, detector, seed, record, primaries, threads, FAMILIES + HEAT)
    elif stage == "tuned_events":
        primaries = primary_configurations(detector, seed)
        if not primaries:
            raise SystemExit("selected settings missing, run the M100 tuned read on the development period first")
        out += [case(group, detector, seed, TEST_CUT if name.startswith("candi") else CONTINUOUS, name, None, "faulty_data", threads) for name in primaries]
    elif stage == "screened":
        for record in records:
            out += record_cases(group, detector, seed, record, tuple(SCREENED), threads, FAMILIES + HEAT)
    order = {name: i for i, name in enumerate(("fleet", "fleet_screened", "candi"))}
    out.sort(key=lambda c: order.get("candi" if c.configuration.startswith("candi") else c.configuration, len(order)))
    return [c for c in out if not (case_dir(c) / "summary.json").exists()]


# Run tasks in parallel, printing one line per task as it finishes.
def run_all(tasks, worker, parallel):
    if tasks:
        with ProcessPoolExecutor(max(1, min(parallel, len(tasks)))) as ex:
            for done in as_completed([ex.submit(worker, t) for t in tasks]):
                print(done.result(), flush=True)


def monthly_tasks(groups, detector, seed, threads, families=FAMILIES):
    out = []
    for group in groups:
        for record in cell_records(group):
            args = SimpleNamespace(dataset="m100", group=group, detector=detector, seed=seed, record=record, arms=",".join(monthly.ARMS), families=",".join(families), smoke=False)
            out += monthly.tasks(args, threads)
    return sorted(out, key=lambda t: t[5] != "filtered")


# Level records of a group are its cells and the continuous record.
def level_records(group):
    return cell_records(group) + [CONTINUOUS]


# Level features under a lock, since both detector jobs share them.
def shared_features(groups, records_of, families, workers, tag=""):
    lock = CONFIGURATION_RESULTS / "m100" / "levels" / ".lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with open(lock, "w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        for group in groups:
            calibrated_frozen.stage_features("m100", group, records_of(group), families, workers, tag)
        fcntl.flock(handle, fcntl.LOCK_UN)


# Levels are fitted on the development pool and applied to every listed group. The 9 C ramps get their own tagged tables.
def level_stage(stage, groups, detector, seed, workers, threads):
    if stage == "features":
        shared_features(groups, level_records, FAMILIES, workers)
        return
    if stage == "levels":
        calibrated_frozen.fit_m100(detector, seed, workers, threads)
        for method in adaptive_levels.METHODS:
            adaptive_levels.fit_m100(detector, seed, method, threads)
        for group in groups:
            calibrated_frozen.levels_m100(group, detector, seed, level_records(group), workers, threads)
            for method in adaptive_levels.METHODS:
                adaptive_levels.levels_m100(group, detector, seed, method, level_records(group), threads)
        return
    shared_features(groups, cell_records, HEAT, workers, HEAT_TAG)
    for group in groups:
        calibrated_frozen.levels_m100(group, detector, seed, cell_records(group), workers, threads, HEAT_TAG)
        for method in adaptive_levels.METHODS:
            adaptive_levels.levels_m100(group, detector, seed, method, cell_records(group), threads, HEAT_TAG)


def main():
    parser = argparse.ArgumentParser(description="M100 stages for one detector and seed over a list of rack groups")
    parser.add_argument("--stage", choices=STAGES, required=True)
    parser.add_argument("--detector", choices=("mlp_ae", "gru"), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--groups", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--parallel", type=int, default=16)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    groups, started = [int(g) for g in args.groups.split(",")], time.perf_counter()
    if args.stage == "streams":
        score_streams.main_for("m100", groups, args.detector, args.seed, args.parallel, args.threads)
    elif args.stage in ("features", "levels"):
        level_stage(args.stage, groups, args.detector, args.seed, args.parallel, args.threads)
    elif args.stage == "chains":
        tasks = [events.ChainTask(g, args.detector, args.seed, arm, args.threads) for g in groups for arm in events.ARMS]
        run_all([t for t in tasks if t[3] == "frozen"], events.run_arm, args.parallel)
        run_all([t for t in tasks if t[3] != "frozen"], events.run_arm, args.parallel)
    elif args.stage == "monthly":
        run_all(monthly_tasks(groups, args.detector, args.seed, args.threads), monthly.run_task, args.parallel)
    else:
        if args.stage in ("heat", "tuned", "screened"):
            for g in groups:
                ensure_ceilings(group_dataset("m100", g), args.parallel)
        todo = [c for g in groups for c in stage_cases(args.stage, g, args.detector, args.seed, args.threads)]
        print(f"{len(todo)} {args.stage} cases, {args.parallel} parallel x {args.threads} threads", flush=True)
        run_all(todo, run_case, args.parallel)
        if args.stage == "heat" and not args.seed:
            run_all(monthly_tasks(groups, args.detector, args.seed, args.threads, HEAT), monthly.run_task, args.parallel)
        if args.stage == "heat":
            level_stage(args.stage, groups, args.detector, args.seed, args.parallel, args.threads)
    print(f"=== {args.stage} done ({time.perf_counter() - started:.0f} s) ===", flush=True)


if __name__ == "__main__":
    main()
