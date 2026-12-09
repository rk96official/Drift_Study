import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from anomaly_detectors.configurations import linear_adapter, policy as frozen, screened
from anomaly_detectors.configurations.selective import candi, le_et_al, m2n2, memstream
from anomaly_detectors.configurations.stream_replay import BLOCK_MIN, LearnFromOriginal, Ledger, PairedScoring, load_fleet, replay
from anomaly_detectors.data.datasets import (
    CONFIGURATION_RESULTS,
    DATASETS,
    detector_root,
    group_dataset,
    load_record,
    master_nodes,
    model_dir,
    naive_utc,
)
from anomaly_detectors.train import DETECTORS
from preprocessing.injection import overlay
from preprocessing.injection.placement import x_columns

# Configuration name to its module and build options. Each module has build(case_setup, **options) and layout(**options).
CONFIGURATIONS = {"frozen": (frozen, {}), **{kind: (linear_adapter, dict(kind=kind)) for kind in ("node_local", "fleet", "rate_matched")},
                  "candi": (candi, {}), **{f"m2n2_{s}": (m2n2, dict(setting=s)) for s in m2n2.SETTINGS},
                  **{("le" if arm == "le" else f"le_{arm}"): (le_et_al, dict(arm=arm)) for arm in le_et_al.ARMS},
                  "memstream_frozen": (memstream, dict(arm="frozen"))}
# The CPU tuning grids of CANDI and M2N2, and MemStream with its memory written in time order.
TUNED = {**{f"candi_{s}": (candi, dict(setting=s)) for s in candi.SETTINGS}, **{f"m2n2_{s}": (m2n2, dict(setting=s)) for s in m2n2.GRID},
         "memstream_ordered": (memstream, dict(arm="memstream")), "memstream_unrestricted_ordered": (memstream, dict(arm="unrestricted"))}
CONFIGURATIONS.update(TUNED)
# Base configurations that also run behind the sensor check.
SCREENED = {f"{base}_screened": base for base in ("frozen", "node_local", "fleet")}
# Le et al. and MemStream bring their own detectors, which reuse the MLP-AE scaler.
MLP_AE_ONLY = ("le", "le_frozen", "le_unrestricted", "memstream_frozen", "memstream_ordered", "memstream_unrestricted_ordered")
FAMILIES = ("offset:2", "ramp:2", "variance:2", "stuck:0", "corr_break:0")
SEED_DAYS, SMOKE_DAYS, POOL_PARTS = 7, 3, 8


def layout(name):
    if name in SCREENED:
        return dict(layout(SCREENED[name]), variants=("faulty_data",))
    module, options = CONFIGURATIONS[name]
    return module.layout(**options)


def build_policy(name, case_setup):
    if name in SCREENED:
        return screened.build(case_setup, build_policy(SCREENED[name], case_setup))
    module, options = CONFIGURATIONS[name]
    return module.build(case_setup, **options)


def load_base_model(dataset_name, detector, seed):
    folder = model_dir(dataset_name, detector, seed)
    summary = json.loads((folder / "training_summary.json").read_text())
    return DETECTORS[detector][0].load_state(folder), summary["thresholds"]["q0.99"]


# Fleet order is every node outside the anchor placements, then the anchor placements. The anchor is the record's focal nodes when it has
# them, else the development placements on the CPU partition and M100 rotations, else the record's own placements.
def fleet_nodes(dataset, record):
    development = "zen4.json" if dataset.component == "zen4" else "m100.json"
    base = load_record(dataset, development) if dataset.component == "zen4" or "rotation" in record else record
    placed = sorted(record["focal"]) if "focal" in record else sorted(p["node"] for p in base["placements"])
    return [n for n in master_nodes(dataset) if n not in placed] + placed


# A pool scope replays the nodes outside the record's placements, all of them or one of POOL_PARTS interleaved parts.
def pool_scope(pool, scope):
    if scope == "pool":
        return pool
    return pool[int(scope[4:])::POOL_PARTS] if scope.startswith("pool") else []


def case_dir(case):
    name = (
        case.configuration
        + ("_clean" if case.variant == "clean" else "")
        + (f"_{case.scope}" if case.scope else "")
        + ("_smoke" if case.smoke else "")
    )
    return (
        detector_root(case.dataset, case.group, case.detector, case.seed)
        / case.record.removesuffix(".json")
        / (case.family.replace(":", "k") if case.family else "natural")
        / name
    )


# Everything one replay needs, with the case's fault registered on its placements.
def prepare_case(case):
    dataset = group_dataset(case.dataset, case.group)
    record = load_record(dataset, case.record)
    base_model, tau = load_base_model(case.dataset, case.detector, case.seed)
    window, step = base_model.config["window"], 1 if dataset.component == "zen4" else 15
    overlay.clear()
    if case.family:
        family, k = case.family.split(":")
        overlay.register(dataset, record, family, int(k))
    fleet, node_scope = fleet_nodes(dataset, record), layout(case.configuration)
    placed = sorted(p["node"] for p in record["placements"])
    nodes = fleet if node_scope["nodes"] == "fleet" or not placed else placed[:2] if case.smoke else placed
    nodes = pool_scope(sorted(n for n in fleet if n not in placed), case.scope) or nodes
    paired_nodes = [n for n in nodes if n in placed] if node_scope["paired"] == "placements" else nodes
    onset = min((naive_utc(p["first"]) for p in record["placements"] if p["node"] in nodes), default=None)
    seed_start = pd.Timestamp(record["deployment"], tz="UTC") - pd.Timedelta(days=SEED_DAYS)
    horizon = pd.Timestamp(record["horizon_end"]).tz_convert("UTC")
    smoke_start = max(pd.Timestamp(onset, tz="UTC"), seed_start) if onset is not None else seed_start
    end = smoke_start + pd.Timedelta(days=SMOKE_DAYS) if case.smoke else horizon + pd.Timedelta(minutes=window)
    channels, base = x_columns(dataset), DATASETS[case.dataset]
    case_setup = SimpleNamespace(
        case=case,
        dataset=dataset,
        record=record,
        base_model=base_model,
        model_folder=model_dir(case.dataset, case.detector, case.seed),
        tau=tau,
        forecaster=case.detector == "gru",
        window=window,
        channels=channels,
        block=max(1, BLOCK_MIN // step),
        nodes=nodes,
        paired_nodes=paired_nodes,
        fleet=fleet,
        seed_start=seed_start,
        end=end,
        onset=onset,
        reference_end=naive_utc(base.reference[1]),
        validation_start=naive_utc(base.validation_start),
        validation_span=(base.validation_start, base.reference[1]),
    )
    return case_setup


# Windows with an added fault whose unmodified window is not valid, since injection fills missing cells. One file per fault folder.
def save_unpaired(folder, stamps, data, unmodified_data):
    path = folder / "twin_invalid.parquet"
    if path.exists():
        return
    rows = [
        pd.DataFrame(dict(node=node, timestamp=stamps[np.flatnonzero(valid & ~unmodified_data[node][1])]))
        for node, (_, valid) in data.items()
        if node in unmodified_data
    ]
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / f"twin_invalid.{os.getpid()}.parquet"
    pd.concat(rows, ignore_index=True).to_parquet(tmp, index=False)
    os.replace(tmp, path)


# Replay one configuration on one record, without a fault or with one, and write the ledger, the paired scores and a summary.
def run_case(case):
    out = case_dir(case)
    if (out / "summary.json").exists():
        return f"{out.relative_to(CONFIGURATION_RESULTS)}: done before"
    if case.configuration in MLP_AE_ONLY and case.detector != "mlp_ae":
        raise ValueError(f"{case.configuration} uses the MLP-AE scaler, run it with --detector mlp_ae")
    torch.manual_seed(0)
    torch.set_num_threads(case.threads)
    started, case_setup = time.perf_counter(), prepare_case(case)
    policy = build_policy(case.configuration, case_setup)
    stamps, data = load_fleet(
        case_setup.dataset, case_setup.nodes, case_setup.channels, case_setup.window, case_setup.seed_start, case_setup.end
    )
    policy.screen.prepare(stamps, data)
    paired = clean = None
    if case.family:
        with overlay.suspended():
            _, unmodified_data = load_fleet(
                case_setup.dataset, case_setup.paired_nodes, case_setup.channels, case_setup.window, case_setup.seed_start, case_setup.end
            )
        save_unpaired(out.parent, stamps, data, unmodified_data)
        if case.variant == "clean":
            policy = clean = LearnFromOriginal(policy, unmodified_data, case_setup.window)
        policy = paired = PairedScoring(
            policy,
            stamps,
            unmodified_data,
            case_setup.window,
            case_setup.onset,
            case_setup.end.tz_convert("UTC").tz_localize(None).to_datetime64(),
        )
    ledger = Ledger()
    replay(policy, stamps, data, case_setup.window, ledger, case_setup.block)
    overlay.clear()
    out.mkdir(parents=True, exist_ok=True)
    ledger.frame().to_parquet(out / "ledger.parquet", index=False)
    if paired is not None:
        paired.frame().to_parquet(out / "twin.parquet", index=False)
    # Updates come from the policy's own count because CANDI can flush both of its buffers in one block.
    counts = dict(ledger.summary(), updates=int(policy.updates))
    tau = policy.own_threshold if policy.own_threshold is not None else case_setup.tau
    summary = dict(
        vars(case),
        nodes=case_setup.nodes,
        tau=tau,
        block_rows=case_setup.block,
        seed_start=str(case_setup.seed_start),
        horizon=str(case_setup.end),
        untwinned_offered=clean.unpaired if clean else None,
        seconds=round(time.perf_counter() - started),
        **counts,
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    return f"{out.relative_to(CONFIGURATION_RESULTS)}: {summary['windows']:,} windows, {summary['updates']} updates, {summary['seconds']} s"


# The natural run of each configuration and every fault family with each of its variants.
def cases(args):
    out = []
    families = [] if args.families == "natural" else args.families.split(",")
    for name in args.configurations.split(","):
        variants = layout(name)["variants"]
        for family in [None] + families:
            for variant in variants if family else ("faulty_data",):
                out.append(
                    SimpleNamespace(
                        dataset=args.dataset,
                        group=args.group,
                        detector=args.detector,
                        seed=args.seed,
                        record=args.record,
                        configuration=name,
                        family=family,
                        variant=variant,
                        threads=args.threads,
                        smoke=args.smoke,
                        scope=args.scope,
                    )
                )
    return out


def main():
    parser = argparse.ArgumentParser(description="replay configurations on a placement record, without and with injected faults")
    parser.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    parser.add_argument("--group", type=int, default=1, help="M100 rack group 0-7")
    parser.add_argument("--detector", choices=sorted(DETECTORS), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--record", required=True, help="placement record file, for example zen4.json or m100_test_seg2.json")
    parser.add_argument("--configurations", default=",".join([*CONFIGURATIONS, *SCREENED]))
    parser.add_argument("--families", default=",".join(FAMILIES))
    parser.add_argument("--parallel", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--scope", choices=("", "pool", *(f"pool{k}" for k in range(POOL_PARTS))), default="",
                        help="pool replays every node outside the record's placements, pool<k> one of 8 interleaved parts")
    parser.add_argument("--smoke", action="store_true", help="first 2 placement nodes, 3 days from the onset")
    args = parser.parse_args()
    tasks = cases(args)
    print(f"{len(tasks)} cases, {args.parallel} parallel x {args.threads} threads", flush=True)
    with ProcessPoolExecutor(min(args.parallel, len(tasks))) as ex:
        for line in ex.map(run_case, tasks, chunksize=1):
            print(line, flush=True)


if __name__ == "__main__":
    main()
