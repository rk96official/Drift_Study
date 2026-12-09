import argparse
import json
import pickle
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from anomaly_detectors.configurations.levels.features import hour_of
from anomaly_detectors.configurations.levels.level_model import (
    LEVEL_SETTINGS,
    fit,
    levels,
    natural_target,
    node_margins,
    held_out_predictions,
    pool_targets,
    pool_task,
    RecordTask,
    record_task,
    select_margin,
    write_levels,
)
from anomaly_detectors.configurations.levels.score_streams import stream_dir
from anomaly_detectors.configurations.run_replay import FAMILIES
from anomaly_detectors.data.datasets import CONFIGURATION_RESULTS, detector_root, group_dataset, load_record, master_nodes, model_dir
from anomaly_detectors.train import DETECTORS

# Calibrated frozen runs in stages. Features builds telemetry rows shared by both detectors, fit trains a level model per record without the
# record's own nodes, and on M100 levels applies the g1 models to every rack group.
M100_GROUP, M100_TEST_START, M100_GRID_END = 1, "2021-08-01", "2022-09-28 22:00:00+00:00"


def feature_root(dataset_name):
    return CONFIGURATION_RESULTS / dataset_name / "levels"


# The level model trains on the nodes outside the development placements.
def pool_nodes(dataset_name):
    dataset = group_dataset(dataset_name, M100_GROUP)
    base = load_record(dataset, "zen4.json" if dataset_name == "cpu-partition" else "m100.json")
    placed = {p["node"] for p in base["placements"]}
    return [n for n in master_nodes(dataset) if n not in placed]


# Nodes and hours a record needs levels for. A record without placements is the continuous M100 test record over every group node.
def record_scope(dataset_name, dataset, name):
    record = load_record(dataset, name)
    settings = LEVEL_SETTINGS[dataset_name]
    if not record["placements"]:
        nodes = master_nodes(dataset)
        return record, nodes, np.arange(hour_of(M100_TEST_START), hour_of(M100_GRID_END)), M100_GRID_END
    nodes = sorted(p["node"] for p in record["placements"])
    if dataset_name == "cpu-partition":
        return record, nodes, np.arange(hour_of(settings.anchor[1]), hour_of(record["horizon_end"])), record["horizon_end"]
    return record, nodes, np.arange(hour_of(record["deployment"]), hour_of(record["horizon_end"]) + 1), record["horizon_end"]


# Build the pool rows once, then the rows of every listed record with and without each fault. A tag names an extra set of faults.
def stage_features(dataset_name, group, records, families, workers, tag=""):
    root = feature_root(dataset_name)
    root.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers) as ex:
        if not (root / "pool.parquet").exists():
            dataset = group_dataset(dataset_name, M100_GROUP)
            pd.concat(
                list(ex.map(pool_task, [(dataset_name, dataset, n) for n in pool_nodes(dataset_name)], chunksize=1)), ignore_index=True
            ).to_parquet(root / "pool.parquet", index=False)
        dataset = group_dataset(dataset_name, group)
        for name in records:
            path = root / ("" if dataset_name == "cpu-partition" else f"g{group}") / name.removesuffix(".json") / f"features{tag}.parquet"
            if path.exists():
                continue
            record, nodes, wanted, end = record_scope(dataset_name, dataset, name)
            streams = [("natural", 0)] + ([(f.split(":")[0], int(f.split(":")[1])) for f in families] if record["placements"] else [])
            tasks = [RecordTask(dataset_name, dataset, record, f, k, nodes, wanted, end) for f, k in streams]
            path.parent.mkdir(parents=True, exist_ok=True)
            pd.concat(list(ex.map(record_task, tasks, chunksize=1)), ignore_index=True).to_parquet(path, index=False)
            print(f"  features {name}: {len(nodes)} nodes x {len(streams)} streams", flush=True)


def targets_of(dataset_name, group, detector, seed, nodes, workers):
    settings, streams = LEVEL_SETTINGS[dataset_name], stream_dir(dataset_name, group, detector, seed)
    tau = json.loads((model_dir(dataset_name, detector, seed) / "training_summary.json").read_text())["thresholds"]["q0.99"]
    with ProcessPoolExecutor(workers) as ex:
        found = list(ex.map(natural_target, [settings] * len(nodes), [streams] * len(nodes), nodes, [tau] * len(nodes), chunksize=1))
    return dict(zip(nodes, found)), streams, tau


def pool_margin(dataset_name, rows, y, pool, targets, streams, tau, threads):
    settings = LEVEL_SETTINGS[dataset_name]
    oof = held_out_predictions(settings, rows, y, pool, threads)
    margins = [node_margins(settings, streams, n, oof.xs(n, level=0), targets[n], tau) for n in pool]
    return select_margin(margins)


# On the CPU partition the margin comes from the pool, then each record gets a model trained without its own nodes.
def fit_cpu(detector, seed, records, workers, threads, tag=""):
    rows = pd.read_parquet(feature_root("cpu-partition") / "pool.parquet")
    pool = pool_nodes("cpu-partition")
    record_rows = {
        name: pd.read_parquet(feature_root("cpu-partition") / name.removesuffix(".json") / f"features{tag}.parquet") for name in records
    }
    nodes = sorted(set(pool) | {n for r in record_rows.values() for n in r.node.unique()})
    targets, streams, tau = targets_of("cpu-partition", 1, detector, seed, nodes, workers)
    y = pool_targets(LEVEL_SETTINGS["cpu-partition"], rows, targets)
    margin, curve = pool_margin("cpu-partition", rows, y, pool, targets, streams, tau, threads)
    root = detector_root("cpu-partition", 1, detector, seed)
    for name, place in record_rows.items():
        train = [n for n in pool if n not in set(place.node)]
        model, size = fit(LEVEL_SETTINGS["cpu-partition"], rows, y, train, threads)
        table = levels(model, place, {n: targets[n][1] for n in place.node.unique()}, 0.0, threads).assign(spec="frozen:level_reference")
        write_levels(
            root / name.removesuffix(".json") / "levels",
            table,
            dict(margin=margin, train_nodes=len(train), train_rows=size, curve=curve.round(4).to_dict("records")),
            f"frozen_level_reference{tag}",
        )
        print(f"  {detector} s{seed} {name}{tag}: {len(train)} training nodes, margin {margin}", flush=True)


# Every M100 model trained on g1, by name. There is one per held-out group, one on the whole pool, and one per g1 segment or rotation
# without its own nodes.
def m100_fit_sets(pool):
    dataset = group_dataset("m100", M100_GROUP)
    node_groups = {n: i % LEVEL_SETTINGS["m100"].held_out_groups for i, n in enumerate(pool)}
    fits = {f"oof{k}": [n for n in pool if node_groups[n] != k] for k in range(LEVEL_SETTINGS["m100"].held_out_groups)}
    fits["pool"] = pool
    names = [f"m100_test_seg{k}" for k in range(1, 8)] + [f"m100_devrot{r}" for r in range(1, 8)]
    for name in names:
        record = load_record(dataset, f"{name}.json")
        if record["placements"]:
            fits[name] = [n for n in pool if n not in {p["node"] for p in record["placements"]}]
    return fits, node_groups


# Which model scores a node. g1 segments and rotations use the model without their nodes, g1 pool nodes of the continuous record use their
# held-out group, the rest the pool model.
def m100_fit_name(group, record_name, node, node_groups):
    stem = record_name.removesuffix(".json")
    if group != M100_GROUP:
        return "pool"
    if stem.startswith("m100_test_seg") or stem.startswith("m100_devrot"):
        return stem
    if stem == "m100_test_continuous" and node in node_groups:
        return f"oof{node_groups[node]}"
    return "pool"


# Train and save every g1 model of a detector with its held-out margin for the level stage.
def fit_m100(detector, seed, workers, threads):
    rows, pool = pd.read_parquet(feature_root("m100") / "pool.parquet"), pool_nodes("m100")
    targets, streams, tau = targets_of("m100", M100_GROUP, detector, seed, pool, workers)
    y = pool_targets(LEVEL_SETTINGS["m100"], rows, targets)
    fits, node_groups = m100_fit_sets(pool)
    folder = feature_root("m100") / f"{detector}_s{seed}"
    (folder / "models").mkdir(parents=True, exist_ok=True)
    sizes = {}
    for name, nodes in fits.items():
        model, sizes[name] = fit(LEVEL_SETTINGS["m100"], rows, y, nodes, threads)
        (folder / "models" / f"{name}.pkl").write_bytes(pickle.dumps(model))
    margin, curve = pool_margin("m100", rows, y, pool, targets, streams, tau, threads)
    (folder / "margins.json").write_text(
        json.dumps(dict(margin=margin, folds=node_groups, fits=sizes, curve=curve.round(4).to_dict("records")), indent=1)
    )
    print(f"  m100 {detector} s{seed}: {len(fits)} fits, margin {margin}", flush=True)


# Apply the saved g1 models to one rack group's records, with anchors from that group's own scores.
def levels_m100(group, detector, seed, records, workers, threads, tag=""):
    folder = feature_root("m100") / f"{detector}_s{seed}"
    node_groups = json.loads((folder / "margins.json").read_text())["folds"]
    models = {}
    for name in records:
        place = pd.read_parquet(feature_root("m100") / f"g{group}" / name.removesuffix(".json") / f"features{tag}.parquet")
        targets, _, _ = targets_of("m100", group, detector, seed, sorted(place.node.unique()), workers)
        parts = []
        for node, part in place.groupby("node"):
            fit_name = m100_fit_name(group, name, node, node_groups)
            models.setdefault(fit_name, pickle.loads((folder / "models" / f"{fit_name}.pkl").read_bytes()))
            parts.append(levels(models[fit_name], part, {node: targets[node][1]}, 0.0, threads).assign(fit=fit_name))
        table = pd.concat(parts, ignore_index=True).assign(spec="frozen:level_reference")
        write_levels(
            detector_root("m100", group, detector, seed) / name.removesuffix(".json") / "levels",
            table,
            json.loads((folder / "margins.json").read_text()) | dict(folds=None),
            f"frozen_level_reference{tag}",
        )
        print(f"  m100 g{group} {detector} s{seed} {name}: {place.node.nunique()} nodes", flush=True)


def main():
    parser = argparse.ArgumentParser(description="calibrated frozen detector, features, level models, margins and level tables")
    parser.add_argument("--stage", choices=("features", "fit", "levels"), required=True)
    parser.add_argument("--dataset", choices=sorted(LEVEL_SETTINGS), required=True)
    parser.add_argument("--group", type=int, default=M100_GROUP)
    parser.add_argument("--detector", choices=sorted(DETECTORS))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--records", default="", help="comma list of placement records")
    parser.add_argument("--families", default=",".join(FAMILIES))
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--threads", type=int, default=16)
    args = parser.parse_args()
    records = [r for r in args.records.split(",") if r]
    if args.stage == "features":
        stage_features(args.dataset, args.group, records, args.families.split(","), args.workers)
    elif args.stage == "fit" and args.dataset == "cpu-partition":
        fit_cpu(args.detector, args.seed, records, args.workers, args.threads)
    elif args.stage == "fit":
        fit_m100(args.detector, args.seed, args.workers, args.threads)
    else:
        levels_m100(args.group, args.detector, args.seed, records, args.workers, args.threads)


if __name__ == "__main__":
    main()
