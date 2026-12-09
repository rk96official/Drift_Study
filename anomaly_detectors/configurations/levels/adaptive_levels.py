import argparse
import json
import pickle

import numpy as np
import pandas as pd

from anomaly_detectors.configurations.levels.calibrated_frozen import M100_GROUP, feature_root, m100_fit_name, m100_fit_sets, pool_nodes
from anomaly_detectors.configurations.levels.features import hours_of
from anomaly_detectors.configurations.levels.level_model import (
    LEVEL_SETTINGS,
    fit,
    levels,
    margins_from,
    held_out_predictions,
    select_margin,
    stream_scores,
    target_from,
    write_levels,
)
from anomaly_detectors.configurations.levels.score_streams import stream_dir
from anomaly_detectors.data.datasets import detector_root, model_dir
from anomaly_detectors.train import DETECTORS

# Adaptive levels refit the calibrated frozen model to the adapter's own trailing threshold, from one week after the adapter starts. The
# margin is the smallest value from -1 to 2 whose held-out burden stays within 1.5 times trailing frozen.
MARGINS, TARGET = np.round(np.arange(-1.0, 2.0001, 0.05), 2), 1.5
METHODS = ("fleet", "node_local")
DEVELOPMENT_RECORD = {"cpu-partition": "zen4.json", "m100": "m100.json"}


# Shared adaptation runs over the whole fleet and local adaptation over the pool nodes.
def method_ledger(dataset_name, detector, seed, method):
    name = "fleet" if method == "fleet" else "node_local_pool"
    return (
        detector_root(dataset_name, M100_GROUP, detector, seed)
        / DEVELOPMENT_RECORD[dataset_name].removesuffix(".json")
        / "natural"
        / name
        / "ledger.parquet"
    )


# For each pool node, the frozen scores before the adapter starts joined to the adapter's scores, with the start hour and the plain frozen
# scores.
def adapted_series(dataset_name, detector, seed, method, pool):
    streams = stream_dir(dataset_name, M100_GROUP, detector, seed)
    ledger = pd.read_parquet(method_ledger(dataset_name, detector, seed, method), columns=["node", "timestamp", "score"])
    out = {}
    for node, led in ledger[ledger.node.isin(pool)].sort_values(["node", "timestamp"]).groupby("node"):
        t, s = stream_scores(streams, node)
        ta, sa = led.timestamp.to_numpy().astype("datetime64[m]"), led.score.to_numpy(np.float64)
        start = ta[0]
        out[node] = (np.concatenate([t[t < start], ta]), np.concatenate([s[t < start], sa]), int(hours_of(np.array([start]))[0]), t, s)
    return out


# Fit one method's level model on a set of training nodes and choose its margin from held-out predictions.
def fit_method(dataset_name, rows, series, train, tau, threads):
    settings = LEVEL_SETTINGS[dataset_name]
    first_full = max(series[n][2] for n in train if n in series) + 168
    frozen = {n: target_from(settings, series[n][3], series[n][4], tau) for n in train if n in series}
    adapted = {n: target_from(settings, series[n][0], series[n][1], tau)[0] for n in frozen}
    y = np.full(len(rows), np.nan, np.float32)
    for node, idx in rows.groupby("node").indices.items():
        if node in adapted:
            hours = rows.hour.to_numpy()[idx]
            y[idx] = np.where(hours >= first_full, (adapted[node].reindex(hours) - frozen[node][1]).to_numpy(), np.nan)
    nodes = [n for n in train if n in frozen]
    oof = held_out_predictions(settings, rows, y, nodes, threads)
    margins = []
    for n in nodes:
        pred = oof.xs(n, level=0)
        z, _ = margins_from(settings, series[n][0], series[n][1], pred, (adapted[n], frozen[n][1]), tau)
        _, admit = margins_from(settings, series[n][3], series[n][4], pred.iloc[:0], frozen[n], tau)
        margins.append((z, admit))
    bstar, curve = select_margin(margins, MARGINS, TARGET)
    model, size = fit(settings, rows, y, nodes, threads)
    return model, bstar, curve, dict(first_full_hour=first_full, train_nodes=len(nodes), train_rows=size)


# On the CPU partition each record gets its own model and margin, trained without the record's nodes.
def run_cpu(detector, seed, method, records, threads, tag=""):
    rows, pool = pd.read_parquet(feature_root("cpu-partition") / "pool.parquet"), pool_nodes("cpu-partition")
    tau = json.loads((model_dir("cpu-partition", detector, seed) / "training_summary.json").read_text())["thresholds"]["q0.99"]
    series = adapted_series("cpu-partition", detector, seed, method, pool)
    streams = stream_dir("cpu-partition", M100_GROUP, detector, seed)
    for name in records:
        place = pd.read_parquet(feature_root("cpu-partition") / name.removesuffix(".json") / f"features{tag}.parquet")
        train = [n for n in pool if n not in set(place.node)]
        model, bstar, curve, info = fit_method("cpu-partition", rows, series, train, tau, threads)
        anchors = {n: target_from(LEVEL_SETTINGS["cpu-partition"], *stream_scores(streams, n), tau)[1] for n in place.node.unique()}
        table = levels(model, place, anchors, bstar, threads).assign(spec=f"{method}:adaptive_level")
        write_levels(
            detector_root("cpu-partition", 1, detector, seed) / name.removesuffix(".json") / "levels",
            table,
            dict(bstar=bstar, curve=curve.round(4).to_dict("records"), **info),
            f"{method}_adaptive_level{tag}",
        )
        print(f"  {detector} s{seed} {method} {name}{tag}: b* {bstar}", flush=True)


# On M100 train every g1 model with one margin per method and save them for the level stage.
def fit_m100(detector, seed, method, threads):
    rows, pool = pd.read_parquet(feature_root("m100") / "pool.parquet"), pool_nodes("m100")
    tau = json.loads((model_dir("m100", detector, seed) / "training_summary.json").read_text())["thresholds"]["q0.99"]
    series = adapted_series("m100", detector, seed, method, pool)
    fits, node_groups = m100_fit_sets(pool)
    folder = feature_root("m100") / f"{detector}_s{seed}" / f"{method}_adaptive_level"
    (folder / "models").mkdir(parents=True, exist_ok=True)
    _, bstar, curve, info = fit_method("m100", rows, series, pool, tau, threads)
    for name, nodes in fits.items():
        model, _, _, _ = fit_method("m100", rows, series, nodes, tau, threads)
        (folder / "models" / f"{name}.pkl").write_bytes(pickle.dumps(model))
    (folder / "margins.json").write_text(
        json.dumps(dict(bstar=bstar, folds=node_groups, curve=curve.round(4).to_dict("records"), **info), indent=1)
    )
    print(f"  m100 {detector} s{seed} {method}: b* {bstar}", flush=True)


# Apply the saved g1 models to one rack group's records, with anchors from that group's frozen scores.
def levels_m100(group, detector, seed, method, records, threads, tag=""):
    folder = feature_root("m100") / f"{detector}_s{seed}" / f"{method}_adaptive_level"
    record = json.loads((folder / "margins.json").read_text())
    tau = json.loads((model_dir("m100", detector, seed) / "training_summary.json").read_text())["thresholds"]["q0.99"]
    streams, models = stream_dir("m100", group, detector, seed), {}
    for name in records:
        place = pd.read_parquet(feature_root("m100") / f"g{group}" / name.removesuffix(".json") / f"features{tag}.parquet")
        parts = []
        for node, part in place.groupby("node"):
            fit_name = m100_fit_name(group, name, node, record["folds"])
            models.setdefault(fit_name, pickle.loads((folder / "models" / f"{fit_name}.pkl").read_bytes()))
            anchor = target_from(LEVEL_SETTINGS["m100"], *stream_scores(streams, node), tau)[1]
            parts.append(levels(models[fit_name], part, {node: anchor}, record["bstar"], threads).assign(fit=fit_name))
        table = pd.concat(parts, ignore_index=True).assign(spec=f"{method}:adaptive_level")
        write_levels(
            detector_root("m100", group, detector, seed) / name.removesuffix(".json") / "levels",
            table,
            dict(bstar=record["bstar"]),
            f"{method}_adaptive_level{tag}",
        )
        print(f"  m100 g{group} {detector} s{seed} {method} {name}: b* {record['bstar']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="adaptive levels of shared and local adaptation")
    parser.add_argument("--stage", choices=("fit", "levels"), default="fit")
    parser.add_argument("--dataset", choices=sorted(LEVEL_SETTINGS), required=True)
    parser.add_argument("--group", type=int, default=M100_GROUP)
    parser.add_argument("--detector", choices=sorted(DETECTORS), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--methods", default=",".join(METHODS))
    parser.add_argument("--records", default="", help="comma list of placement records")
    parser.add_argument("--threads", type=int, default=16)
    args = parser.parse_args()
    records = [r for r in args.records.split(",") if r]
    for method in args.methods.split(","):
        if args.dataset == "cpu-partition":
            run_cpu(args.detector, args.seed, method, records, args.threads)
        elif args.stage == "fit":
            fit_m100(args.detector, args.seed, method, args.threads)
        else:
            levels_m100(args.group, args.detector, args.seed, method, records, args.threads)


if __name__ == "__main__":
    main()
