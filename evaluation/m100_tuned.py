import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from anomaly_detectors.configurations.run_replay import TUNED
from evaluation.frontier import GRID, above, interp, node_gains
from evaluation.m100_common import (CONTINUOUS, DEVELOPMENT_CELL, DEVELOPMENT_RECORD, FR, FR_MARGIN, OWN, case_folder, cell_of, cell_rows, k2, label_rows,
                                    out_dir, test_cells)
from evaluation.m100_rows import SELECTIVE, config_streams, monthly_streams, read_case, stream_bases, write_rows
from preprocessing.m100.build import DEVELOPMENT_GROUP, group_root

# Operating points chosen on development data. The labels step calibrates CANDI, the frozen control and the monthly arms to at most 1.5 times the
# trailing frozen alarm rate on the development pool and picks the best of nine M2N2 points. The tuned step picks the best CANDI and M2N2 settings of the grid.
CAL_GRID, ADMIT_LIMIT, M2N2_LIMIT, POOL_SHARDS = np.round(np.arange(0.0, 3.0001, 0.05), 2), 1.5, 2.0, 8
M2N2 = ("m2n2_swat", "m2n2_smd14", "m2n2_smd21")
CALIBRATED = ("candi", "frozen", "monthly_blind", "monthly_filtered", "monthly_oracle", "monthly_oracle_pert")
FIXED_LABELS = {"frozen:fixed": ("frozen:fixed", 0.0), OWN: (OWN, 0.0), FR: (FR, FR_MARGIN), "fleet:fixed": ("fleet:fixed", 0.0),
                "rate_matched:fixed": ("rate_matched:fixed", 0.0),
                **{f"{m}:adaptive_level": (f"{m}:adaptive_level", 0.0) for m in ("fleet", "node_local", "fleet_clean", "node_local_clean")}}
GRID_NAMES = tuple(n for n in TUNED if n.startswith(("candi_", "m2n2_")))
METHODS, SUFFIX = ("candi", "m2n2"), "__tuned"


# Development pool nodes, the group 1 nodes outside the development placements.
def pool_nodes(cell):
    master = sorted(p.stem for p in (group_root(DEVELOPMENT_GROUP) / "master" / "m100").glob("*.parquet"))
    return [n for n in master if n not in cell.onsets]


# Natural alarm curves of the fixed and trailing kinds over the development window.
def curves(streams, prefix, live):
    rows = []
    for kind in ("fixed", "own_trailing"):
        for node, (t, s, _, base) in ((streams or {}).get(kind) or {}).items():
            inside = (t >= live[0]) & (t < live[1])
            if inside.any():
                rows.append(dict(node=node, spec=f"{prefix}:{kind}", b=GRID, natural=above((np.log(np.maximum(s, 1e-12)) - base)[inside])))
    return rows


# Pool curves of one source, the frozen continuous replay, a monthly arm's chain or the eight pool shards of a published method.
def pool_task(task):
    detector, seed, source = task
    cell = cell_of(DEVELOPMENT_GROUP, DEVELOPMENT_CELL, DEVELOPMENT_RECORD, detector, seed)
    pool = pool_nodes(cell)
    if source == "frozen":
        return curves(config_streams(cell, None, "frozen", nodes=pool, record=CONTINUOUS), "frozen", cell.live)
    if source.startswith("monthly_"):
        return curves(monthly_streams(cell, None, source, pool, DEVELOPMENT_RECORD), source, cell.live)
    rows = []
    for k in range(POOL_SHARDS):
        found = read_case(case_folder(cell.root, DEVELOPMENT_RECORD, None, f"{source}_pool{k}"), pool)
        if found is None:
            continue
        streams = {"fixed": {}, "own_trailing": {}}
        for node, (t, s, _) in found[0].items():
            bases = stream_bases(("fixed", "own_trailing"), t, s, found[1], None)
            streams["fixed"][node], streams["own_trailing"][node] = (t, s, None, bases["fixed"]), (t, s, None, bases["own_trailing"])
        rows += curves(streams, source, cell.live)
    return rows


# Mean pool alarm rate per spec and margin, with the trailing frozen rate at margin 0 as the unit.
def pool_rates(detector, seed, sources, workers):
    with ProcessPoolExecutor(max(1, min(workers, len(sources)))) as ex:
        parts = list(ex.map(pool_task, [(detector, seed, s) for s in sources], chunksize=1))
    rows = [r for p in parts for r in p]
    frame = pd.DataFrame(rows).explode(["b", "natural"], ignore_index=True).astype({"b": float, "natural": float}) if rows else pd.DataFrame(columns=["node", "spec", "b", "natural"])
    natural = frame.groupby(["spec", "b"]).natural.mean()
    specs = set(natural.index.get_level_values(0))
    if OWN not in specs:
        raise SystemExit("development pool frozen curves missing (continuous frozen replay)")
    unit = float(interp(0.0, natural.loc[OWN].index, natural.loc[OWN].to_numpy()))
    return lambda spec, b: float(interp(b, natural.loc[spec].index, natural.loc[spec].to_numpy()) / unit) if spec in specs else np.nan, specs


# Smallest margin whose pool alarm rate stays within the admit limit.
def calibrated(ratio, spec):
    ok = [b for b in CAL_GRID if ratio(spec, b) <= ADMIT_LIMIT]
    return float(min(ok)) if ok else float(CAL_GRID[-1])


# Development cell gain of every candidate point, in rows already written for the cell.
def development_gains(detector, seed, points):
    inj = k2(cell_rows(detector, seed, DEVELOPMENT_GROUP, DEVELOPMENT_CELL, "injected"))
    nat = cell_rows(detector, seed, DEVELOPMENT_GROUP, DEVELOPMENT_CELL, "natural")
    li, _ = label_rows(inj, nat, points)
    return node_gains(li[li.spec.isin(set(points) | {OWN})], {k: b for k, (_, b) in points.items()}).mean()


# Labels of the published settings as label, curve spec and margin, written to parity/labels.json.
def write_labels(detector, seed, workers):
    sources = ["frozen", *SELECTIVE, *[f"monthly_{a}" for a in ("blind", "filtered", "oracle", "oracle_pert")]]
    ratio, specs = pool_rates(detector, seed, sources, workers)
    labels = dict(FIXED_LABELS)
    for method in CALIBRATED + M2N2:
        if f"{method}:fixed" in specs:
            labels[f"{method}:calibrated"] = (f"{method}:fixed", calibrated(ratio, f"{method}:fixed"))
    nine = {f"{m}:{kind}": spec for m in M2N2 for kind, spec in (("fixed", (f"{m}:fixed", 0.0)), ("calibrated", labels.get(f"{m}:calibrated")),
                                                                    ("own_trailing", (f"{m}:own_trailing", 0.0))) if spec and spec[0] in specs}
    if nine:
        gains = development_gains(detector, seed, nine)
        table = {k: dict(gain=float(gains.get(k, np.nan)), burden=ratio(c, b)) for k, (c, b) in nine.items()}
        allowed = [k for k in nine if table[k]["burden"] <= M2N2_LIMIT and np.isfinite(table[k]["gain"])]
        labels["m2n2:primary"] = nine[max(allowed, key=lambda k: table[k]["gain"]) if allowed else min(nine, key=lambda k: table[k]["burden"])]
    labels = {k: [c, b] for k, (c, b) in labels.items() if not k.startswith(M2N2)}
    (out_dir(detector, seed, "parity") / "labels.json").write_text(json.dumps(dict(labels=labels), indent=1, default=float))


def labels_for(detector, seed):
    path = out_dir(detector, seed, "parity") / "labels.json"
    return {k: (c, float(b)) for k, (c, b) in json.loads(path.read_text())["labels"].items()}


def points_path(detector, seed):
    return out_dir(detector, seed, "tuned") / "tuned_points.json"


# Tuned labels chosen on the development cell, empty before the development step.
def tuned_labels(detector, seed):
    path = points_path(detector, seed)
    return {k: (c, float(b)) for k, (c, b) in json.loads(path.read_text())["labels"].items()} if path.exists() else {}


def primary_configurations(detector, seed):
    return sorted({curve.split(":")[0] for curve, _ in tuned_labels(detector, seed).values()})


# Each method's setting with the best development gain among points whose pool alarm rate is at most twice trailing frozen.
def select(detector, seed, workers):
    ratio, specs = pool_rates(detector, seed, ["frozen", *GRID_NAMES], workers)
    candidates = {}
    for name in GRID_NAMES:
        if f"{name}:fixed" in specs:
            candidates |= {f"{name}:fixed": (f"{name}:fixed", 0.0), f"{name}:calibrated": (f"{name}:fixed", calibrated(ratio, f"{name}:fixed")),
                           f"{name}:own_trailing": (f"{name}:own_trailing", 0.0)}
    gains = development_gains(detector, seed, candidates)
    table = pd.DataFrame([dict(point=k, method=k.split("_")[0], curve=c, b=b, gain=100 * float(gains.get(k, np.nan)), burden=ratio(c, b))
                          for k, (c, b) in candidates.items()])
    labels, chosen = {}, {}
    for method in METHODS:
        rows_m = table[table.method == method]
        if not len(rows_m):
            continue
        ok = rows_m[(rows_m.burden <= M2N2_LIMIT) & np.isfinite(rows_m.gain)]
        best = ok.sort_values("gain", ascending=False).iloc[0] if len(ok) else rows_m.sort_values(["burden", "gain"], ascending=[True, False]).iloc[0]
        labels[f"{method}_tuned:primary"], chosen[method] = (best.curve, float(best.b)), best.point
    return labels, chosen


def main():
    parser = argparse.ArgumentParser(description="M100 operating points chosen on development data, and the rows of the tuned CANDI and M2N2 settings")
    parser.add_argument("--detector", choices=("mlp_ae", "gru"), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--step", choices=("labels", "development", "test"), required=True,
                        help="labels of the published settings, the tuned choice on development data, or the tuned rows of the test cells")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if args.step == "labels":
        write_labels(args.detector, args.seed, args.workers)
        return
    if args.step == "development":
        write_rows(args.detector, args.seed, [(DEVELOPMENT_GROUP, DEVELOPMENT_CELL, DEVELOPMENT_RECORD)], GRID_NAMES, args.workers, SUFFIX)
        labels, chosen = select(args.detector, args.seed, args.workers)
        points_path(args.detector, args.seed).write_text(json.dumps(dict(chosen=chosen, labels=labels), indent=1))
        return
    configs = primary_configurations(args.detector, args.seed)
    if not configs:
        raise SystemExit(f"{points_path(args.detector, args.seed)} missing, run the development step first")
    write_rows(args.detector, args.seed, test_cells(), configs, args.workers, SUFFIX)


if __name__ == "__main__":
    main()
