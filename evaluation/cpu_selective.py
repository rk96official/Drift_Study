import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from anomaly_detectors.configurations.run_replay import FAMILIES, TUNED
from evaluation.cpu_rotations import PERIODS, case_folder, cases_dir, curve_frame, load_run, read_dir, untwinned_of
from evaluation.cpu_streams import onsets_of
from evaluation.frontier import GRID, REFERENCE, above, hours_of, interp, trailing

# CANDI and M2N2 use the detector as backbone, Le et al. and MemStream their own detectors. The development read picks each method's setting
# with the best gain whose burden stays within 2.
BACKBONE = ("candi", "m2n2_swat", "m2n2_smd14", "m2n2_smd21")
METHOD_SETS = {
    "published": dict(backbone=BACKBONE, own={"le": ("le", "le_frozen", "le_unrestricted")}, fleet_wide=("le", "le_unrestricted"), tuned=()),
    "tuned": dict(backbone=tuple(n for n in TUNED if n.startswith(("candi_", "m2n2_"))), own={"le": ("le", "le_frozen", "le_unrestricted"),
                  "memstream": ("memstream_ordered", "memstream_frozen", "memstream_unrestricted_ordered")},
                  fleet_wide=("le", "le_unrestricted", "memstream_ordered", "memstream_unrestricted_ordered"), tuned=("candi", "m2n2")),
}
CAL_GRID, TARGET, LIMIT, MIN_WINDOWS = np.round(np.arange(0.0, 3.0001, 0.05), 2), 1.5, 2.0, 1000


# Alarm shares over the margin grid of one configuration, record and fault on both thresholds, with the share of windows each node learned
# from.
def method_task(task):
    root, records, record, configuration, inject, live, fleet_wide = task
    onsets = onsets_of(record)
    source = records[0] if inject is None and configuration in fleet_wide else record
    folder = case_folder(root, source, inject, configuration)
    run = load_run(folder, sorted(onsets))
    if run is None:
        return pd.DataFrame(), pd.DataFrame()
    tau = float(json.loads((folder / "summary.json").read_text())["tau"])
    admitted = pd.read_parquet(folder / "ledger.parquet", columns=["node", "timestamp", "admitted"], filters=[("node", "in", sorted(onsets))])
    untwinned = untwinned_of(root, record, inject)
    curves, adm = [], []
    for node, (t, s, tw) in run.items():
        in_live, ls = (t >= live[0]) & (t < live[1]), np.log(np.maximum(s, 1e-12))
        bases = {"fixed": np.full(len(s), np.log(tau)), "own_trailing": np.log(trailing(s, hours_of(t), tau, MIN_WINDOWS))}
        a = admitted[admitted.node == node]
        a_live = a[(a.timestamp >= live[0]) & (a.timestamp < live[1])]
        if inject is None:
            curves += [dict(record=record, node=node, spec=f"{configuration}:{k}", b=GRID, natural=above((ls - base)[in_live])) for k, base in bases.items()]
            adm.append(dict(record=record, node=node, configuration=configuration, natural_admitted=float(a_live.admitted.mean())))
            continue
        valid = np.isfinite(tw)
        clean = in_live & ~np.isin(t, untwinned.get(node, []))
        lt = np.log(np.maximum(np.where(valid, tw, s), 1e-12))
        curves += [dict(record=record, family=inject.split(":")[0], node=node, spec=f"{configuration}:{k}", b=GRID, n=int(clean.sum()),
                        detected=above((ls - base)[clean]), twin=above((lt - base)[clean])) for k, base in bases.items()]
        adm.append(dict(record=record, node=node, configuration=configuration, family=inject.split(":")[0],
                        fault_admitted=float(a_live[a_live.timestamp.to_numpy().astype("datetime64[m]") >= onsets[node]].admitted.mean())))
    return curve_frame(curves, ["b", "natural"] if inject is None else ["b", "detected", "twin"]), pd.DataFrame(adm)


# Background alarm rate of a spec at margin b on the development pool, the placement nodes outside rotation 0.
def pool_rate(nat, spec, b, pool):
    sub = nat[(nat.spec == spec) & nat.node.isin(pool)]
    return float(sub.groupby("b").natural.mean().pipe(lambda c: interp(b, c.index, c.values)))


# Development operating points and the chosen setting of each method, written once and read back by the test period.
def operating_points(inj, nat, pool, path, period, methods):
    if period == "test":
        return json.loads(path.read_text())
    unit = pool_rate(nat, REFERENCE, 0.0, pool)
    margins = {}
    for method in ("frozen", *methods["backbone"]):
        ok = [m for m in CAL_GRID if pool_rate(nat, f"{method}:fixed", m, pool) <= TARGET * unit]
        margins[method] = float(min(ok)) if ok else float(CAL_GRID[-1])
    own = {}
    for method, arms in methods["own"].items():
        frozen_unit = pool_rate(nat, f"{arms[1]}:own_trailing", 0.0, pool)
        curves = {arm: nat[(nat.spec == f"{arm}:own_trailing") & nat.node.isin(pool)].groupby("b").natural.mean() for arm in arms}
        own[method] = {arm: interp(TARGET * frozen_unit, c.values, c.index) for arm, c in curves.items() if len(c)}
    table = point_table(inj, nat, backbone_points(margins, methods["backbone"]))
    primary = {"candi": "candi:calibrated"} | {m: best_point(table, f"{m}_") for m in ("m2n2", *methods["tuned"])}
    record = dict(unit=unit, margins=margins, own_trailing_b=own, primary=primary, pool_nodes=len(pool))
    path.write_text(json.dumps(record, indent=1, default=float))
    return record


# The point of a method with the best gain whose burden stays within the limit, else its lowest burden.
def best_point(table, prefix):
    rows = table[table.point.str.startswith(prefix)]
    ok = rows[rows.burden <= LIMIT]
    return ok.sort_values("gain", ascending=False).point.iloc[0] if len(ok) else rows.sort_values(["burden", "gain"], ascending=[True, False]).point.iloc[0]


# Name, curve spec and margin of every point of the frozen backbone and each method.
def backbone_points(margins, backbone):
    out = []
    for method in ("frozen", *backbone):
        last = "own_trailing" if method == "frozen" else "recalibrated"
        out += [(f"{method}:fixed", f"{method}:fixed", 0.0), (f"{method}:calibrated", f"{method}:fixed", margins[method]),
                (f"{method}:{last}", f"{method}:own_trailing", 0.0)]
    return out


# D, gain and burden of every point over all placement nodes.
def point_table(inj, nat, points):
    unit = float(nat[(nat.spec == REFERENCE) & np.isclose(nat.b, 0.0)].natural.mean())
    admit = inj[(inj.spec == REFERENCE) & np.isclose(inj.b, 0.0)].assign(attr=lambda f: f.detected - f.twin).attr.mean()
    rows = []
    for name, spec, b in points:
        sub, natural = inj[inj.spec == spec], nat[nat.spec == spec]
        if len(sub):
            attr = interp(b, *sub.groupby("b").apply(lambda g: (g.detected - g.twin).mean()).pipe(lambda c: (c.index, c.values)))
            burden = interp(b, *natural.groupby("b").natural.mean().pipe(lambda c: (c.index, c.values))) / unit
            rows.append(dict(point=name, margin=b, attr=100 * attr, gain=100 * (attr - admit), burden=burden))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="alarm-share rows of the published methods on the CPU partition")
    parser.add_argument("--detector", choices=("mlp_ae", "gru"), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--period", choices=sorted(PERIODS), default="development")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--methods", choices=sorted(METHOD_SETS), default="published")
    args = parser.parse_args()
    start, end, records = PERIODS[args.period]
    root = cases_dir(args.detector, args.seed)
    base_out = read_dir(args.detector, args.seed)
    sub = "" if args.methods == "published" else args.methods
    out, points_path, methods = (base_out / args.period / sub, base_out / "development" / sub / "selective_points.json",
                                 dict(METHOD_SETS[args.methods]))
    out.mkdir(parents=True, exist_ok=True)
    # The test period reads the settings chosen on development data. Seeds 1-4 ran only the settings chosen for seed 0.
    if methods["tuned"] and (args.period == "test" or args.seed):
        source = points_path if args.period == "test" else read_dir(args.detector, 0, "development") / sub / "selective_points.json"
        chosen = json.loads(source.read_text())["primary"]
        methods["backbone"] = tuple(dict.fromkeys(p.split(":")[0] for m, p in chosen.items() if m in methods["tuned"]))
    own = methods["own"] if args.detector == "mlp_ae" and args.seed == 0 else {}
    configurations = ["frozen", *methods["backbone"]] + [a for arms in own.values() for a in arms]
    tasks = [(root, records, r, c, f, (start, end), methods["fleet_wide"]) for r in records for c in configurations for f in (None, *FAMILIES)]
    with ProcessPoolExecutor(args.workers) as ex:
        parts = list(ex.map(method_task, tasks, chunksize=1))
    inj = pd.concat([p[0] for p in parts if len(p[0]) and "detected" in p[0]], ignore_index=True)
    nat = pd.concat([p[0] for p in parts if len(p[0]) and "natural" in p[0]], ignore_index=True)
    adm = pd.concat([p[1] for p in parts if len(p[1])], ignore_index=True)
    for name, frame in (("selective_rows_injected", inj), ("selective_rows_natural", nat), ("selective_admission", adm)):
        frame.to_parquet(out / f"{name}.parquet", index=False)
    operating_points(inj, nat, sorted(set(nat.node) - set(onsets_of(records[0]))), points_path, args.period, methods)


if __name__ == "__main__":
    main()
