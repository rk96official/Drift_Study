import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from anomaly_detectors.configurations.periodic.monthly import EXTRA_ARMS
from evaluation.cpu_monthly import ARMS, NATURAL_SOURCE, load_case as monthly_case
from evaluation.cpu_rotations import FR, MIN_WINDOWS, PERIODS, case_folder, cases_dir, load_run, read_dir, untwinned_of
from evaluation.cpu_selective import BACKBONE, METHOD_SETS
from evaluation.cpu_streams import (DECLARED_RULES, DETECT_MIN, FR_MARGIN, INJECT_SETS, SCREENED_RULES, alarm_base, background, base_name, common_runs,
                                    initial_attr, label_of, levels_of, log_of, natural_record, onsets_of, tag_of, tau_of)
from evaluation.frontier import GRID, REFERENCE, frontier, hours_of, matched_b, paired_nodes, trailing, two_stage

# Silent fault-days at margins that bring each spec's background alarms to 1.0, 1.5 or 2.0 times trailing frozen. They count from the first
# fault window, so a fault never detected is silent on every day. A placement is visible when calibrated frozen reaches D of at least 0.05 in
# its first two weeks.
TARGETS, EP_GRID = (1.0, 1.5, 2.0), GRID[::2]
WEEK_DAYS = 7
MONTHLY = tuple(f"monthly_{a}" for a in ARMS + EXTRA_ARMS)
ARM_PAIRS = tuple((f"monthly_blind:{k}", f"monthly_{b}:{k}") for b in ("oracle", "oracle_pert", "triggered") for k in ("fixed", "own_trailing"))


# Minutes, scores, unmodified-window scores and log bases without margin of every node of one method on a record, None when the run is
# missing. tag picks the level tables of a record that only has them for one fault set.
def streams(root, record, method, inject, tau, backbone=BACKBONE, tag=None):
    nodes, family = sorted(onsets_of(record)), (inject.split(":")[0] if inject else "natural")
    if method in MONTHLY:
        arm = method.removeprefix("monthly_")
        run = monthly_case(case_folder(root, record, inject, f"monthly_{arm if inject else NATURAL_SOURCE.get(arm, arm)}"), nodes)
        return None if run is None else {n: (t, s, tw, {f"{method}:{k}": v for k, v in b.items()}) for n, (t, s, tw, b) in run.items()}
    if method in backbone:
        folder = case_folder(root, record, inject, method)
        run = load_run(folder, nodes)
        if run is None:
            return None
        own = tau_of(folder)
        return {n: (t, s, tw, {f"{method}:fixed": np.full(len(s), np.log(own)), f"{method}:own_trailing": np.log(trailing(s, hours_of(t), own, MIN_WINDOWS))})
                for n, (t, s, tw) in run.items()}
    source = method.removesuffix("_clean") if inject is None else method
    run = load_run(case_folder(root, natural_record(record, source) if inject is None else record, inject, source), nodes)
    if run is None:
        return None
    tag = tag if tag is not None else (tag_of(inject) if inject else "")
    levels, base_m, rules = levels_of(root, record, family, tag), base_name(method), {**DECLARED_RULES, **SCREENED_RULES}[method]
    return {n: (t, s, tw, {f"{method}:{rule}": alarm_base(rule, s, t, levels.get((base_m, n, family)), tau, margin=0.0) for rule in rules})
            for n, (t, s, tw) in run.items()}


def episode_task(task):
    return episode_bstar(*task)


# Smallest margin of every spec whose background episodes per node-day stay within the target times trailing frozen. Clean variants share
# the run.
def episode_bstar(root, record, methods, tau, live, backbone, tag=None):
    curves = {}
    for method in [m for m in methods if not m.endswith("_clean")]:
        run = streams(root, record, method, None, tau, backbone, tag)
        for node, (t, s, _, bases) in (run or {}).items():
            ls = log_of(s)
            for spec, base in bases.items():
                for b in EP_GRID:
                    bg = background(t, ls > base + b, live)
                    curves.setdefault((spec, round(float(b), 2)), []).append(bg["episodes"] / max(bg["node_days"], 1e-9))
    mean = {k: float(np.mean(v)) for k, v in curves.items()}
    mean.update({(s.replace(":", "_clean:", 1), b): v for (s, b), v in list(mean.items()) if s.split(":")[0] in ("node_local", "fleet")})
    unit, rows = mean.get((REFERENCE, 0.0), np.nan), []
    for target in TARGETS:
        for spec in sorted({k[0] for k in mean}):
            ok = [b for (sp, b), v in mean.items() if sp == spec and v <= target * unit]
            rows.append(dict(record=record, target=target, spec=spec, b=min(ok) if ok else np.nan, match="episodes", unit=unit))
    return pd.DataFrame(rows)


# Margins matched on alarm windows, from each record's own frontier.
def window_bstar(inj, nat, records):
    rows = []
    for record in records:
        overall = frontier(inj[inj.record == record], nat[nat.record == record])
        for target in TARGETS:
            rows += [dict(record=record, target=target, spec=s, b=b, match="windows") for s, b in matched_b(overall, target).items() if np.isfinite(b)]
    return pd.DataFrame(rows)


# Placement rows of one record and fault at every matched margin, with the visibility of each placement under calibrated frozen.
def placement_task(task):
    root, record, inject, methods, bstar, tau, live, backbone = task
    onsets, untwinned, rows, visible = onsets_of(record), untwinned_of(root, record, inject), [], {}
    for method in methods:
        for node, (t, s, tw, bases) in (streams(root, record, method, inject, tau, backbone) or {}).items():
            if tw is None:
                continue
            valid = np.isfinite(tw)
            ls, lt = log_of(s), log_of(np.where(valid, tw, s))
            in_live = (t >= live[0]) & (t < live[1]) & ~np.isin(t, untwinned.get(node, []))
            if method == "frozen":
                visible[node] = initial_attr(t, ls, lt, bases[FR] + FR_MARGIN, in_live, onsets[node]) >= DETECT_MIN
            sel = in_live & valid & (t >= onsets[node])
            if not sel.any():
                continue
            for spec, base in bases.items():
                for m in bstar[bstar.spec == spec].itertuples():
                    days, lost, longest = common_runs(t, ls, lt, base + m.b, sel)
                    rows.append(dict(record=record, family=label_of(inject), node=node, spec=spec, match=m.match, target=m.target, b=m.b,
                                     common_days=days, common_lost=lost, common_longest=longest, silent_common=lost / days if days else np.nan,
                                     detected=bool(((ls > base + m.b) & ~(lt > base + m.b))[sel].any())))
    frame = pd.DataFrame(rows)
    return frame.assign(visible=frame.node.map(visible).fillna(False).astype(bool)) if len(frame) else frame


# Detection, silent share and the longest silent runs of one spec's placements.
def spec_stats(k):
    v = k.common_longest.to_numpy(float)
    return dict(placements=len(k), detected=float(k.detected.mean()), silent_common=float(k.silent_common.mean()), longest_median=float(np.median(v)),
                week_silent=float((v >= WEEK_DAYS).mean()))


# Silent shares of every spec per matching rule, target and subset, with paired differences from calibrated frozen and between monthly arms.
def summaries(rows, records, rng):
    out, rotation = [], {r: i for i, r in enumerate(records)}
    for (match, target), g in rows.groupby(["match", "target"]):
        for subset, h in (("visible", g[g.visible]), ("all", g)):
            node = h.groupby(["spec", "record", "node"]).silent_common.mean().reset_index()
            wide = node.pivot_table(index=["record", "node"], columns="spec", values="silent_common").reset_index().set_index("node")
            wide["rotation"] = wide.record.map(rotation)
            pairs = [(s, FR) for s in sorted(h.spec.unique()) if s != FR] + list(ARM_PAIRS)
            for a, b in pairs:
                k = h[h.spec == a]
                if not len(k):
                    continue
                row = dict(match=match, target=target, subset=subset, spec=a, versus=b, **spec_stats(k))
                if a in wide and b in wide:
                    stats = {**paired_nodes(wide, a, b, rng), **two_stage(wide, a, b, rng)}
                    row.update({f"vs_{c}": stats[c] for c in ("nodes", "mean", "lo95", "hi95", "lo95_2stage", "hi95_2stage")})
                out.append(row)
            if (h.spec == FR).any():
                out.append(dict(match=match, target=target, subset=subset, spec=FR, versus="", **spec_stats(h[h.spec == FR])))
    return pd.DataFrame(out)


# Saved alarm-share rows of the rotations, monthly retraining and CANDI and M2N2.
def saved_curves(folder, selective_folder, backbone):
    inj, nat = [pd.read_parquet(folder / "rows_injected.parquet")], [pd.read_parquet(folder / "rows_natural.parquet")]
    for name, keep in (("monthly", lambda s: s.str.startswith("monthly_")), ("selective", lambda s: s.str.split(":").str[0].isin(backbone))):
        source = selective_folder if name == "selective" else folder
        if (source / f"{name}_rows_injected.parquet").exists():
            i, n = pd.read_parquet(source / f"{name}_rows_injected.parquet"), pd.read_parquet(source / f"{name}_rows_natural.parquet")
            inj.append(i[keep(i.spec)])
            nat.append(n[keep(n.spec)])
    return pd.concat(inj, ignore_index=True), pd.concat(nat, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description="silent fault-days at matched burden on the CPU partition")
    parser.add_argument("--detector", choices=("mlp_ae", "gru"), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--period", choices=sorted(PERIODS), default="development")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--injects", choices=sorted(INJECT_SETS), required=True)
    parser.add_argument("--methods", choices=sorted(METHOD_SETS), default="published", help="tuned reads the settings chosen on development data")
    parser.add_argument("--screened", action="store_true", help="add the configurations behind the sensor check")
    parser.add_argument("--extras", action="store_true", help="add drift-triggered retraining")
    parser.add_argument("--subdir", default="", help="extra folder under the output, for a rerun beside a saved read")
    args = parser.parse_args()
    start, end, records = PERIODS[args.period]
    live, root = (start, end), cases_dir(args.detector, args.seed)
    folder, tuned = read_dir(args.detector, args.seed, args.period), args.methods == "tuned"
    out = folder / args.injects / ("tuned" if tuned else "") / ("screened" if args.screened else "") / ("extras" if args.extras else "") / args.subdir
    backbone = BACKBONE
    if tuned:
        points = json.loads((folder.parent / "development" / "tuned" / "selective_points.json").read_text())
        backbone = tuple(dict.fromkeys(p.split(":")[0] for p in points["primary"].values()))
    tau = tau_of(case_folder(root, records[0], None, "frozen"))
    inj, nat = saved_curves(folder, folder / ("tuned" if tuned else ""), backbone)
    present = {s.split(":")[0] for s in inj.spec.unique()}
    extras = ["monthly_triggered"] if args.extras and (case_folder(root, records[0], None, "monthly_triggered") / "summary.json").exists() else []
    methods = list(dict.fromkeys(list(DECLARED_RULES) + (list(SCREENED_RULES) if args.screened else []) + [m for m in MONTHLY + backbone if m in present]
                                 + extras))
    with ProcessPoolExecutor(args.workers) as ex:
        episodes_matched = ex.map(episode_task, [(root, r, methods, tau, live, backbone) for r in records], chunksize=1)
        bstar = pd.concat([window_bstar(inj, nat, records), *episodes_matched], ignore_index=True)
        tasks = [(root, r, f, methods, bstar[bstar.record == r], tau, live, backbone) for r in records for f in INJECT_SETS[args.injects]]
        rows = pd.concat([f for f in ex.map(placement_task, tasks, chunksize=1) if len(f)], ignore_index=True)
    rng = np.random.default_rng(0)
    # The pooled and stuck-only summaries are no longer written, but they draw first so the per-family intervals keep their bootstrap draws.
    summaries(rows, records, rng), summaries(rows[rows.family == "stuck"], records, rng)
    by_family = pd.concat([summaries(g, records, rng).assign(family=f) for f, g in rows.groupby("family")], ignore_index=True)
    out.mkdir(parents=True, exist_ok=True)
    rows.to_parquet(out / "retention_rows.parquet", index=False)
    by_family.to_csv(out / "retention_by_family.csv", index=False)


if __name__ == "__main__":
    main()
