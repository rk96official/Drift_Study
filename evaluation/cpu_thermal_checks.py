import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from anomaly_detectors.data.datasets import RESULTS
from evaluation.cpu_retention import streams
from evaluation.cpu_rotations import FR, PERIODS, case_folder, cases_dir, read_dir, untwinned_of
from evaluation.cpu_selective import BACKBONE
from evaluation.cpu_streams import background, log_of, lost_days, onsets_of, tau_of
from evaluation.frontier import REFERENCE, record_interval, two_stage

# Two checks of calibrated frozen against Local under the 7-day 9 C ramp, at the margins the screened retention read matched to 1.5 times
# trailing frozen.
#   after_detection  the longest silent stretch and silent share over the days after both configurations first raised a fault-attributable alarm
#   achieved_rates   the background episodes per node-day both reach at those margins on the unmodified test runs
INJECT, FAMILY, TARGET = "heat7d:9", "heat7dk9", 1.5
LOCAL = "node_local_screened:adaptive_level"
SPECS = {FR: "frozen", LOCAL: "local"}
METHODS = ("frozen", "node_local_screened")
DAY = np.timedelta64(1, "D")
OUT = RESULTS / "evaluation" / "cpu-partition"


def saved_read(detector, period, name):
    t = pd.read_parquet(read_dir(detector, 0, period) / "heat9" / "screened" / "extras" / "runs" / f"{name}.parquet")
    keep = (t.match == "episodes") & np.isclose(t.target, TARGET) & t.spec.isin(list(SPECS))
    return t[keep & (t.family == FAMILY)] if "family" in t else t[keep]


# Scored days of every placement of one record, flagging the days with a fault-attributable alarm, on the same windows as the saved read.
def record_days(task):
    detector, period, record, margins = task
    start, end, records = PERIODS[period]
    root = cases_dir(detector, 0)
    tau = tau_of(case_folder(root, records[0], None, "frozen"))
    onsets, untwinned, out = onsets_of(record), untwinned_of(root, record, INJECT), []
    for method in METHODS:
        for node, (t, s, tw, bases) in (streams(root, record, method, INJECT, tau, BACKBONE) or {}).items():
            if tw is None:
                continue
            valid = np.isfinite(tw)
            ls, lt = log_of(s), log_of(np.where(valid, tw, s))
            sel = (t >= start) & (t < end) & ~np.isin(t, untwinned.get(node, [])) & valid & (t >= onsets[node])
            for spec in [k for k in bases if k in SPECS and (record, node, k) in margins]:
                if not sel.any():
                    continue
                level = bases[spec] + margins[(record, node, spec)]
                attr = ((ls > level) & ~(lt > level))[sel]
                days = t[sel].astype("datetime64[D]")
                unique = np.unique(days)
                out.append(dict(record=record, node=node, spec=spec, days=unique, hit=np.isin(unique, days[attr]), check=lost_days(t[sel], attr, t[sel][0]),
                                detected=bool(attr.any())))
    return out


# Length of the silent run ending on every day, where a gap in scored days starts a new run.
def silent_runs(days, hit):
    runs, run, previous = [], 0, None
    for day, h in zip(days, hit):
        if h:
            run = 0
        else:
            run = run + 1 if previous is not None and day - previous == DAY and run > 0 else 1
        runs.append(run)
        previous = day
    return np.array(runs, int)


# Longest silent run and silent share of both configurations over the scored days they share after the later first alarm.
def follow_up(frozen, local):
    start = max(frozen["days"][np.argmax(frozen["hit"])], local["days"][np.argmax(local["hit"])])
    shared = np.intersect1d(frozen["days"][frozen["days"] > start], local["days"][local["days"] > start])
    row = dict(follow_up_days=len(shared))
    for name, item in (("frozen", frozen), ("local", local)):
        hit = np.isin(shared, item["days"][item["hit"]])
        runs = silent_runs(shared, hit)
        row[f"{name}_longest"] = int(runs.max()) if len(runs) else 0
        row[f"{name}_silent"] = float((~hit).mean()) if len(shared) else np.nan
    return row


def quartiles(values):
    v = np.asarray(values, float)
    return dict(median=float(np.median(v)), q25=float(np.quantile(v, 0.25)), q75=float(np.quantile(v, 0.75)))


# Follow-up rows of every placement both configurations detected, after checking the rebuilt days against the saved read.
def after_detection_cell(detector, period, ex):
    saved = saved_read(detector, period, "retention_rows")
    margins = {(r.record, r.node, r.spec): r.b for r in saved.itertuples()}
    records = PERIODS[period][2]
    by_key = {(i["record"], i["node"], i["spec"]): i for part in ex.map(record_days, [(detector, period, r, margins) for r in records], chunksize=1)
              for i in part}
    keyed = saved.set_index(["record", "node", "spec"])
    mismatched = [k for k, i in by_key.items() if i["check"] != tuple(int(x) for x in keyed.loc[k, ["common_days", "common_lost", "common_longest"]])
                  or i["detected"] != bool(keyed.loc[k, "detected"])]
    if mismatched or len(by_key) != len(saved):
        raise RuntimeError(f"{detector} {period}: {len(mismatched)} placements differ from the saved read, {len(by_key)} rebuilt of {len(saved)}")
    pairs = sorted((r, n) for r, n in {(k[0], k[1]) for k in by_key} if by_key[(r, n, FR)]["detected"] and by_key[(r, n, LOCAL)]["detected"])
    rows = pd.DataFrame([dict(record=r, node=n, **follow_up(by_key[(r, n, FR)], by_key[(r, n, LOCAL)])) for r, n in pairs])
    return rows.assign(detector=detector, period=period, rotation=rows.record.map(records.index))


# Quartiles of each configuration and the paired Local minus calibrated frozen difference, mean and median, with two-stage intervals.
# The longest run comes first so its intervals keep their bootstrap draws.
def after_detection_summary(rows, rng):
    out = []
    for (detector, period), g in rows.groupby(["detector", "period"]):
        follow = g[g.follow_up_days > 0]
        row = dict(detector=detector, period=period, both_detected=len(g), zero_follow_up=int((g.follow_up_days == 0).sum()),
                   **{f"follow_up_{k}": v for k, v in quartiles(g.follow_up_days).items()})
        for measure in ("longest", "silent"):
            for name in ("frozen", "local"):
                row.update({f"{name}_{measure}_{k}": v for k, v in quartiles(follow[f"{name}_{measure}"]).items()})
            wide = follow[[f"frozen_{measure}", f"local_{measure}", "rotation", "record"]].reset_index(drop=True)
            mean = two_stage(wide.rename(columns={f"local_{measure}": "a", f"frozen_{measure}": "b"}), "a", "b", rng)
            diff = (wide[f"local_{measure}"] - wide[f"frozen_{measure}"]).rename("difference").to_frame().assign(record=wide.record)
            median, lo, hi = record_interval(diff, "difference", np.median, rng)
            row.update({f"{measure}_mean_difference": float(diff.difference.mean()), f"{measure}_mean_lo95": mean["lo95_2stage"],
                        f"{measure}_mean_hi95": mean["hi95_2stage"], f"{measure}_median_difference": median, f"{measure}_median_lo95": lo,
                        f"{measure}_median_hi95": hi})
        out.append(row)
    return pd.DataFrame(out)


# Mean over the nodes of one record of the episodes per node-day of each spec at its margin, and of trailing frozen without margin.
def record_rates(task):
    detector, record, margins = task
    start, end, records = PERIODS["test"]
    root = cases_dir(detector, 0)
    tau = tau_of(case_folder(root, records[0], None, "frozen"))
    wanted, rates = {**margins, REFERENCE: 0.0}, {}
    for method in METHODS:
        for t, s, _, bases in (streams(root, record, method, None, tau, BACKBONE) or {}).values():
            for spec, b in wanted.items():
                if spec in bases:
                    bg = background(t, log_of(s) > bases[spec] + b, (start, end))
                    rates.setdefault(spec, []).append(bg["episodes"] / max(bg["node_days"], 1e-9))
    return {spec: (float(np.mean(v)), len(v)) for spec, v in rates.items()}


# Achieved rate of both configurations per test rotation, after checking trailing frozen against the saved unit.
def achieved_rates_cell(detector, ex):
    saved, records = saved_read(detector, "test", "retention_bstar"), PERIODS["test"][2]
    tasks = [(detector, r, dict(zip(g.spec, g.b))) for r, g in saved.groupby("record")]
    rows = []
    for (_, record, margins), rates in zip(tasks, ex.map(record_rates, tasks, chunksize=1)):
        unit = float(saved[saved.record == record].unit.iloc[0])
        if not np.isclose(rates[REFERENCE][0], unit):
            raise RuntimeError(f"{detector} {record}: trailing frozen {rates[REFERENCE][0]} differs from the saved {unit}")
        row = dict(detector=detector, rotation=records.index(record), record=record, trailing_frozen=unit, target=TARGET * unit)
        for spec, name in SPECS.items():
            achieved, nodes = rates[spec]
            row.update({f"{name}_offset": margins[spec], f"{name}_rate": achieved, f"{name}_pct_of_target": 100 * achieved / (TARGET * unit),
                        f"{name}_nodes": nodes})
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description="checks of calibrated frozen against Local under the 7-day 9 C ramp")
    parser.add_argument("--part", choices=("after_detection", "achieved_rates"), required=True)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as ex:
        if args.part == "after_detection":
            rows = pd.concat([after_detection_cell(d, p, ex) for d in ("mlp_ae", "gru") for p in ("test", "development")], ignore_index=True)
            tables = {"follow_up": rows, "summary": after_detection_summary(rows, np.random.default_rng(0))}
        else:
            rows = pd.DataFrame([row for d in ("mlp_ae", "gru") for row in achieved_rates_cell(d, ex)]).sort_values(["detector", "rotation"])
            rows["local_minus_frozen"] = rows.local_rate - rows.frozen_rate
            columns = ["target", "frozen_rate", "local_rate", "frozen_pct_of_target", "local_pct_of_target", "local_minus_frozen"]
            tables = {"rotations": rows, "summary": rows.groupby("detector")[columns].mean().reset_index()}
    folder = OUT / args.part
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(folder / f"{name}.csv", index=False)
    print(tables["summary"].round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
