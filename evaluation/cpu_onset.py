import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from evaluation.cpu_retention import episode_bstar, streams
from evaluation.cpu_rotations import case_folder, cases_dir, read_dir, untwinned_of
from evaluation.cpu_selective import BACKBONE
from evaluation.cpu_streams import DAY, DETECT_MIN, HOUR, log_of, lost_days, onsets_of, tau_of
from runs.cpu_partition_extras import HEAT_CONFIRM, HEAT_TAG
from runs.cpu_partition_onset import LATE

# Faults that start late, so the monthly refit falls inside them. Per placement and spec this keeps the early, silent and refit shares of the
# fault-attributable alarms, and the daily share of every placement at 1.5 times trailing frozen.
METHODS = ("frozen", "node_local", "node_local_clean", "node_local_screened", "monthly_blind", "monthly_oracle_pert")
EARLY_DAYS, LAST_DAYS = 14, 7
# Self-masked monthly retraining drops windows within 60 min of its own trailing alarms. --masked adds it and writes onset_masked/.
MASKED = "monthly_filtered"
METRICS = ("early", "silent", "longest", "pre_refit", "post_refit", "refit_drop")


# Metrics of one placement from its fault-attributable alarms on the scored fault windows.
def placement_summary(tf, af, onset, refit):
    age = (tf - onset) / DAY
    days, lost, longest = lost_days(tf, af, tf[0])
    last = np.unique(tf.astype("datetime64[D]"))[-LAST_DAYS:]
    share = lambda m: float(af[m].mean()) if m.any() else np.nan
    early = share(age < EARLY_DAYS)
    pre, post = share((tf >= refit - 7 * DAY) & (tf < refit)), share((tf >= refit) & (tf < refit + 7 * DAY))
    return dict(detected=bool(af.any()), first_attr_h=float((tf[af][0] - onset) / HOUR) if af.any() else np.nan, early=early,
                silent=lost / days if days else np.nan, longest=float(longest), pre_refit=pre, post_refit=post, refit_drop=pre - post,
                seen_then_lost=bool(early >= DETECT_MIN and not np.isin(last, np.unique(tf[af].astype("datetime64[D]"))).any()))


# Placement rows of one record and fault at every matched margin, and the daily fault-attributable share at 1.5, day 0 being the onset day.
def placement_task(task):
    root, record, inject, methods, bstar, tau, live_span, refit = task
    onsets, untwinned, rows, daily = onsets_of(record), untwinned_of(root, record, inject), [], []
    for method in methods:
        for node, (t, s, tw, bases) in (streams(root, record, method, inject, tau, BACKBONE, HEAT_TAG) or {}).items():
            if tw is None:
                continue
            valid, onset = np.isfinite(tw), onsets[node]
            ls, lt = log_of(s), log_of(np.where(valid, tw, s))
            live = (t >= live_span[0]) & (t < live_span[1]) & ~np.isin(t, untwinned.get(node, []))
            fault = live & valid & (t >= onset)
            if not fault.any():
                continue
            for spec, base in bases.items():
                for m in bstar[bstar.spec == spec].itertuples():
                    attr = (ls > base + m.b) & ~(lt > base + m.b) & fault
                    rows.append(dict(record=record, family=inject, node=node, spec=spec, target=m.target, b=m.b,
                                     **placement_summary(t[fault], attr[fault], onset, refit)))
                    if np.isclose(m.target, 1.5):
                        day = np.floor((t[live] - onset) / DAY).astype(int)
                        frame = pd.DataFrame(dict(day=day, attr=np.where(fault, attr, np.nan)[live])).groupby("day").attr.mean().reset_index()
                        daily.append(frame.assign(record=record, family=inject, node=node, spec=spec))
    return pd.DataFrame(rows), pd.concat(daily, ignore_index=True) if daily else pd.DataFrame()


def bstar_task(task):
    root, record, methods, tau, live_span = task
    return episode_bstar(root, record, methods, tau, live_span, BACKBONE, HEAT_TAG)


# Placements seen early, seen then lost and never detected, with the mean of every metric per fault, target and spec.
def outcomes(rows):
    agg = rows.groupby(["family", "target", "spec"]).agg(placements=("node", "size"), seen_early=("early", lambda v: int((v >= DETECT_MIN).sum())),
                                                         seen_then_lost=("seen_then_lost", "sum"), never_detected=("detected", lambda v: int((~v).sum())),
                                                         longest_median=("longest", "median"), first_attr_h_median=("first_attr_h", "median"),
                                                         **{m: (m, "mean") for m in METRICS})
    return agg.reset_index()


def main():
    parser = argparse.ArgumentParser(description="late-onset faults on the CPU partition")
    parser.add_argument("--detector", choices=("mlp_ae", "gru"), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--period", choices=sorted(LATE), default="development")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--masked", action="store_true", help="add self-masked monthly retraining, into onset_masked/")
    args = parser.parse_args()
    root = cases_dir(args.detector, args.seed)
    out = read_dir(args.detector, args.seed, args.period) / ("onset_masked" if args.masked else "onset")
    methods, plan = METHODS + ((MASKED,) if args.masked else ()), LATE[args.period]
    records, refit, live_span = plan["records"], np.datetime64(f"{plan['refit']}T00:00"), tuple(np.datetime64(d) for d in plan["live"])
    tau = tau_of(case_folder(root, "zen4.json", None, "frozen"))
    with ProcessPoolExecutor(args.workers) as ex:
        bstar = pd.concat(ex.map(bstar_task, [(root, r, methods, tau, live_span) for r in records], chunksize=1), ignore_index=True)
        bstar = bstar[bstar.match == "episodes"]
        tasks = [(root, r, f, methods, bstar[bstar.record == r], tau, live_span, refit) for r in records for f in HEAT_CONFIRM]
        parts = list(ex.map(placement_task, tasks, chunksize=1))
    out.mkdir(parents=True, exist_ok=True)
    pd.concat([p[1] for p in parts if len(p[1])], ignore_index=True).to_parquet(out / "onset_daily.parquet", index=False)
    outcomes(pd.concat([p[0] for p in parts if len(p[0])], ignore_index=True)).to_csv(out / "onset_outcomes.csv", index=False)


if __name__ == "__main__":
    main()
