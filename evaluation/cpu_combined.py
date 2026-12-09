import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from evaluation.cpu_retention import WEEK_DAYS
from evaluation.cpu_rotations import PERIODS, case_folder, cases_dir, load_run, read_dir, untwinned_of
from evaluation.cpu_streams import background, common_runs, onsets_of
from evaluation.physics_screen import natural_flags, placement_flags
from runs.cpu_partition_extras import HEAT_CONFIRM

# The physics rule on its own on the 9 C ramps, scored on the windows of the frozen replay. Its background alarms are counted on the
# recordings without faults.
PHYSICS = "physics:resistance"


# Detection, silent share and longest silent run of the rule on every placement of one record and fault.
def placement_task(task):
    root, record, inject, live = task
    onsets, untwinned, flags = onsets_of(record), untwinned_of(root, record, inject), placement_flags(record, inject)
    rows = []
    for node, (t, _, tw) in (load_run(case_folder(root, record, inject, "frozen"), sorted(onsets)) or {}).items():
        sel = (t >= live[0]) & (t < live[1]) & np.isfinite(tw) & (t >= onsets[node]) & ~np.isin(t, untwinned.get(node, []))
        if node in flags and sel.any():
            alarm, twin_alarm = np.isin(t, flags[node][0]), np.isin(t, flags[node][1])
            days, lost, longest = common_runs(t, alarm.astype(float), twin_alarm.astype(float), 0.5, sel)
            rows.append(dict(record=record, family=inject, node=node, spec=PHYSICS, detected=bool((alarm & ~twin_alarm & sel).any()),
                             silent=lost / days if days else np.nan, longest=float(longest)))
    return pd.DataFrame(rows)


# Background episodes of the rule on one record's placement nodes.
def natural_task(task):
    root, record, live, period = task
    flags = natural_flags(period)
    return [background(t, np.isin(t, flags.get(node, np.array([], "datetime64[m]"))), live)
            for node, (t, _, _) in (load_run(case_folder(root, record, None, "frozen"), sorted(onsets_of(record))) or {}).items()]


def main():
    parser = argparse.ArgumentParser(description="the physics rule on the 9 C ramps, CPU partition")
    parser.add_argument("--detector", choices=("mlp_ae", "gru"), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--period", choices=sorted(PERIODS), default="development")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    start, end, records = PERIODS[args.period]
    live, root = (start, end), cases_dir(args.detector, args.seed)
    with ProcessPoolExecutor(args.workers) as ex:
        rows = pd.concat(ex.map(placement_task, [(root, r, i, live) for r in records for i in HEAT_CONFIRM], chunksize=1), ignore_index=True)
        natural = [bg for part in ex.map(natural_task, [(root, r, live, args.period) for r in records], chunksize=1) for bg in part]
    table = rows.groupby(["family", "spec"]).agg(placements=("node", "size"), detected=("detected", "mean"), silent=("silent", "mean"),
                                                 longest_median=("longest", "median"), week_silent=("longest", lambda v: float((v >= WEEK_DAYS).mean())))
    table["episodes_per_node_day"] = sum(bg["episodes"] for bg in natural) / sum(bg["node_days"] for bg in natural)
    out = read_dir(args.detector, args.seed, args.period) / "heat9" / "screened" / "combined"
    out.mkdir(parents=True, exist_ok=True)
    table.reset_index().to_csv(out / "combined_summary.csv", index=False)


if __name__ == "__main__":
    main()
