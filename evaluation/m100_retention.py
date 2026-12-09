import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from evaluation.frontier import GRID
from evaluation.m100_common import FR, FR_MARGIN, OWN, PRIMARY, cell_of, out_dir, paired_stats, test_cells
from evaluation.m100_rows import config_streams, log_pair, scored_mask, untwinned
from evaluation.m100_tuned import labels_for, tuned_labels
from runs.m100 import HEAT

# Silent fault-days of the 9 C heat ramps on the M100 test cells. Each configuration's background alarm episodes per node-day are matched to 1.5 times
# trailing frozen, and each placement is scored at that margin. Differences from calibrated frozen are paired.
RETENTION = (FR, OWN, "fleet:adaptive_level", "node_local:adaptive_level", "rate_matched:fixed", "candi:calibrated", "m2n2:primary", "monthly_blind:calibrated",
             "monthly_oracle_pert:calibrated", "node_local_clean:adaptive_level")
SCREENED_LABELS = {"frozen_screened:level_reference": ("frozen_screened:level_reference", FR_MARGIN),
                   "node_local_screened:adaptive_level": ("node_local_screened:adaptive_level", 0.0), "fleet_screened:adaptive_level": ("fleet_screened:adaptive_level", 0.0)}
EP_GRID = GRID[::2]
READ = "retention_heat9_extras_crossed"


# Alarm episodes of a node's alarm times, alarms at most gap minutes apart forming one episode.
def episode_count(times, gap=30):
    return int(1 + (np.diff(np.sort(times)) > np.timedelta64(gap, "m")).sum()) if len(times) else 0


# Share of fault-days after the first scored day without a fault-attributable alarm, and the number of those days.
def silent_share(t, attr, sel):
    if not sel.any():
        return np.nan, 0
    days = t[sel].astype("datetime64[D]")
    after = days > days[0]
    uniq = np.unique(days[after])
    if not len(uniq):
        return np.nan, 0
    hit = np.isin(uniq, np.unique(days[after][attr[sel][after]]))
    return float((~hit).mean()), int(len(uniq))


# Alarm episodes per node-day of natural streams at every margin, mean over nodes.
def episode_curve(streams, live):
    rows = []
    for t, s, _, base in streams.values():
        inside = (t >= live[0]) & (t < live[1])
        if inside.any():
            d, tt = (np.log(np.maximum(s, 1e-12)) - base)[inside], t[inside]
            rows.append([episode_count(tt[np.nan_to_num(d, nan=-np.inf) > b]) / (inside.sum() / 96.0) for b in EP_GRID])
    return pd.Series(np.mean(rows, axis=0) if rows else np.full(len(EP_GRID), np.nan), index=EP_GRID)


# Smallest margin from which the episode curve stays at or below the goal.
def stays_below(curve, goal):
    above = np.flatnonzero(~(curve.to_numpy() <= goal))
    start = above[-1] + 1 if len(above) else 0
    return float(curve.index[start]) if start < len(curve) else np.nan


# Retention rows of one test cell.
def cell_task(task):
    detector, seed, group, name, record, labels = task
    cell = cell_of(group, name, record, detector, seed)
    cache = {}

    def streams(inject, curve):
        configuration, kind = curve.split(":")
        if (inject, configuration) not in cache:
            cache[inject, configuration] = config_streams(cell, inject, configuration) or {}
        return cache[inject, configuration].get(kind, {})

    curves = {label: labels[label][0] for label in labels if label in RETENTION or label in SCREENED_LABELS or label.endswith("_tuned:primary")}
    episodes = {c: episode_curve(streams(None, c), cell.live) for c in set(curves.values()) | {OWN}}
    unit = float(episodes[OWN].iloc[int(np.argmin(np.abs(EP_GRID)))])
    margins = {c: stays_below(episodes[c], PRIMARY * unit) for c in curves.values()}
    rows = []
    for inject in HEAT:
        family, bad = inject.split(":")[0], untwinned(cell, inject)
        for label, curve in curves.items():
            b = margins[curve]
            if not np.isfinite(b):
                continue
            for node, (t, s, tw, base) in streams(inject, curve).items():
                if tw is not None:
                    ls, lt = log_pair(s, tw)
                    sel, attr = scored_mask(cell, node, t, bad), (ls > base + b) & ~(lt > base + b)
                    share, days = silent_share(t, attr, sel)
                    rows.append(dict(group=group, cell=name, family=family, node=node, spec=label, b=b, detected=bool(attr[sel].any()), silent_common=share,
                                     fault_days=days))
    return pd.DataFrame(rows)


# Silent share per family and configuration, with the paired difference from calibrated frozen.
def summaries(rows):
    out, key = [], ["group", "cell", "family", "node"]
    for family, part in rows.groupby("family"):
        ref = part[part.spec == FR].set_index(key).silent_common
        for spec, s in part.groupby("spec"):
            d = (s.set_index(key).silent_common - ref).dropna().rename("v").reset_index().assign(unit=lambda f: f.cell)
            stats = paired_stats(d, "v") if spec != FR and len(d) else dict(mean=np.nan, lo95_node=np.nan, hi95_node=np.nan)
            out.append(dict(family=family, spec=spec, placements=len(s), detected=int(s.detected.sum()), silent_common=float(s.silent_common.mean()),
                            vs_FR=stats["mean"], vs_FR_lo95_node=stats["lo95_node"], vs_FR_hi95_node=stats["hi95_node"]))
    return pd.DataFrame(out)


def main():
    parser = argparse.ArgumentParser(description="M100 silent fault-days of the 9 C heat ramps at matched alarm levels")
    parser.add_argument("--detector", choices=("mlp_ae", "gru"), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    out = out_dir(args.detector, args.seed, READ)
    labels = labels_for(args.detector, args.seed) | tuned_labels(args.detector, args.seed) | SCREENED_LABELS
    with ProcessPoolExecutor(args.workers) as ex:
        parts = [p for p in ex.map(cell_task, [(args.detector, args.seed, g, n, r, labels) for g, n, r in test_cells()], chunksize=1) if len(p)]
    rows = pd.concat(parts, ignore_index=True)
    rows.to_parquet(out / "rows.parquet", index=False)
    summaries(rows).to_csv(out / "summary.csv", index=False)


if __name__ == "__main__":
    main()
