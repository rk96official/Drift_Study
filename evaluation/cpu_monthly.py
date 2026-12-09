import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from anomaly_detectors.configurations.run_replay import FAMILIES
from evaluation.cpu_rotations import FR, PERIODS, case_folder, cases_dir, curve_frame, read_dir
from evaluation.cpu_streams import FL, onsets_of
from evaluation.frontier import GRID, REFERENCE, above, hours_of, trailing

# Monthly retraining arms, each scored at the fixed q0.99 threshold of its current model and at its own trailing threshold. The trailing
# threshold of a model starts from its scores on the week before it was deployed.
ARMS = ("blind", "filtered", "oracle", "oracle_pert")
NATURAL_SOURCE = {"oracle_pert": "blind"}
MIN_WINDOWS = 1000


# Minutes, scores, unmodified-window scores and both log thresholds of every node of one monthly case, None when it is missing.
def load_case(folder, nodes):
    if not (folder / "summary.json").exists():
        return None
    taus = {s["deployment"]: s["tau_fixed"] for s in json.loads((folder / "summary.json").read_text())["segments"]}
    columns, filters = ["node", "timestamp", "score", "deployment"], [("node", "in", list(nodes))]
    led, calib = (pd.read_parquet(folder / f"{name}.parquet", columns=columns, filters=filters) for name in ("ledger", "calib"))
    twin = pd.read_parquet(folder / "twin.parquet", filters=[("node", "in", list(nodes))]) if (folder / "twin.parquet").exists() else None
    out = {}
    for node in nodes:
        g = led[(led.node == node) & np.isfinite(led.score)].sort_values("timestamp")
        t, s = g.timestamp.to_numpy().astype("datetime64[m]"), g.score.to_numpy(np.float64)
        fixed, trail = np.empty(len(s)), np.empty(len(s))
        for deployment, tau in taus.items():
            seg = (g.deployment == deployment).to_numpy()
            c = calib[(calib.node == node) & (calib.deployment == deployment) & np.isfinite(calib.score)].sort_values("timestamp")
            hist_t, hist_s = np.r_[c.timestamp.to_numpy().astype("datetime64[m]"), t[seg]], np.r_[c.score.to_numpy(np.float64), s[seg]]
            fixed[seg] = np.log(tau)
            trail[seg] = np.log(trailing(hist_s, hours_of(hist_t), tau, MIN_WINDOWS))[len(c):]
        tw = twin[twin.node == node].set_index("timestamp").twin_score.reindex(pd.to_datetime(t)).to_numpy(np.float64) if twin is not None else None
        out[node] = (t, s, tw, {"fixed": fixed, "own_trailing": trail})
    return out


# Alarm shares over the margin grid of one arm, record and fault (None for the run without faults), per node and threshold.
def arm_task(task):
    root, record, arm, inject, live = task
    onsets = onsets_of(record)
    name = arm if inject else NATURAL_SOURCE.get(arm, arm)
    run = load_case(case_folder(root, record, inject, f"monthly_{name}"), sorted(onsets))
    if run is None:
        return pd.DataFrame(), pd.DataFrame()
    inj, nat = [], []
    for node, (t, s, tw, bases) in run.items():
        in_live, ls = (t >= live[0]) & (t < live[1]), np.log(np.maximum(s, 1e-12))
        if inject is None:
            nat += [dict(record=record, node=node, spec=f"monthly_{arm}:{k}", b=GRID, natural=above((ls - base)[in_live])) for k, base in bases.items()]
            continue
        valid = np.isfinite(tw)
        clean, lt = in_live & valid, np.log(np.maximum(np.where(valid, tw, s), 1e-12))
        inj += [dict(record=record, family=inject.split(":")[0], node=node, spec=f"monthly_{arm}:{k}", b=GRID, n=int(clean.sum()),
                     detected=above((ls - base)[clean]), twin=above((lt - base)[clean])) for k, base in bases.items()]
    return curve_frame(inj, ["b", "detected", "twin"]), curve_frame(nat, ["b", "natural"])


def main():
    parser = argparse.ArgumentParser(description="alarm-share rows of monthly retraining on the CPU partition")
    parser.add_argument("--detector", choices=("mlp_ae", "gru"), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--period", choices=sorted(PERIODS), default="development")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    start, end, records = PERIODS[args.period]
    root = cases_dir(args.detector, args.seed)
    out = read_dir(args.detector, args.seed, args.period)
    main_inj, main_nat = pd.read_parquet(out / "rows_injected.parquet"), pd.read_parquet(out / "rows_natural.parquet")
    keep = {REFERENCE, FR, FL}
    tasks = [(root, r, arm, f, (start, end)) for r in records for arm in ARMS for f in (None, *FAMILIES)]
    with ProcessPoolExecutor(args.workers) as ex:
        parts = list(ex.map(arm_task, tasks, chunksize=1))
    inj = pd.concat([p[0] for p in parts if len(p[0])] + [main_inj[main_inj.spec.isin(keep)]], ignore_index=True)
    nat = pd.concat([p[1] for p in parts if len(p[1])] + [main_nat[main_nat.spec.isin(keep)]], ignore_index=True)
    inj.to_parquet(out / "monthly_rows_injected.parquet", index=False)
    nat.to_parquet(out / "monthly_rows_natural.parquet", index=False)


if __name__ == "__main__":
    main()
