import argparse

import numpy as np
import pandas as pd

from evaluation.cpu_rotations import FR, MIN_WINDOWS, PERIODS, case_folder, cases_dir, curve_frame, load_run, read_dir
from evaluation.cpu_streams import common_silence, log_of, onsets_of, tau_of
from evaluation.frontier import BOOT, GRID, above, hours_of, interp, trailing

# Shared adaptation with the stuck sensor on 12, 54 or 109 nodes at once, scored on the 12 stuck placements of rotation 0. Margins match the
# alarm share of the unmodified windows to 1.0, 1.5 or 2.0 times trailing frozen, and silent fault-days count from the first fault window.
LEVELS = {"development": (("zen4.json", "FL12"), ("zen4_mix54.json", "FL54"), ("zen4_mix109.json", "FL109")),
          "test": (("zen4_test.json", "FL12"), ("zen4_test_mix109.json", "FL109"))}
INJECT, TARGETS = "stuck:0", (1.0, 1.5, 2.0)


# Scores of one stuck case on the focal nodes with its tau, None when it is missing.
def load(root, record, configuration, nodes):
    folder = case_folder(root, record, INJECT, configuration)
    run = load_run(folder, nodes)
    return None if run is None else (run, tau_of(folder))


# Scored fault windows of every node of one case under both thresholds.
def scored(run, tau, onsets, live):
    for node, (t, s, tw) in run.items():
        sel = (t >= live[0]) & (t < live[1]) & np.isfinite(tw) & (t >= onsets[node])
        ls, lt = log_of(s), log_of(np.where(np.isfinite(tw), tw, s))
        for kind, base in (("fixed", np.full(len(s), np.log(tau))), ("own_trailing", np.log(trailing(s, hours_of(t), tau, MIN_WINDOWS)))):
            yield node, kind, t, ls, lt, base, sel


# Alarm shares over the margin grid of every node of one case on both thresholds.
def curve_rows(run, tau, label, onsets, live):
    rows = [dict(spec=f"{label}:{kind}", node=node, b=GRID, detected=above((ls - base)[sel]), twin=above((lt - base)[sel]))
            for node, kind, t, ls, lt, base, sel in scored(run, tau, onsets, live)]
    return curve_frame(rows, ["b", "detected", "twin"])


# Margin of every spec where its mean unmodified-window alarm share reaches the target times that of trailing frozen at b = 0.
def bstars(curves, target):
    mean = curves.groupby(["spec", "b"])[["twin"]].mean().reset_index()
    unit = float(mean[(mean.spec == "frozen:own_trailing") & np.isclose(mean.b, 0.0)].twin.iloc[0])
    return {spec: interp(target * unit, g.twin.to_numpy(), g.b.to_numpy()) for spec, g in mean.groupby("spec")}


# Detection and silent fault-days of every replayed spec at its matched margin.
def matched_silence(runs, curves, target, onsets, live):
    margins, rows = bstars(curves, target), []
    for label, (run, tau) in runs.items():
        for node, kind, t, ls, lt, base, sel in scored(run, tau, onsets, live):
            b = margins.get(f"{label}:{kind}", np.nan)
            if np.isfinite(b) and sel.any():
                days, lost = common_silence(t, ls, lt, base + b, sel)
                rows.append(dict(target=target, spec=f"{label}:{kind}", node=node, b=b, detected=bool(((ls > base + b) & ~(lt > base + b))[sel].any()),
                                 silent_common=lost / days if days else np.nan))
    return pd.DataFrame(rows)


# Node-bootstrap mean and 95 % interval.
def mean_interval(values, rng):
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    boots = rng.choice(v, (BOOT, len(v))).mean(axis=1) if len(v) else np.full(1, np.nan)
    return float(v.mean()) if len(v) else np.nan, float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def main():
    parser = argparse.ArgumentParser(description="shared adaptation with the stuck sensor on more nodes, CPU partition")
    parser.add_argument("--detector", choices=("mlp_ae", "gru"), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--period", choices=sorted(PERIODS), default="development")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    start, end, records = PERIODS[args.period]
    live, onsets = (start, end), onsets_of(records[0])
    root = cases_dir(args.detector, args.seed)
    out = read_dir(args.detector, args.seed, args.period)
    focal, curves, runs = sorted(onsets), [], {}
    for record, label in LEVELS[args.period] + ((records[0], "frozen"),):
        loaded = load(root, record, "frozen" if label == "frozen" else "fleet", focal)
        if loaded is not None:
            curves.append(curve_rows(*loaded, label, onsets, live))
            runs[label] = loaded
    calibrated = pd.read_parquet(out / "rows_injected.parquet", filters=[("spec", "==", FR), ("record", "==", records[0]), ("family", "==", "stuck")])
    curves = pd.concat(curves + [calibrated.assign(spec="FR:level_reference")[["spec", "node", "b", "detected", "twin"]]], ignore_index=True)
    silence = pd.concat([matched_silence(runs, curves, t, onsets, live) for t in TARGETS], ignore_index=True)
    rng, table = np.random.default_rng(0), []
    for (target, spec), g in silence.groupby(["target", "spec"]):
        mean, lo, hi = mean_interval(g.silent_common, rng)
        table.append(dict(target=target, spec=spec, b=float(g.b.iloc[0]), detected=float(g.detected.mean()), silent_common=mean, lo95=lo, hi95=hi))
    pd.DataFrame(table).to_csv(out / "exposure_silence.csv", index=False)


if __name__ == "__main__":
    main()
