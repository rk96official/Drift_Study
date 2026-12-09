import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd

from anomaly_detectors.configurations.run_replay import FAMILIES
from anomaly_detectors.configurations.screened import Screen
from anomaly_detectors.data.datasets import CONFIGURATION_RESULTS as CASES, CPU_PARTITION, RESULTS
from evaluation.frontier import GRID, SCREENED_SCORE, above, hours_of, trailing
from preprocessing.tables import load_node, x_columns

# Development and test periods, each with its eight rotations of fault placements.
PERIODS = {"development": (np.datetime64("2026-05-01"), np.datetime64("2026-07-01"), ["zen4.json"] + [f"zen4_rot{r}.json" for r in range(1, 8)]),
           "test": (np.datetime64("2026-08-01"), np.datetime64("2026-10-01"), ["zen4_test.json"] + [f"zen4_test_rot{r}.json" for r in range(1, 8)])}
CONFIGURATIONS = ("frozen", "node_local", "node_local_clean", "rate_matched", "fleet", "fleet_clean")
LEVELS = {"frozen": ("frozen_level_reference", "level_reference"), "node_local": ("node_local_adaptive_level", "adaptive_level"),
          "fleet": ("fleet_adaptive_level", "adaptive_level")}
MIN_WINDOWS = 1000
FR = "frozen:level_reference"


def cases_dir(detector, seed):
    return CASES / "cpu-partition" / f"{detector}_s{seed}"


def read_dir(detector, seed, period=""):
    return RESULTS / "evaluation" / "cpu-partition" / f"{detector}_s{seed}" / period


# Curves over the margin grid as long rows, one row per margin.
def curve_frame(rows, cols):
    return pd.DataFrame(rows).explode(cols, ignore_index=True).astype({c: float for c in cols}) if rows else pd.DataFrame()


def case_folder(root, record, family, configuration):
    return root / record.removesuffix(".json") / (family.replace(":", "k") if family else "natural") / configuration


# Minutes per node whose unmodified window is missing.
def untwinned_of(root, record, family):
    path = case_folder(root, record, family, "frozen").parent / "twin_invalid.parquet"
    frame = pd.read_parquet(path) if family and path.exists() else pd.DataFrame(columns=["node", "timestamp"])
    return {node: g.timestamp.to_numpy().astype("datetime64[m]") for node, g in frame.groupby("node")}


# Sensor check flags of a node's original recordings over a replay span. A flagged unmodified window counts as an alarm too.
@lru_cache(maxsize=512)
def twin_screen(node, start, end):
    channels = x_columns(CPU_PARTITION)
    stamps, _, values = load_node(CPU_PARTITION, node, channels, pd.Timestamp(start).tz_convert("UTC"), pd.Timestamp(end).tz_convert("UTC"))
    screen = Screen(channels)
    screen.prepare(stamps, {node: (values, None)})
    return pd.Series(screen.rows[node], index=pd.to_datetime(stamps.astype("datetime64[m]")))


# Minutes, scores and unmodified-window scores of every node of one run, finite scores only and in time order.
def load_run(folder, nodes):
    if not (folder / "summary.json").exists():
        return None
    screened = folder.name.endswith("_screened")
    led = pd.read_parquet(folder / "ledger.parquet", columns=["node", "timestamp", "score"] + (["screened"] if screened else []),
                          filters=[("node", "in", list(nodes))])
    if screened:
        led["score"] = led.score.astype(np.float64).where(~led.screened, SCREENED_SCORE)
    twin = pd.read_parquet(folder / "twin.parquet", filters=[("node", "in", list(nodes))]) if (folder / "twin.parquet").exists() else None
    out = {}
    for node in nodes:
        g = led[led.node == node].sort_values("timestamp")
        g = g[np.isfinite(g.score)]
        t, s = g.timestamp.to_numpy().astype("datetime64[m]"), g.score.to_numpy(np.float64)
        tw = twin[twin.node == node].set_index("timestamp").twin_score.reindex(pd.to_datetime(t)).to_numpy() if twin is not None else None
        if screened and tw is not None:
            summary = json.loads((folder / "summary.json").read_text())
            flagged = twin_screen(node, summary["seed_start"], summary["horizon"]).reindex(pd.to_datetime(t), fill_value=False).to_numpy(bool)
            tw = np.where(flagged & np.isfinite(tw), SCREENED_SCORE, tw)
        out[node] = (t, s, tw)
    return out


# Hourly log levels of a record's level tables keyed by spec, node and family.
def record_levels(root, record):
    out = {}
    for file, kind in LEVELS.values():
        path = root / record.removesuffix(".json") / "levels" / f"{file}.parquet"
        if path.exists():
            lev = pd.read_parquet(path)
            out.update({k: g.set_index("hour").log_tau for k, g in lev.groupby(["spec", "node", "family"])})
    return out


# Alarm shares over the margin grid of every configuration, node and threshold rule on one rotation and family, with and without the fault.
def family_task(task):
    root, record, inject, tau, live = task
    family = inject.split(":")[0]
    rec = json.loads((CPU_PARTITION.prep / "placements" / record).read_text())
    nodes = sorted(p["node"] for p in rec["placements"])
    untwinned = untwinned_of(root, record, inject)
    levels, natural_record = record_levels(root, record), "zen4_test.json" if record.startswith("zen4_test") else "zen4.json"
    inj, nat = [], []
    for m in CONFIGURATIONS:
        base = m.removesuffix("_clean")
        run = load_run(case_folder(root, record, inject, m), nodes)
        natural = load_run(case_folder(root, natural_record if base == "fleet" else record, None, base), nodes)
        if run is None or natural is None:
            continue
        for node in nodes:
            t, s, tw = run[node]
            tn, n, _ = natural[node]
            in_live, in_live_n = (t >= live[0]) & (t < live[1]), (tn >= live[0]) & (tn < live[1])
            clean = in_live & ~np.isin(t, untwinned.get(node, []))
            tw = np.where(np.isfinite(tw), tw, s)
            ls, lt, ln = (np.log(np.maximum(x, 1e-12)) for x in (s, tw, n))
            h, hn = hours_of(t), hours_of(tn)
            own, own_n = np.log(trailing(s, h, tau, MIN_WINDOWS)), np.log(trailing(n, hn, tau, MIN_WINDOWS))
            bases = {"fixed": (np.full(len(t), np.log(tau)), np.full(len(tn), np.log(tau))), "own_trailing": (own, own_n)}
            if base in LEVELS:
                spec = f"{base}:{LEVELS[base][1]}"
                lv, lvn = levels[spec, node, family].reindex(h).to_numpy(), levels[spec, node, "natural"].reindex(hn).to_numpy()
                if base != "frozen":
                    lv, lvn = np.where(np.isfinite(lv), lv, own), np.where(np.isfinite(lvn), lvn, own_n)
                bases[LEVELS[base][1]] = (lv, lvn)
            for rule, (b, bn) in bases.items():
                spec = f"{m}:{rule}"
                nat.append(dict(record=record, node=node, spec=spec, b=GRID, natural=above((ln - bn)[in_live_n])))
                inj.append(dict(record=record, family=family, node=node, spec=spec, b=GRID, n=int(clean.sum()), detected=above((ls - b)[clean]),
                                twin=above((lt - b)[clean])))
    return curve_frame(inj, ["b", "detected", "twin"]), curve_frame(nat, ["b", "natural"])


def main():
    parser = argparse.ArgumentParser(description="alarm-share rows of the CPU partition rotations")
    parser.add_argument("--detector", choices=("mlp_ae", "gru"), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--period", choices=sorted(PERIODS), default="development")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    start, end, records = PERIODS[args.period]
    root = cases_dir(args.detector, args.seed)
    tau = float(json.loads((case_folder(root, records[0], None, "frozen") / "summary.json").read_text())["tau"])
    with ProcessPoolExecutor(args.workers) as ex:
        parts = list(ex.map(family_task, [(root, r, f, tau, (start, end)) for r in records for f in FAMILIES], chunksize=1))
    inj = pd.concat([p[0] for p in parts if len(p[0])], ignore_index=True)
    nat = pd.concat([p[1] for p in parts if len(p[1])], ignore_index=True).groupby(["record", "node", "spec", "b"]).natural.mean().reset_index()
    out = read_dir(args.detector, args.seed, args.period)
    out.mkdir(parents=True, exist_ok=True)
    inj.to_parquet(out / "rows_injected.parquet", index=False)
    nat.to_parquet(out / "rows_natural.parquet", index=False)


if __name__ == "__main__":
    main()
