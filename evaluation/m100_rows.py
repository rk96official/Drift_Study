import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd

from anomaly_detectors.configurations.run_replay import FAMILIES
from anomaly_detectors.configurations.screened import Screen
from anomaly_detectors.data.datasets import RESULTS, group_dataset
from evaluation.frontier import GRID, SCREENED_SCORE, above, hours_of, trailing
from evaluation.m100_common import GROUP_IDS, MIN_WINDOWS, all_cells, case_folder, cell_of, load_record
from preprocessing.tables import load_node, x_columns

# Rows hold, per cell, stream, node and threshold kind, the alarm fractions over the margin grid. Injected rows count the scored windows after onset and
# their unmodified windows, natural rows the live window. Monthly arms read their natural scores from the event chains.
HARNESS = ("frozen", "node_local", "node_local_clean", "rate_matched", "fleet", "fleet_clean")
SELECTIVE = ("candi", "m2n2_swat", "m2n2_smd14", "m2n2_smd21")
MONTHLY = ("monthly_blind", "monthly_filtered", "monthly_oracle", "monthly_oracle_pert")
LEVEL_FILES = {"frozen": ("frozen_level_reference", "level_reference"), "fleet": ("fleet_adaptive_level", "adaptive_level"),
               "node_local": ("node_local_adaptive_level", "adaptive_level")}
CHAIN_ARM = {"blind": "blind", "filtered": "filtered", "oracle": "oracle", "oracle_pert": "blind"}
# Level tables of the heat ramps carry a tag.
TAGS = {"heat7d:9": "_heat9", "heat28d:9": "_heat9"}
LEVEL_CACHE = {}


def base_of(configuration):
    return configuration.removesuffix("_clean").removesuffix("_screened")


def kinds_of(configuration):
    base = base_of(configuration)
    if configuration in HARNESS or configuration.endswith("_screened"):
        return ("fixed", "own_trailing") + ((LEVEL_FILES[base][1],) if base in LEVEL_FILES else ())
    return ("fixed", "own_trailing")


# Sensor check flags of a node's original recordings over a replay span. A flagged unmodified window counts as an alarm too.
@lru_cache(maxsize=512)
def twin_screen(group, node, start, end):
    dataset = group_dataset("m100", group)
    channels = x_columns(dataset)
    stamps, _, values = load_node(dataset, node, channels, pd.Timestamp(start).tz_convert("UTC"), pd.Timestamp(end).tz_convert("UTC"))
    screen = Screen(channels, dataset="m100")
    screen.prepare(stamps, {node: (values, None)})
    return pd.Series(screen.rows[node], index=pd.to_datetime(stamps.astype("datetime64[m]")))


# Finite scores in time order per node with their unmodified-window scores, and the case threshold tau. None when the case is missing.
def read_case(folder, nodes):
    if not (folder / "summary.json").exists():
        return None
    summary, screened = json.loads((folder / "summary.json").read_text()), folder.name.endswith("_screened")
    tau = float(summary["tau"])
    led = pd.read_parquet(folder / "ledger.parquet", columns=["node", "timestamp", "score"] + (["screened"] if screened else []), filters=[("node", "in", list(nodes))])
    if screened:
        led["score"] = led.score.astype(np.float64).where(~led.screened, SCREENED_SCORE)
    twin = pd.read_parquet(folder / "twin.parquet", filters=[("node", "in", list(nodes))]) if (folder / "twin.parquet").exists() else None
    out = {}
    for node, g in led.groupby("node"):
        g = g[np.isfinite(g.score)].sort_values("timestamp")
        t = g.timestamp.to_numpy().astype("datetime64[m]")
        tw = None
        if twin is not None:
            mine = twin[twin.node == node].drop_duplicates("timestamp").set_index("timestamp").twin_score
            tw = mine.reindex(pd.to_datetime(t)).to_numpy(np.float64)
            if screened:
                flagged = twin_screen(int(folder.parents[3].name[1:]), node, summary["seed_start"], summary["horizon"]).reindex(pd.to_datetime(t), fill_value=False)
                tw = np.where(flagged.to_numpy(bool) & np.isfinite(tw), SCREENED_SCORE, tw)
        out[node] = (t, g.score.to_numpy(np.float64), tw)
    return out, tau


# Hourly log levels per node of a configuration's level table for one stream, None when the table is absent.
def level_table(root, record, configuration, inject):
    base = base_of(configuration)
    if base not in LEVEL_FILES:
        return None
    path = root / record.removesuffix(".json") / "levels" / f"{LEVEL_FILES[base][0]}{TAGS.get(inject, '')}.parquet"
    family = inject.split(":")[0] if inject else "natural"
    key = (str(path), family)
    if key not in LEVEL_CACHE:
        if not path.exists():
            return None
        lev = pd.read_parquet(path, columns=["node", "family", "hour", "log_tau"], filters=[("family", "==", family)])
        LEVEL_CACHE[key] = {n: g.drop_duplicates("hour").set_index("hour").log_tau for n, g in lev.groupby("node")}
    return LEVEL_CACHE[key]


# Log thresholds of one stream for each kind. A missing level means no alarm under calibrated frozen and the trailing threshold under adaptive levels.
def stream_bases(kinds, t, s, tau, level):
    hours = hours_of(t)
    own = np.log(trailing(s, hours, tau, MIN_WINDOWS)) if len(t) else np.zeros(0)
    lv = level.reindex(hours).to_numpy(np.float64) if level is not None else np.full(len(t), np.nan)
    out = {}
    for kind in kinds:
        if kind == "fixed":
            out[kind] = np.full(len(t), np.log(tau))
        elif kind == "own_trailing":
            out[kind] = own
        elif kind == "level_reference":
            out[kind] = np.where(np.isfinite(lv), lv, np.inf)
        else:
            out[kind] = np.where(np.isfinite(lv), lv, own)
    return out


# Streams of one configuration as kind, node and (minutes, scores, unmodified scores, log threshold). Clean variants use their base's natural run.
def config_streams(cell, inject, configuration, nodes=None, record=None):
    nodes, record = list(nodes or cell.nodes), record or cell.record
    if configuration in MONTHLY:
        return monthly_streams(cell, inject, configuration, nodes, record)
    found = read_case(case_folder(cell.root, record, inject, configuration if inject else configuration.removesuffix("_clean")), nodes)
    if found is None:
        return None
    kinds, level = kinds_of(configuration), level_table(cell.root, record, configuration, inject)
    out = {k: {} for k in kinds}
    for node, (t, s, tw) in found[0].items():
        bases = stream_bases(kinds, t, s, found[1], level.get(node) if level is not None else None)
        for kind in kinds:
            out[kind][node] = (t, s, tw, bases[kind])
    return out


# Monthly arm streams. Injected scores come from the case, natural scores from the event chain over the record's two deployments.
def monthly_streams(cell, inject, configuration, nodes, record):
    rec = cell.rec if record == cell.record else load_record(cell.group, record)
    deployments = (rec["deployment"], rec["following"])
    if inject:
        folder = case_folder(cell.root, record, inject, configuration)
        if not (folder / "summary.json").exists():
            return None
        live = pd.read_parquet(folder / "ledger.parquet", columns=["node", "timestamp", "score", "deployment"], filters=[("node", "in", nodes)]).assign(calib=False)
        calib = pd.read_parquet(folder / "calib.parquet", columns=["node", "timestamp", "score", "deployment"], filters=[("node", "in", nodes)]).assign(calib=True)
        rows, twin = pd.concat([live, calib], ignore_index=True), pd.read_parquet(folder / "twin.parquet", filters=[("node", "in", nodes)])
    else:
        folder = cell.root / "events" / "natural" / CHAIN_ARM[configuration.removeprefix("monthly_")]
        if not (folder / "summary.json").exists():
            return None
        rows = pd.read_parquet(folder / "ledger.parquet", columns=["node", "timestamp", "score", "calib", "deployment"],
                               filters=[("node", "in", nodes), ("deployment", "in", list(deployments))])
        twin = None
    taus = {s["deployment"]: float(s["tau_fixed"]) for s in json.loads((folder / "summary.json").read_text())["segments"] if s["deployment"] in deployments}
    out = {"fixed": {}, "own_trailing": {}}
    for node, g in rows.groupby("node"):
        parts = []
        for deployment, tau in taus.items():
            seg = g[(g.deployment == deployment) & np.isfinite(g.score)].sort_values("timestamp")
            t, s, c = seg.timestamp.to_numpy().astype("datetime64[m]"), seg.score.to_numpy(np.float64), seg.calib.to_numpy(bool)
            if not len(t):
                continue
            trail = np.log(trailing(s, hours_of(t), tau, MIN_WINDOWS))
            parts.append((t[~c], s[~c], np.full((~c).sum(), np.log(tau)), trail[~c]))
        if not parts:
            continue
        t, s, fixed, trail = (np.concatenate([p[i] for p in parts]) for i in range(4))
        order = np.argsort(t, kind="stable")
        t, s, fixed, trail = t[order], s[order], fixed[order], trail[order]
        tw = None
        if twin is not None:
            tw = twin[twin.node == node].drop_duplicates("timestamp").set_index("timestamp").twin_score.reindex(pd.to_datetime(t)).to_numpy(np.float64)
        out["fixed"][node], out["own_trailing"][node] = (t, s, tw, fixed), (t, s, tw, trail)
    return out if out["fixed"] else None


# Windows of a stream without an unmodified window, per node.
def untwinned(cell, inject):
    path = case_folder(cell.root, cell.record, inject, "frozen").parent / "twin_invalid.parquet"
    frame = pd.read_parquet(path) if inject and path.exists() else pd.DataFrame(columns=["node", "timestamp"])
    return {n: np.unique(g.timestamp.to_numpy().astype("datetime64[m]")) for n, g in frame.groupby("node")}


# Scored windows of a placement, live, from the node's onset and with an unmodified window.
def scored_mask(cell, node, t, bad):
    inside = (t >= cell.live[0]) & (t < cell.live[1]) & (t >= cell.onsets[node])
    miss = bad.get(node)
    return inside & ~np.isin(t, miss) if miss is not None and len(miss) else inside


# Log scores and log unmodified scores, a missing unmodified score replaced by the window's own score.
def log_pair(s, tw):
    ls = np.log(np.maximum(s, 1e-12))
    return ls, (np.log(np.maximum(np.where(np.isfinite(tw), tw, s), 1e-12)) if tw is not None else ls)


def rows_root(detector, seed):
    return RESULTS / "evaluation" / "m100" / f"{detector}_s{seed}" / "rows"


def stem(group, cell, inject):
    return f"g{group}_{cell}__{inject.replace(':', 'k') if inject else 'natural'}"


# Curves over the grid as long rows, one row per margin.
def explode(rows, cols):
    return pd.DataFrame(rows).explode(cols, ignore_index=True).astype({c: float for c in cols}) if rows else pd.DataFrame()


def injected_rows(cell, inject, configs):
    bad, family = untwinned(cell, inject), inject.split(":")[0]
    curves = []
    for configuration in configs:
        for kind, per_node in (config_streams(cell, inject, configuration) or {}).items():
            for node, (t, s, tw, base) in per_node.items():
                sel = scored_mask(cell, node, t, bad)
                ls, lt = log_pair(s, tw)
                curves.append(dict(group=cell.group, cell=cell.cell, family=family, inject=inject, node=node, spec=f"{configuration}:{kind}", b=GRID,
                                   n=int(sel.sum()), detected=above((ls - base)[sel]), twin=above((lt - base)[sel])))
    return explode(curves, ["b", "detected", "twin"])


def natural_rows(cell, configs):
    rows, cache = [], {}
    for configuration in configs:
        base = configuration.removesuffix("_clean")
        if base not in cache:
            cache[base] = config_streams(cell, None, configuration)
        for kind, per_node in (cache[base] or {}).items():
            for node, (t, s, _, b) in per_node.items():
                if node in cell.onsets:
                    inside = (t >= cell.live[0]) & (t < cell.live[1])
                    rows.append(dict(group=cell.group, cell=cell.cell, node=node, spec=f"{configuration}:{kind}", b=GRID,
                                     natural=above((np.log(np.maximum(s, 1e-12)) - b)[inside])))
    return explode(rows, ["b", "natural"])


# Rows of one cell and stream, written once unless forced. A suffix keeps the rows of other configurations beside the main ones.
def rows_task(task):
    detector, seed, group, name, record, inject, configs, suffix, force = task
    path = rows_root(detector, seed) / ("injected" if inject else "natural") / f"{stem(group, name, inject)}{suffix}.parquet"
    if path.exists() and not force:
        return
    cell = cell_of(group, name, record, detector, seed)
    frame = injected_rows(cell, inject, configs) if inject else natural_rows(cell, configs)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)


# Rows of the given cells and configurations under the natural stream and the general fault families.
def write_rows(detector, seed, cell_list, configs, workers, suffix="", force=False):
    tasks = [(detector, seed, g, name, record, inject, configs, suffix, force) for g, name, record in cell_list for inject in (None, *FAMILIES)]
    with ProcessPoolExecutor(max(1, min(workers, len(tasks)))) as ex:
        list(ex.map(rows_task, tasks, chunksize=1))


def main():
    parser = argparse.ArgumentParser(description="M100 rows, the alarm curves of every configuration and threshold kind per cell and stream")
    parser.add_argument("--detector", choices=("mlp_ae", "gru"), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--groups", default=",".join(map(str, GROUP_IDS)))
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--force", action="store_true", help="rebuild files that already exist")
    args = parser.parse_args()
    cell_list = all_cells([int(g) for g in args.groups.split(",")])
    write_rows(args.detector, args.seed, cell_list, HARNESS + SELECTIVE + MONTHLY, args.workers, force=args.force)


if __name__ == "__main__":
    main()
