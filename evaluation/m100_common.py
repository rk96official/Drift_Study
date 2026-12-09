import json
from types import SimpleNamespace

import numpy as np
import pandas as pd

from anomaly_detectors.configurations.run_replay import FAMILIES
from anomaly_detectors.data.datasets import CONFIGURATION_RESULTS as CASES, RESULTS
from evaluation.frontier import BOOT, frontier, matched_b, node_gains
from preprocessing.injection.m100_records import cells
from preprocessing.m100.build import DEVELOPMENT_GROUP, GROUPS, TEST, group_root

# Each M100 cell is the development record of group 1 or one of the seven test segments of a rack group, with 12 placements. Bootstraps resample units and
# nodes within rack groups, never across them.
GROUP_IDS = tuple(range(GROUPS))
FR, OWN = "frozen:level_reference", "frozen:own_trailing"
FR_MARGIN, MIN_WINDOWS, TARGETS, PRIMARY = 0.20, 480, (1.0, 1.5, 2.0), 1.5
DEVELOPMENT_CELL, DEVELOPMENT_RECORD, CONTINUOUS, TEST_CUT = "m100_dev", "m100.json", "m100_test_continuous.json", "m100_test_testcut.json"
TEST_SPAN = (np.datetime64(TEST[0]), np.datetime64(TEST[1]))
CROSSED_SEED = 20261111


def case_root(group, detector, seed):
    return CASES / "m100" / f"g{group}" / f"{detector}_s{seed}"


# Case folder of a configuration on a record, natural when inject is None.
def case_folder(root, record, inject, configuration):
    return root / record.removesuffix(".json") / (inject.replace(":", "k") if inject else "natural") / configuration


def out_dir(detector, seed, read):
    folder = RESULTS / "evaluation" / "m100" / f"{detector}_s{seed}" / read
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def load_record(group, record):
    return json.loads((group_root(group) / "placements" / record).read_text())


# Naive UTC minute of a timestamp literal.
def minute(literal):
    ts = pd.Timestamp(literal)
    return np.datetime64(ts.tz_convert("UTC").tz_localize(None) if ts.tzinfo else ts, "m")


# One cell with its placements, onsets, live window from deployment to the horizon end, and case root.
def cell_of(group, name, record, detector, seed):
    rec = load_record(group, record)
    onsets = {p["node"]: minute(p["first"]) for p in rec["placements"]}
    live = (minute(rec["deployment"]), minute(rec["horizon_end"]))
    return SimpleNamespace(group=group, cell=name, record=record, rec=rec, nodes=sorted(onsets), onsets=onsets, live=live, detector=detector, seed=seed,
                           root=case_root(group, detector, seed))


# Development and test cells whose placement record exists.
def all_cells(groups=GROUP_IDS):
    return [(g, name, record) for g in groups for name, record in cells(g) if (group_root(g) / "placements" / record).exists()]


def test_cells(groups=GROUP_IDS):
    return [(g, n, r) for g, n, r in all_cells(groups) if n != DEVELOPMENT_CELL]


# Mean of a paired difference with its crossed 95 % interval.
def paired_stats(frame, value):
    frame = frame[["group", "unit", "node", value]].dropna()
    return dict(mean=float(frame[value].mean()) if len(frame) else np.nan, nodes=int(len(frame)), **crossed_interval(frame, value))


# Crossed bootstrap within groups. Units and nodes are drawn independently, so a node placed in several segments moves as one.
def crossed_interval(frame, value, draws=BOOT):
    frame = frame.reset_index(drop=True)
    if frame.empty:
        return dict(lo95_node=np.nan, hi95_node=np.nan)
    rng, total, weight = np.random.default_rng(CROSSED_SEED), np.zeros(draws), np.zeros(draws)
    for _, grp in frame.groupby("group"):
        units, u_idx = np.unique(grp.unit.to_numpy(), return_inverse=True)
        nodes, n_idx = np.unique(grp.node.to_numpy(), return_inverse=True)
        w = (rng.multinomial(len(units), np.full(len(units), 1 / len(units)), draws)[:, u_idx]
             * rng.multinomial(len(nodes), np.full(len(nodes), 1 / len(nodes)), draws)[:, n_idx])
        total += w @ grp[value].to_numpy(float)
        weight += w.sum(axis=1)
    stats = np.where(weight > 0, total / np.maximum(weight, 1), np.nan)
    return dict(lo95_node=float(np.nanpercentile(stats, 2.5)), hi95_node=float(np.nanpercentile(stats, 97.5)))


# Node bootstrap within groups of a paired event difference, summed differences over summed events.
def strat_node_boot(per_node, rng, draws=BOOT):
    if per_node.empty:
        return dict(diff=np.nan, lo95=np.nan, hi95=np.nan)
    sums, counts = np.zeros(draws), np.zeros(draws)
    for _, g in per_node.groupby("group"):
        diff, count = g["diff"].to_numpy(), g["count"].to_numpy()
        picks = rng.integers(0, len(diff), (draws, len(diff)))
        sums += diff[picks].sum(axis=1)
        counts += count[picks].sum(axis=1)
    stats = sums / np.maximum(counts, 1)
    return dict(diff=float(per_node["diff"].sum() / per_node["count"].sum()), lo95=float(np.percentile(stats, 2.5)), hi95=float(np.percentile(stats, 97.5)))


# Node name of gain index entries written as g<group>/<cell>/<node>.
def node_of(index):
    return pd.Index(index).astype(str).str.rsplit("/", n=1).str[-1]


# Paired differences a minus b of a node-gain frame.
def pair_table(gains, pairs):
    rows = []
    for a, b in dict.fromkeys(pairs):
        if a in gains and b in gains and a != b:
            frame = gains[["group", "unit"]].assign(d=gains[a] - gains[b], node=node_of(gains.index))
            rows.append(dict(a=a, b=b, **paired_stats(frame, "d")))
    return pd.DataFrame(rows)


# Saved rows of one cell, kind injected or natural, empty when missing.
def cell_rows(detector, seed, group, cell, kind):
    folder = RESULTS / "evaluation" / "m100" / f"{detector}_s{seed}" / "rows" / kind
    parts = [pd.read_parquet(p) for p in sorted(folder.glob(f"g{group}_{cell}__*.parquet"))]
    parts = [p for p in parts if len(p)]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


# Injected rows of the general fault families only.
def k2(inj):
    return inj[inj.inject.isin(FAMILIES)] if len(inj) and "inject" in inj else inj


# Rows of every label under its own name, a copy of its curve's rows, beside the original rows.
def label_rows(inj, nat, labels):
    extra_i = [inj[inj.spec == curve].assign(spec=label) for label, (curve, _) in labels.items() if label != curve]
    extra_n = [nat[nat.spec == curve].assign(spec=label) for label, (curve, _) in labels.items() if label != curve]
    return pd.concat([inj, *extra_i], ignore_index=True), pd.concat([nat, *extra_n], ignore_index=True)


# Node gains of one cell at the given margins, indexed g<group>/<cell>/<node>.
def cell_gains(inj, points, group, cell):
    keep = {s: b for s, b in points.items() if np.isfinite(b)}
    rows = inj[inj.spec.isin(set(keep) | {OWN})]
    if rows.empty or not (rows.spec == OWN).any():
        return pd.DataFrame()
    gains = node_gains(rows, keep)
    return gains.assign(group=group, unit=cell).rename(index=lambda n: f"g{group}/{cell}/{n}")


# Node gains of one cell where every curve's background alarm rate is matched to the target.
def cell_matched(inj, nat, target, group, cell):
    return cell_gains(inj, matched_b(frontier(inj, nat), target), group, cell)


# Trailing-threshold margins chosen on the development cell, background alarms matched to 1.5 times trailing frozen.
def declared_points(detector, seed):
    inj = k2(cell_rows(detector, seed, DEVELOPMENT_GROUP, DEVELOPMENT_CELL, "injected"))
    nat = cell_rows(detector, seed, DEVELOPMENT_GROUP, DEVELOPMENT_CELL, "natural")
    if inj.empty or nat.empty:
        return {}
    bstar = matched_b(frontier(inj, nat), PRIMARY)
    return {"frozen:fixed": 0.0, **{s: round(float(b), 4) for s, b in bstar.items() if s.endswith(":own_trailing") and np.isfinite(b)}}
