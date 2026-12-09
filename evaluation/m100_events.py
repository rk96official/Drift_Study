import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from anomaly_detectors.configurations.periodic.events import ARMS
from anomaly_detectors.configurations.thresholds import ledger_taus
from evaluation.frontier import hours_of
from evaluation.m100_common import (CONTINUOUS, FR_MARGIN, GROUP_IDS, MIN_WINDOWS, TEST_CUT, TEST_SPAN, case_folder, case_root, declared_points, load_record, minute,
                                    out_dir, strat_node_boot)
from evaluation.m100_rows import SELECTIVE
from preprocessing.m100.build import group_root

# Recorded events are the headline Nagios events that start in the test cut. An event is caught when a window ending in its 6 h core alarms, and an
# unscored event counts as missed. The matched rule sets each source's alarm rate on supported benign rows equal
# to the trailing frozen chain's rate in the same rack group.
B_GRID = np.round(np.arange(-1.5, 2.5001, 0.05), 2)
REFERENCE, LEVEL_SOURCE, RULE = "chain:frozen", "level:frozen", "node_all_q0.99"
BASE_CONTINUOUS = ("frozen", "fleet", "node_local", "rate_matched")


def headline_events(group):
    table = pd.read_csv(group_root(group) / "events" / "m100_events.csv").query("cls == 'headline'")
    for col in ("start", "end"):
        table[col] = pd.to_datetime(table[col], utc=True).dt.tz_localize(None).astype("datetime64[ns]")
    return table[(table.start >= TEST_SPAN[0]) & (table.start < TEST_SPAN[1])][["root_event_id", "node"]].reset_index(drop=True)


# Event core rows and supported benign rows of a group inside the test cut.
def label_rows(group):
    labels = pd.read_parquet(group_root(group) / "evaluation" / "sample_labels_m100.parquet",
                             columns=["node", "timestamp", "label", "root_event_id", "event_interpretation", "headline"], filters=[("label", "in", ["fault", "benign_drift"])])
    labels["timestamp"] = labels.timestamp.dt.tz_convert("UTC").dt.tz_localize(None).astype("datetime64[ns]")
    labels = labels[(labels.timestamp >= TEST_SPAN[0]) & (labels.timestamp < TEST_SPAN[1])]
    fault = (labels.label == "fault") & labels.headline.astype(bool)
    benign = (labels.label == "benign_drift") & (labels.event_interpretation == "supported_benign")
    return labels[fault | benign].assign(fault=fault[fault | benign].to_numpy())[["node", "timestamp", "fault", "root_event_id"]].reset_index(drop=True)


# Sources of a group as name, kind, case folder and record. The chains, the continuous replays, CANDI on the test cut and calibrated frozen.
def sources(group, detector, seed):
    root, found = case_root(group, detector, seed), []
    for arm in ARMS:
        folder = root / "events" / "natural" / arm
        if (folder / "summary.json").exists():
            found.append((f"chain:{arm}", "chain", folder, None))
    for name in BASE_CONTINUOUS + SELECTIVE:
        folder = case_folder(root, CONTINUOUS, None, name)
        if (folder / "summary.json").exists():
            found.append((f"continuous:{name}", "harness", folder, CONTINUOUS))
    folder = case_folder(root, TEST_CUT, None, "candi")
    if (folder / "summary.json").exists():
        found.append(("testcut:candi", "harness", folder, TEST_CUT))
    frozen = case_folder(root, CONTINUOUS, None, "frozen")
    if (frozen / "summary.json").exists() and (root / CONTINUOUS.removesuffix(".json") / "levels" / "frozen_level_reference.parquet").exists():
        found.append((LEVEL_SOURCE, "level", frozen, CONTINUOUS))
    return found


# Live test-cut rows of one source with log scores and log thresholds, fixed, trailing and for calibrated frozen the level.
def thresholded(group, kind, folder, record):
    if kind == "chain":
        led = pd.read_parquet(folder / "ledger.parquet", columns=["node", "timestamp", "score", "calib", "deployment"])
        segments = json.loads((folder / "summary.json").read_text())["segments"]
    else:
        led = pd.read_parquet(folder / "ledger.parquet", columns=["node", "timestamp", "score"])
        start = minute(load_record(group, record)["deployment"]).astype("datetime64[ns]")
        led = led.assign(deployment="replay", calib=led.timestamp.to_numpy().astype("datetime64[ns]") < start)
        segments = [dict(deployment="replay", tau_fixed=float(json.loads((folder / "summary.json").read_text())["tau"]))]
    led = led[np.isfinite(led.score)].reset_index(drop=True)
    led["timestamp"] = led.timestamp.astype("datetime64[ns]")
    taus = ledger_taus(led, segments, (0.99,), MIN_WINDOWS)
    led = led.assign(log_score=np.log(np.maximum(led.score.to_numpy(), 1e-12)), log_fixed=np.log(np.maximum(taus[:, 0], 1e-12)),
                     log_q99=np.log(np.maximum(taus[:, 1], 1e-12)))
    led = led[~led.calib.to_numpy(bool) & (led.timestamp >= TEST_SPAN[0]) & (led.timestamp < TEST_SPAN[1])].reset_index(drop=True)
    if kind == "level":
        lev = pd.read_parquet(folder.parents[2] / CONTINUOUS.removesuffix(".json") / "levels" / "frozen_level_reference.parquet",
                              columns=["node", "family", "hour", "log_tau"], filters=[("family", "==", "natural")]).drop_duplicates(["node", "hour"])
        key = pd.MultiIndex.from_arrays([led.node.to_numpy(), hours_of(led.timestamp.to_numpy().astype("datetime64[m]"))])
        led["log_level"] = lev.set_index(["node", "hour"]).log_tau.reindex(key).to_numpy(np.float64)
    return led.drop(columns=["score", "calib", "deployment"])


# Margins of one threshold over the labelled rows, the peak core margin per event and the sorted benign margins.
def margins(labelled, events, base):
    m = labelled.log_score.to_numpy() - labelled[base].to_numpy()
    m = np.where(np.isfinite(m), m, -np.inf)
    fault = labelled.fault.to_numpy(bool)
    peak = labelled[fault].assign(margin=m[fault]).groupby("root_event_id").margin.max().reindex(events.root_event_id).fillna(-np.inf).to_numpy()
    return dict(peak=peak, benign=np.sort(m[~fault]), ids=events.root_event_id.to_numpy(), nodes=events.node.to_numpy())


# Margin at which a source's benign alarm rate equals the target rate, NaN outside the grid.
def matched_margin(benign, target):
    rates = 1.0 - np.searchsorted(benign, B_GRID, side="right") / max(len(benign), 1)
    order = np.argsort(rates)
    return float(np.interp(target, rates[order], B_GRID[order], left=np.nan, right=np.nan))


# Per-event rows at margin b, caught and scored.
def event_rows(entry, b):
    return pd.DataFrame(dict(root_event_id=entry["ids"], node=entry["nodes"], caught=entry["peak"] > b, scored=np.isfinite(entry["peak"])))


# Rules of one source as rule, threshold and margin. The matched rule is dropped when the target lies outside the grid.
def rules_of(name, entries, declared, target):
    if name == LEVEL_SOURCE:
        out, base = [("declared b*", "log_level", FR_MARGIN), ("level b=0", "log_level", 0.0)], "log_level"
    else:
        out, base = [("fixed", "log_fixed", 0.0), (RULE, "log_q99", 0.0)], "log_q99"
        configuration = name.split(":")[1]
        if name.startswith("continuous:") and f"{configuration}:own_trailing" in declared:
            out.append(("declared b*", "log_q99", declared[f"{configuration}:own_trailing"]))
    b = matched_margin(entries[base]["benign"], target) if target is not None else np.nan
    return out + ([("matched", base, b)] if np.isfinite(b) else [])


# Every source of one group, the trailing frozen chain first since its benign alarm rate is the group's matched target.
def group_task(task):
    group, detector, seed, declared = task
    events, labels = headline_events(group), label_rows(group)
    found = sorted(sources(group, detector, seed), key=lambda s: s[0] != REFERENCE)
    rows, target = [], None
    for name, kind, folder, record in found:
        labelled = thresholded(group, kind, folder, record).merge(labels, on=["node", "timestamp"], how="inner")
        entries = {base: margins(labelled, events, base) for base in (("log_level",) if kind == "level" else ("log_fixed", "log_q99"))}
        if name == REFERENCE:
            target = float((entries["log_q99"]["benign"] > 0).mean())
        rows += [event_rows(entries[base], b).assign(group=group, source=name, rule=rule, b=b) for rule, base, b in rules_of(name, entries, declared, target)]
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


# Recall per source and rule, every event counted and an unscored one counted as missed.
def points_table(events):
    return pd.DataFrame([dict(source=source, rule=rule, b_mean=float(e.groupby("group").b.first().mean()), events=len(e), scored=int(e.scored.sum()),
                              caught=int(e.caught.sum()), recall_all=float(e.caught.mean())) for (source, rule), e in events.groupby(["source", "rule"])])


# Paired recall difference of two sources over the same events, node bootstrap within groups.
def paired(events, a, b, rng):
    key = ["group", "root_event_id"]
    left = events[(events.source == a[0]) & (events.rule == a[1])].set_index(key)
    right = events[(events.source == b[0]) & (events.rule == b[1])].set_index(key)
    joined = left[["node", "caught", "scored"]].join(right[["caught"]], rsuffix="_b", how="inner").reset_index()
    if joined.empty:
        return None
    joined["diff"] = joined.caught.astype(int) - joined.caught_b.astype(int)
    per_node = joined.groupby(["group", "node"]).agg(diff=("diff", "sum"), count=("diff", "size")).reset_index()
    return dict(a=f"{a[0]} @ {a[1]}", b=f"{b[0]} @ {b[1]}", events=len(joined), **strat_node_boot(per_node, rng))


# Every source and rule against the trailing frozen chain, and continuous sources against the continuous frozen replay at its chosen margin.
def pairs_table(events, rng):
    rows = []
    for source, rule in events[["source", "rule"]].drop_duplicates().itertuples(index=False):
        refs = [(REFERENCE, RULE)] + ([("continuous:frozen", "declared b*")] if source.startswith("continuous:") and rule in ("declared b*", RULE) else [])
        rows += [r for ref in refs if (source, rule) != ref and (r := paired(events, (source, rule), ref, rng)) is not None]
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="M100 recorded events of the test cut, recall at each operating point and paired differences")
    parser.add_argument("--detector", choices=("mlp_ae", "gru"), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    out, declared = out_dir(args.detector, args.seed, "events"), declared_points(args.detector, args.seed)
    groups = [g for g in GROUP_IDS if (group_root(g) / "events" / "m100_events.csv").exists() and case_root(g, args.detector, args.seed).exists()]
    with ProcessPoolExecutor(max(1, min(args.workers, len(groups)))) as ex:
        events = pd.concat([r for r in ex.map(group_task, [(g, args.detector, args.seed, declared) for g in groups], chunksize=1) if len(r)], ignore_index=True)
    points_table(events).to_csv(out / "points.csv", index=False)
    pairs_table(events, np.random.default_rng(0)).to_csv(out / "pairs.csv", index=False)


if __name__ == "__main__":
    main()
