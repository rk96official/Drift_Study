import argparse
import json
import re
import shutil

import numpy as np
import pandas as pd

from preprocessing.tables import M100_OUT, M100_RAW

# Reference May to Jun 2020, development Aug 2020 to Jul 2021 and test Aug 2021 to Sep 2022, on a 15-minute grid.
REFERENCE = ("2020-05-01 00:00:00+00", "2020-07-01 00:00:00+00")
DEVELOPMENT = ("2020-08-01", "2021-08-01")
TEST = ("2021-08-01", "2022-09-29")
STEP_MIN = 15
# 49 racks of 20 node ids form 8 groups by rack number modulo 8. Group 1, racks 1, 9, 17, 25, 33 and 41, is the development group.
GROUPS, DEVELOPMENT_GROUP, RACKS, NODES_PER_RACK, MAX_NODE_ID = 8, 1, 49, 20, 980
CONTRACT = M100_OUT / "contract"
STEP = pd.Timedelta(minutes=STEP_MIN)
RACK_WINDOW, HEADLINE_ROWS, CORE_ROWS = pd.Timedelta(minutes=30), 4, 24
REF_MISSING, MONTH_MISSING = 0.10, 0.50
CORE = re.compile(r"^p[01]_core\d+_temp_(avg|std|min|max)$")


def rack_of(node_id):
    return int(node_id) // NODES_PER_RACK


def group_of(rack):
    return int(rack) % GROUPS


# Compute-node files of a group. Node 984 from other.tar is not a compute node.
def group_files(group, source=M100_RAW):
    files = [p for p in source.glob("*.parquet") if p.stem.isdigit() and int(p.stem) < MAX_NODE_ID and group_of(rack_of(p.stem)) == group]
    return sorted(files, key=lambda p: int(p.stem))


def group_root(group):
    return M100_OUT / f"g{group}"


def in_reference(grid):
    return (grid >= pd.Timestamp(REFERENCE[0], tz="UTC")) & (grid < pd.Timestamp(REFERENCE[1], tz="UTC"))


# Replace the per-core temperatures by two per-socket columns, the mean of the core averages and the max of the core maxima.
def socket_summaries(frame):
    out = frame.drop(columns=[c for c in frame.columns if CORE.match(c)])
    for socket in ("p0", "p1"):
        avg = [c for c in frame.columns if CORE.match(c) and c.startswith(socket) and c.endswith("_avg")]
        top = [c for c in frame.columns if CORE.match(c) and c.startswith(socket) and c.endswith("_max")]
        out[f"{socket}_cores_temp_mean_avg"], out[f"{socket}_cores_temp_max_max"] = frame[avg].mean(axis=1), frame[top].max(axis=1)
    return out


# One node on the complete 15-minute grid, its telemetry columns and its Nagios status value.
def load_grid(path, grid):
    frame = pd.read_parquet(path)
    frame["timestamp"] = pd.to_datetime(frame.timestamp, utc=True)
    frame = frame.drop(columns=[c for c in frame.columns if c.startswith("__index")]).drop_duplicates("timestamp").set_index("timestamp").reindex(grid)
    tele = socket_summaries(frame.drop(columns="value"))
    return tele[sorted(tele.columns)].astype(np.float32), frame["value"].astype("Float64")


# A channel stays when at most 10 % is missing in the reference and at most half in every later month, and it is not constant in the
# reference.
def select_channels(missing_ref, missing_month, ref_std):
    ok = (missing_ref <= REF_MISSING) & (missing_month <= MONTH_MISSING).all(axis=0) & (ref_std > 1e-6)
    return [c for c, keep in ok.items() if keep]


# CRITICAL episodes of one node, the runs of status value 2 on the grid. A missing row splits a run.
def episodes(node, value, grid):
    crit = (value == 2).fillna(False).to_numpy(bool)
    edges = np.flatnonzero(np.diff(np.r_[0, crit.astype(np.int8), 0]))
    return [dict(node=node, start=grid[a], end=grid[b - 1] + STEP, rows=int(b - a), first=int(a), last=int(b)) for a, b in zip(edges[::2], edges[1::2])]


# An episode that starts within 30 minutes of episodes on half the rack is an availability event, a node episode of an hour or more a
# headline event, and a shorter one a flicker.
def classify(events, rack_nodes):
    frame = pd.DataFrame(events)
    frame["rack"] = frame.node.map(lambda n: rack_of(n.split("-")[1]))
    counts = []
    for row in frame.itertuples(index=False):
        near = frame[(frame.rack == row.rack) & ((frame.start - row.start).abs() <= RACK_WINDOW)]
        counts.append(near.node.nunique())
    frame["rack_nodes_near"] = counts
    frame["rack_wide"] = frame.rack_nodes_near >= np.ceil(frame.rack.map(rack_nodes) / 2)
    frame["cls"] = np.where(frame.rack_wide, "availability", np.where(frame.rows >= HEADLINE_ROWS, "headline", "flicker"))
    frame["root_event_id"] = [f"{n}_E{k:04d}" for k, n in zip(frame.groupby("node").cumcount(), frame.node)]
    return frame


# Label and event meaning of every row of one node. A headline episode is a fault for its first 6 hours and excluded after that.
def label_table(node, grid, value, present, node_events):
    n = len(grid)
    label, root, interp = np.full(n, "unlabeled", object), np.full(n, None, object), np.full(n, "unlabeled", object)
    ok, unknown = (value == 0).fillna(False).to_numpy(bool) & present, (value == 3).fillna(False).to_numpy(bool)
    label[ok], interp[ok] = "benign_drift", "supported_benign"
    label[unknown], interp[unknown] = "ambiguous", "unresolved"
    names = {"headline": ("fault", "node_unavailability"), "flicker": ("ambiguous", "unresolved"), "availability": ("excluded", "availability_event")}
    for ev in node_events.itertuples(index=False):
        label[ev.first:ev.last], interp[ev.first:ev.last] = names[ev.cls]
        root[ev.first:ev.last] = ev.root_event_id
        if ev.cls == "headline" and ev.rows > CORE_ROWS:
            label[ev.first + CORE_ROWS:ev.last], interp[ev.first + CORE_ROWS:ev.last] = "excluded", "availability_event"
    return pd.DataFrame(dict(node=node, timestamp=grid, label=label, root_event_id=root, regime="all", in_reference=in_reference(grid),
                             event_interpretation=interp, headline=label == "fault"))


# The channel contract from the development group, its grid and the channels that pass the channel rule.
def contract():
    files = group_files(DEVELOPMENT_GROUP)
    first = min(pd.read_parquet(p, columns=["timestamp"]).timestamp.min() for p in files)
    last = max(pd.read_parquet(p, columns=["timestamp"]).timestamp.max() for p in files)
    grid = pd.date_range(pd.Timestamp(first).floor("15min"), pd.Timestamp(last).floor("15min"), freq="15min", tz="UTC")
    ref, months = in_reference(grid), grid.strftime("%Y-%m")
    later = months >= REFERENCE[1][:7]
    miss_ref, miss_month, present_ref, present_month, sums, sq, count = 0, 0, 0, 0, 0, 0, 0
    for path in files:
        tele, _ = load_grid(path, grid)
        present = tele.notna().any(axis=1).to_numpy()
        miss_ref, present_ref = miss_ref + tele[ref & present].isna().sum(), present_ref + int((ref & present).sum())
        node_miss = tele[later & present].isna().groupby(months[later & present]).sum()
        node_rows = pd.Series(1, index=months[later & present]).groupby(level=0).sum()
        miss_month = node_miss if isinstance(miss_month, int) else miss_month.add(node_miss, fill_value=0)
        present_month = node_rows if isinstance(present_month, int) else present_month.add(node_rows, fill_value=0)
        r = tele[ref].astype(np.float64)
        sums, sq, count = sums + r.sum(), sq + (r ** 2).sum(), count + r.notna().sum()
    ref_std = np.sqrt(np.maximum(sq / count - (sums / count) ** 2, 0))
    channels = select_channels(miss_ref / present_ref, miss_month.div(present_month, axis=0), ref_std)
    CONTRACT.mkdir(parents=True, exist_ok=True)
    columns = [("timestamp", "key", "grid", ""), ("node", "key", "grid", ""), ("idrac_n_obs", "quality", "grid", "channels present")]
    columns += [(c, "X", "idrac.m100", "IPMI 15-min aggregate") for c in channels]
    pd.DataFrame(columns, columns=["column", "role", "source", "units_or_note"]).to_csv(CONTRACT / "m100_columns.csv", index=False)
    pd.DataFrame(dict(channel=channels, stream_long=True)).to_csv(CONTRACT / "m100_channel_availability.csv", index=False)
    (CONTRACT / "m100.json").write_text(json.dumps(dict(grid=[str(grid[0]), str(grid[-1])]), indent=2))


def frozen_contract():
    first, last = json.loads((CONTRACT / "m100.json").read_text())["grid"]
    frame = pd.read_csv(CONTRACT / "m100_columns.csv")
    return pd.date_range(pd.Timestamp(first), pd.Timestamp(last), freq="15min", tz="UTC"), frame[frame.role == "X"].column.tolist()


# Masters, labels, reference mask and event table of one rack group on the contract grid and channels.
def build_group(group):
    files = group_files(group)
    grid, channels = frozen_contract()
    root = group_root(group)
    for sub in ("master/m100", "audit", "evaluation", "events"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    shutil.copy2(CONTRACT / "m100_columns.csv", root / "master" / "m100_columns.csv")
    shutil.copy2(CONTRACT / "m100_channel_availability.csv", root / "audit" / "m100_channel_availability.csv")
    values, present, events = {}, {}, []
    for path in files:
        node = f"m100-{path.stem}"
        tele, value = load_grid(path, grid)
        tele = tele.reindex(columns=channels)
        present[node], values[node] = tele.notna().any(axis=1).to_numpy(), value
        frame = tele.reset_index(names="timestamp")
        frame.insert(1, "node", node)
        frame.insert(2, "idrac_n_obs", tele.notna().sum(axis=1).to_numpy())
        frame.to_parquet(root / "master" / "m100" / f"{node}.parquet", index=False)
        events += episodes(node, value, grid)
    rack_nodes = pd.Series([rack_of(p.stem) for p in files]).value_counts().to_dict()
    table = classify(events, rack_nodes)
    labels = pd.concat([label_table(n, grid, values[n], present[n], table[table.node == n]) for n in values], ignore_index=True)
    labels.to_parquet(root / "evaluation" / "sample_labels_m100.parquet", index=False)
    inref = labels[labels.in_reference]
    mask = inref[["timestamp", "node"]].assign(component="m100", usable_for_reference=(inref.label == "benign_drift").to_numpy(), allocation_regime="all")
    mask.to_parquet(root / "evaluation" / "reference_mask_m100.parquet", index=False)
    table.drop(columns=["first", "last"]).to_csv(root / "events" / "m100_events.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description="M100 preprocessing, the channel contract and each rack group's masters, labels and events")
    parser.add_argument("--stage", choices=("contract", "group"), required=True)
    parser.add_argument("--group", type=int, choices=range(GROUPS), default=DEVELOPMENT_GROUP)
    args = parser.parse_args()
    if args.stage == "contract":
        contract()
    else:
        build_group(args.group)


if __name__ == "__main__":
    main()
