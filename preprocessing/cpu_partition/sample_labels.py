import pandas as pd

from preprocessing.cpu_partition.config import COMPUTE_COMPONENTS, EVALUATION, MASTER, REFERENCE_WINDOW, WINDOW

FAULT_TAIL_MIN = 30
# When intervals overlap, the lowest priority decides the minute's label.
PRIORITY = {"fault": 0, "excluded": 1, "benign_node": 2, "benign_week": 3, "ambiguous": 4}
LABELS = pd.DataFrame(dict(priority=list(PRIORITY.values()), label=["fault", "excluded", "benign_drift", "benign_drift", "ambiguous"]))
SERIES = "unnest(generate_series(date_trunc('minute', start_ts), date_trunc('minute', end_ts), interval 1 minute)) as timestamp"


# Fault core of an unsafe episode. Injected faults run from onset to the end, shifts whole, and node or facility events to 30 minutes after the first event.
def fault_core(e):
    if str(e.episode_type).startswith("injected_"):
        return e.anchor_ts, e.end_ts
    if e.episode_class in ("E", "G"):
        return e.start_ts, e.end_ts
    return e.start_ts, min(e.end_ts, e.anchor_ts + pd.Timedelta(minutes=FAULT_TAIL_MIN))


# Node intervals of the labelled episodes. Unsafe gives the fault core, and the drained rest of a node fault is excluded.
def episode_intervals(labels):
    rows = []
    for e in labels[labels.node.notna()].itertuples():
        if e.gate_role == "unsafe":
            start, end = fault_core(e)
            rows.append((e.component, e.node, start, end, PRIORITY["fault"]))
            if e.episode_class == "C" and end < e.end_ts:
                rows.append((e.component, e.node, end, e.end_ts, PRIORITY["excluded"]))
        elif e.gate_role in ("safe", "unlabeled"):
            rows.append((e.component, e.node, e.start_ts, e.end_ts, PRIORITY["benign_node" if e.gate_role == "safe" else "ambiguous"]))
    return rows


# Build sample_labels_<component>.parquet, the label of every node minute, fault, benign_drift, ambiguous, excluded or unlabeled, with its
# allocation regime and whether it lies in the reference period.
def build_sample_labels(con):
    labels, events, ops = (pd.read_parquet(EVALUATION / f) for f in ("gate0_labels.parquet", "node_events.parquet", "facility_events.parquet"))
    component_of = pd.read_csv(MASTER / "topology.csv").set_index("node").component.to_dict()
    end = pd.Timestamp(WINDOW[1])
    # Every scheduler node event is excluded, and so are the facility windows on every node. Inlet drift weeks are benign drift on their partition.
    node_rows = episode_intervals(labels) + [(component_of[e.node], e.node, e.start_ts, e.end_ts if pd.notna(e.end_ts) else end, PRIORITY["excluded"])
                                             for e in events.itertuples() if e.node in component_of]
    weeks = labels[(labels.episode_class == "B") & (labels.gate_role == "safe")]
    wide_rows = [(b.component, b.start_ts, b.end_ts, PRIORITY["benign_week"]) for b in weeks.itertuples()]
    wide_rows += [(None, f.exclude_start_ts, f.exclude_end_ts, PRIORITY["excluded"]) for f in ops.itertuples()]
    con.register("node_iv", pd.DataFrame(node_rows, columns=["component", "node", "start_ts", "end_ts", "priority"]))
    con.register("wide_iv", pd.DataFrame(wide_rows, columns=["component", "start_ts", "end_ts", "priority"]))
    con.register("label_names", LABELS)
    for component in COMPUTE_COMPONENTS:
        out = EVALUATION / f"sample_labels_{component}.parquet"
        con.execute(f"""copy (
            with grid as (select node, timestamp, cpu_fraction_allocated from read_parquet('{MASTER}/{component}/*.parquet', union_by_name=true)),
                 node_minutes as (select node, {SERIES}, priority from node_iv where component = '{component}' and end_ts >= start_ts),
                 wide_minutes as (select {SERIES}, priority from wide_iv where component is null or component = '{component}'),
                 hits as (select g.node, g.timestamp, m.priority from grid g join node_minutes m using (node, timestamp)
                          union all select g.node, g.timestamp, m.priority from grid g join wide_minutes m using (timestamp)),
                 best as (select node, timestamp, min(priority) priority from hits group by 1, 2)
            select g.node, g.timestamp, coalesce(l."label", 'unlabeled') "label",
                   case when g.cpu_fraction_allocated is null then 'unknown' when g.cpu_fraction_allocated <= 0 then 'idle'
                        when g.cpu_fraction_allocated >= 0.999 then 'full' else 'partial' end regime,
                   g.timestamp < timestamptz '{REFERENCE_WINDOW[1]}' in_reference
            from grid g left join best b using (node, timestamp) left join label_names l using (priority) order by node, timestamp)
            to '{out}' (format parquet, compression zstd)""")
