import pandas as pd

from preprocessing.cpu_partition.config import COMPUTE_COMPONENTS, EVALUATION, MASTER, REFERENCE_WINDOW

EVENT_PRE_HOURS, EVENT_POST_MIN = 2, 30
NODE_MIN_CLEAN_FRACTION = 0.5
IDLE_MAX_FRACTION = 0.05
# Allocation regime for the training draw. Allocations below 5 % of the node do not move the telemetry and count as idle.
REGIME_SQL = (f"case when coalesce(greatest(cpu_fraction_allocated, gpu_fraction_allocated), 0) < {IDLE_MAX_FRACTION} then 'idle' "
              "when greatest(cpu_fraction_allocated, gpu_fraction_allocated) < 0.999 then 'partial' else 'full' end")


# Excluded intervals of every node, fault or uncertain node events with margins, facility windows and the node's facility drains, and the
# administrative drains.
def exclusion_intervals(nodes):
    events = pd.read_parquet(EVALUATION / "node_events.parquet")
    ops = pd.read_parquet(EVALUATION / "facility_events.parquet")
    drains = pd.read_parquet(EVALUATION / "facility_node_windows.parquet")
    faults = events[events.fault_label.isin(["fault", "uncertain", "facility_incident"])]
    before, after = pd.Timedelta(hours=EVENT_PRE_HOURS), pd.Timedelta(minutes=EVENT_POST_MIN)
    rows = [(e.node, e.start_ts - before, e.end_ts + after) for e in faults.itertuples()]
    rows += [(n, e.exclude_start_ts, e.exclude_end_ts) for e in ops.itertuples() for n in nodes]
    rows += [(d.node, d.start_ts, d.end_ts) for d in drains.itertuples()]
    return pd.DataFrame(rows, columns=["node", "start_ts", "end_ts"]), events[events.fault_label == "none"][["node", "start_ts", "end_ts"]]


# Build reference_mask.parquet over the reference window. A minute is usable with telemetry present and no exclusion, and a node whose clean
# share of the window is below NODE_MIN_CLEAN_FRACTION is left out whole.
def build_reference_mask(con):
    start, end = REFERENCE_WINDOW
    con.register("excl", exclusion_intervals(pd.read_csv(MASTER / "topology.csv").node.tolist())[0])
    parts = " union all ".join(f"""select timestamp, node, '{c}' component, idrac_n_obs > 0 candidate, {REGIME_SQL} allocation_regime
                                   from read_parquet('{MASTER}/{c}/*.parquet', union_by_name=true)
                                   where timestamp >= timestamptz '{start}' and timestamp < timestamptz '{end}'""" for c in COMPUTE_COMPONENTS)
    con.execute(f"""copy (
        with m as ({parts}),
             hit as (select distinct m.timestamp, m.node from m join excl x on x.node = m.node and m.timestamp >= x.start_ts and m.timestamp < x.end_ts),
             r as (select m.*, m.candidate and hit.node is null clean from m left join hit using (timestamp, node)),
             flags as (select node, round(sum(clean::int) / count(*), 3) < {NODE_MIN_CLEAN_FRACTION} node_excluded from r group by 1)
        select timestamp, node, component, allocation_regime, clean and not node_excluded usable_for_reference
        from r join flags using (node) order by component, node, timestamp)
        to '{EVALUATION}/reference_mask.parquet' (format parquet, compression zstd)""")
