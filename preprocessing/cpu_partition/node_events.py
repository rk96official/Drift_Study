import re

import pandas as pd

from preprocessing.cpu_partition.config import ACCOUNTING_TZ, COMPUTE_COMPONENTS, EVALUATION, MASTER, OPERATOR_EVENTS, RAW

ACCOUNTING_EVENTS = f"read_csv('{RAW}/slurm_accounting/node_events.psv', delim='|', header=true, all_varchar=true)"
LOCAL_TZ = "America/Chicago"
BURST_NODES, RACK_WIDE_NODES, RECURRENT_EVENTS = 10, 5, 5
CORROBORATION_HOURS, LONG_OUTAGE_HOURS, CONCURRENT_MIN = 2, 6, 120
CORE_SHARE = 0.5
CATEGORY = ["reason_category", "fault_label", "label_confidence"]
# The first pattern that matches the lower-cased reason gives the category, fault label and confidence of a node event.
REASON_RULES = [
    (r"power supply redundancy|pfault|fail-safe voltage", "hardware_power", "fault", "confirmed"),
    (r"gpu\d* requires reset|gres/gpu count reported lower", "hardware_gpu", "fault", "probable"),
    (r"low realmemory", "hardware_memory", "fault", "probable"),
    (r"module fails", "hardware_unknown", "fault", "probable"),
    (r"irc issues", "facility_cooling", "facility_incident", "confirmed"),
    (r"scheduled maintenance|scheduled reservation|os upgrade|^maintenance$|^maintenance : not responding$|bmc power experiment|power measurement"
     r"|future|rejoin|reset|clearing invalid state|fix error|slurmdspooldir|duplicate jobid|no network address", "administrative", "none", "administrative"),
    (r"kill task failed|epilog error|prolog error", "system_software", "uncertain", "unknown"),
    (r"^not responding$", "node_unresponsive", "uncertain", "unknown"),
]


def classify_reason(reason):
    text = (reason or "").strip().lower()
    return next((rule[1:] for rule in REASON_RULES if re.search(rule[0], text)), ("unknown", "uncertain", "unknown"))


def node_fail_jobs(con):
    return con.execute(f"""select unnest(nodes) node, end_ts, len(nodes) nnodes, "user", component from '{MASTER}/jobs.parquet'
                           where expand and state = 'NODE_FAIL'""").df()


# Classify every node event by its reason. A not-responding event is then judged by facility overlap, bursts, rack-wide days, repeats and
# whether a NODE_FAIL job or a long outage backs it up.
def classify_events(events, fails):
    events[CATEGORY] = [classify_reason(r) for r in events.reason]
    deficit = events.reason.str.extract(r"reported:(\d+) < [0-9.]+% of configured:(\d+)", expand=True).astype(float)
    events.loc[(events.reason_category == "hardware_memory") & (deficit[0] / deficit[1] >= 0.99), CATEGORY] = ["config_mismatch", "none", "administrative"]
    unresponsive = events.reason_category == "node_unresponsive"
    inside = unresponsive & events.in_facility_event
    burst = unresponsive & ~inside & (events.burst_nodes >= BURST_NODES)
    isolated = unresponsive & ~inside & ~burst
    rack_day = events.node.str.split("-").str[1] + "|" + events.start_ts.dt.strftime("%Y-%m-%d")
    rack_wide = isolated & (rack_day.map(events[isolated].groupby(rack_day[isolated]).node.nunique()) >= RACK_WIDE_NODES)
    node_month = events.node + "|" + events.start_ts.dt.strftime("%Y-%m")
    alone = isolated & ~rack_wide
    flapping = alone & (node_month.map(events[alone].groupby(node_month[alone]).size()) >= RECURRENT_EVENTS)
    near = events.reset_index().merge(fails[["node", "end_ts"]], on="node", suffixes=("", "_job"))
    margin = pd.Timedelta(hours=CORROBORATION_HOURS)
    near = near[(near.end_ts_job >= near.start_ts - margin) & (near.end_ts_job <= near.end_ts + margin)]
    corroborated = alone & ((events.duration_h >= LONG_OUTAGE_HOURS) | events.index.isin(near["index"]))
    events.loc[inside, CATEGORY] = ["node_unresponsive", "none", "administrative"]
    events.loc[burst, CATEGORY] = ["cluster_wide", "none", "unknown"]
    events.loc[rack_wide, CATEGORY] = ["rack_wide", "none", "unknown"]
    events.loc[flapping & ~corroborated, CATEGORY] = ["node_flapping", "uncertain", "unknown"]
    events.loc[alone & ~flapping & ~corroborated, CATEGORY] = ["node_unresponsive", "uncertain", "unknown"]
    events.loc[corroborated, CATEGORY] = ["node_unresponsive", "fault", "probable"]
    return events


# NODE_FAIL jobs blamed on a node. A single-node job counts on its node, a multi-node job only on nodes with a node event within
# CONCURRENT_MIN of its end.
def node_fail_attributions(con, events):
    fails = node_fail_jobs(con)
    fails["end_ts"] = pd.to_datetime(fails.end_ts, utc=True)
    single = fails[fails.nnodes == 1].assign(record_ts=lambda f: f.end_ts)
    starts = events[["node", "start_ts"]].assign(start_ts=lambda e: pd.to_datetime(e.start_ts, utc=True))
    multi = fails[fails.nnodes > 1].merge(starts, on="node", how="inner")
    multi = multi[(multi.start_ts - multi.end_ts).abs() <= pd.Timedelta(minutes=CONCURRENT_MIN)]
    multi = multi.assign(record_ts=multi[["start_ts", "end_ts"]].max(axis=1)).sort_values("record_ts").drop_duplicates(["node", "end_ts"])
    return pd.concat([single, multi[single.columns]], ignore_index=True).sort_values(["node", "end_ts"]).reset_index(drop=True)


def load_node_events(con):
    to_utc = lambda col: f"timezone('{ACCOUNTING_TZ}', try_strptime({col}, '%Y-%m-%dT%H:%M:%S'))"
    events = con.execute(f"""select NodeName node, {to_utc('TimeStart')} start_ts, {to_utc('TimeEnd')} end_ts, Reason reason
                             from {ACCOUNTING_EVENTS} where NodeName <> '' order by 1, 2""").df()
    events["duration_h"] = (events.end_ts - events.start_ts).dt.total_seconds() / 3600
    bucket = events.start_ts.dt.floor("10min")
    events["burst_nodes"] = bucket.map(events.groupby(bucket).node.nunique())
    return events


# The reported bound, widened to the bound the data shows when the reported one is known, or replaced by it when not.
def widened(reported, seen, known, pick):
    if pd.isna(seen):
        return reported
    return pick(reported, seen) if known else seen


# Operator-reported events in UTC, widened to the burst of node events around each one that no other reported event explains.
def facility_events(events):
    ops = pd.read_csv(OPERATOR_EVENTS)
    for col in ("start", "end"):
        ops[f"{col}_ts"] = pd.to_datetime(ops[f"{col}_local"]).dt.tz_localize(LOCAL_TZ).dt.tz_convert("UTC")
    bursts, windows = events[events.burst_nodes >= BURST_NODES], []
    for e in ops.itertuples():
        hi = e.end_ts if pd.notna(e.end_ts) else e.start_ts + pd.Timedelta(days=7)
        b = bursts[(bursts.start_ts >= e.start_ts - pd.Timedelta(days=2)) & (bursts.start_ts <= hi)]
        for other in ops[(ops.event_id != e.event_id) & ops.end_ts.notna()].itertuples():
            b = b[~((b.start_ts >= other.start_ts) & (b.start_ts <= other.end_ts))]
        seen_end = b.end_ts.sort_values().iloc[int(0.9 * (len(b) - 1))] if len(b) else pd.NaT
        windows.append((widened(e.start_ts, b.start_ts.min(), e.start_known, min), widened(e.end_ts, seen_end, e.end_known, max)))
    ops["window_start_ts"], ops["window_end_ts"] = [w[0] for w in windows], [w[1] for w in windows]
    return ops


# The interval in which at least CORE_SHARE of all cluster nodes had an event belonging to one facility event.
def core_window(tagged, fleet_size):
    points = pd.concat([tagged.start_ts, tagged.end_ts]).sort_values().unique()
    core = [t for t in points if ((tagged.start_ts <= t) & (tagged.end_ts > t)).sum() >= CORE_SHARE * fleet_size]
    return (min(core), max(core)) if core else (pd.NaT, pd.NaT)


# Classified node events, facility events with their cluster-wide exclusion window, and the window each facility event covers on each node.
def build_node_events(con):
    EVALUATION.mkdir(parents=True, exist_ok=True)
    events = load_node_events(con)
    ops = facility_events(events)
    fleet_size = sum(con.execute(f"select count(*) from '{RAW}/{c}/public/nodes.parquet'").fetchone()[0] for c in COMPUTE_COMPONENTS)
    events["facility_event_id"] = None
    for e in ops.itertuples():
        hit = (events.start_ts >= e.window_start_ts) & (events.start_ts <= e.window_end_ts) & events.facility_event_id.isna()
        events.loc[hit, "facility_event_id"] = e.event_id
    excluded = []
    for e in ops.itertuples():
        core_start, core_end = core_window(events[events.facility_event_id == e.event_id], fleet_size)
        both_known = e.start_known and e.end_known
        excluded.append((widened(e.start_ts, core_start, both_known, min), widened(e.end_ts, core_end, both_known, max)))
    ops["exclude_start_ts"], ops["exclude_end_ts"] = [x[0] for x in excluded], [x[1] for x in excluded]
    events["in_facility_event"] = False
    for e in ops.itertuples():
        events.loc[(events.start_ts < e.exclude_end_ts) & (events.end_ts > e.exclude_start_ts), "in_facility_event"] = True
    events = classify_events(events, node_fail_jobs(con))
    events.to_parquet(EVALUATION / "node_events.parquet", index=False)
    ops.to_parquet(EVALUATION / "facility_events.parquet", index=False)
    windows = events[events.facility_event_id.notna()].groupby(["facility_event_id", "node"]).agg(start_ts=("start_ts", "min"), end_ts=("end_ts", "max"))
    windows.reset_index().to_parquet(EVALUATION / "facility_node_windows.parquet", index=False)
