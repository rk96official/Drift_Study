import pandas as pd

from preprocessing.cpu_partition.config import EVALUATION, MASTER
from preprocessing.cpu_partition.node_events import RACK_WIDE_NODES

CORROBORATION_DAYS, OWN_FAULT_HOURS = 3, 24
GATE_COLUMNS = ["episode_id", "episode_class", "episode_type", "component", "node", "rack", "start_ts", "end_ts", "anchor_ts", "label_confidence",
                "usable_for_fault_eval"]


# Gate-0 role of an episode that is not a shift, safe, unsafe, unlabeled or excluded.
def gate_role(e):
    if e.episode_class == "A":
        return "safe" if e.episode_type == "campaign_peer_control" or e.label_confidence == "high" else "unlabeled"
    if e.episode_class == "B":
        return "safe"
    if e.episode_class == "C":
        unsafe = str(e.episode_type).startswith("injected_") or e.episode_type == "facility_cooling"
        return "unsafe" if unsafe or (e.usable_for_fault_eval and e.label_confidence in ("confirmed", "probable")) else "unlabeled"
    if e.episode_class == "D":
        return "unsafe" if e.episode_type == "node_fail_jobs" else "unlabeled"
    return "unsafe" if e.episode_type == "cooling_incident" else "excluded"


# Gate-0 role of a shift. A fault of its own node within a day makes it unsafe, completed jobs make an allocated shift safe, and rack-wide trouble
# within three days makes an idle shift unsafe. Anything else stays unlabeled.
def shift_role(e, events, rack_nodes, active_jobs, completed):
    lo, hi = e.anchor_ts - pd.Timedelta(days=CORROBORATION_DAYS), e.anchor_ts + pd.Timedelta(days=CORROBORATION_DAYS)
    near = events[events.node.isin(rack_nodes.get(e.rack, [])) & (events.start_ts <= hi) & (events.end_ts >= lo)]
    rack_trouble = near[(near.reason_category == "rack_wide") | near.fault_label.isin(["fault", "facility_incident"])].node.nunique() >= RACK_WIDE_NODES
    own_fault = ((events.node == e.node) & (events.start_ts >= e.anchor_ts) & (events.fault_label == "fault")
                 & (events.start_ts <= e.anchor_ts + pd.Timedelta(hours=OWN_FAULT_HOURS))).any()
    if own_fault:
        return "unsafe"
    if pd.notna(active_jobs) and active_jobs > 0:
        return "safe" if completed and not rack_trouble else "unlabeled"
    return "unsafe" if rack_trouble else "unlabeled"


# True when every job touching the anchor minute completed.
def jobs_completed(jobs, job_ids, anchor):
    ids = [int(j) for j in str(job_ids or "").split(",") if j.strip().isdigit()]
    touching = jobs[jobs.job_id.isin(ids) & (jobs.start_ts <= anchor) & (jobs.end_ts.fillna(pd.Timestamp.max.tz_localize("UTC")) >= anchor)]
    return bool(ids) and bool(len(touching)) and bool((touching.state == "COMPLETED").all())


# Allocation of every shift episode's node at its anchor minute.
def anchor_context(shifts):
    parts = []
    for node, g in shifts.groupby("node"):
        frame = pd.read_parquet(MASTER / g.component.iloc[0] / f"{node}.parquet", columns=["timestamp", "active_job_count", "job_ids"])
        parts.append(frame.set_index("timestamp").reindex(pd.DatetimeIndex(g.anchor_ts)).assign(episode_id=g.episode_id.tolist()))
    return pd.concat(parts).set_index("episode_id") if parts else pd.DataFrame()


def build_gate_labels():
    episodes, events = pd.read_parquet(EVALUATION / "episodes.parquet"), pd.read_parquet(EVALUATION / "node_events.parquet")
    rack_nodes = pd.read_csv(MASTER / "topology.csv").groupby("rack").node.apply(list).to_dict()
    jobs = pd.read_parquet(MASTER / "jobs.parquet", columns=["job_id", "state", "start_ts", "end_ts"])
    anchors = anchor_context(episodes[episodes.episode_class.isin(["E", "G"])])
    rows = []
    for e in episodes.itertuples():
        if e.episode_class in ("E", "G"):
            a = anchors.loc[e.episode_id]
            role = shift_role(e, events, rack_nodes, a.active_job_count, jobs_completed(jobs, a.job_ids, e.anchor_ts))
        else:
            role = gate_role(e)
        rows.append({**{c: getattr(e, c) for c in GATE_COLUMNS}, "gate_role": role})
    pd.DataFrame(rows).to_parquet(EVALUATION / "gate0_labels.parquet", index=False)
