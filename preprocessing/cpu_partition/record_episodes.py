import pandas as pd

from preprocessing.cpu_partition.config import COMPUTE_COMPONENTS, FAULT_CAMPAIGN, MASTER
from preprocessing.cpu_partition.node_events import node_fail_attributions

FAULT_PRE_MIN, FAULT_POST_MIN = 120, 30
CAMPAIGN_PRE_MIN, CAMPAIGN_POST_MIN = 30, 30
TRANSITION_PRE_MIN, TRANSITION_POST_MIN = 30, 60
DRIFT_END = {"zen4": "2026-05-02 05:32:00+00", "h100": "2026-03-19 22:43:00+00"}
DRIFT_WEEK_DAYS, DRIFT_GUARD_DAYS = 7, 2
COLUMNS = ["episode_id", "episode_class", "episode_type", "component", "node", "rack", "start_ts", "end_ts", "anchor_ts", "label_confidence",
           "usable_for_fault_eval"]


def episode(episode_class, episode_type, start, end, anchor, confidence, component=None, node=None, rack=None, fault_eval=False):
    return dict(episode_class=episode_class, episode_type=episode_type, component=component, node=node, rack=rack, start_ts=start, end_ts=end,
                anchor_ts=anchor, label_confidence=confidence, usable_for_fault_eval=fault_eval)


def node_index():
    topology = pd.read_csv(MASTER / "topology.csv")
    return {r.node: (r.component, int(r.rack)) for r in topology.itertuples()}


# Class F, every operator facility event over the wider of its reported and observed window. Cooling incidents count as faults.
def facility_episodes(ops):
    return [episode("F", e.event_type, e.window_start_ts, e.window_end_ts, e.start_ts, "confirmed", fault_eval=e.event_type == "cooling_incident")
            for e in ops.itertuples()]


# Class C, confirmed or probable node faults. A node's events less than an hour apart merge into one episode.
def fault_episodes(events, index):
    faults = events[events.fault_label.isin(["fault", "facility_incident"]) & events.label_confidence.isin(["confirmed", "probable"])]
    rows = []
    for node, group in faults.sort_values(["node", "start_ts"]).groupby("node"):
        component, rack = index.get(node, (None, None))
        blocks = [[]]
        for e in group.itertuples():
            if blocks[-1] and e.start_ts - blocks[-1][-1].end_ts > pd.Timedelta(hours=1):
                blocks.append([])
            blocks[-1].append(e)
        for block in blocks:
            first = block[0]
            rows.append(episode("C", first.reason_category, first.start_ts - pd.Timedelta(minutes=FAULT_PRE_MIN),
                                max(e.end_ts for e in block) + pd.Timedelta(minutes=FAULT_POST_MIN), first.start_ts, first.label_confidence,
                                component, node, rack, first.fault_label != "facility_incident"))
    return rows


# Class D, NODE_FAIL jobs blamed on a node, and node days where jobs of at least three users failed far above the fleet rate.
def job_failure_episodes(con, index, events):
    kept, rows = node_fail_attributions(con, events), []
    for node, g in kept[kept.component.notna()].groupby("node"):
        component, rack = index.get(node, (None, None))
        rows.append(episode("D", "node_fail_jobs", g.end_ts.min() - pd.Timedelta(minutes=FAULT_PRE_MIN), g.end_ts.max() + pd.Timedelta(minutes=FAULT_POST_MIN),
                            g.end_ts.min(), "probable", component, node, rack, True))
    concentrated = con.execute(f"""
        with per_node as (select unnest(nodes) node, date_trunc('day', end_ts) d, state in ('FAILED', 'NODE_FAIL') failed, "user"
                          from '{MASTER}/jobs.parquet' where expand and component is not null),
             fleet as (select d, avg(failed::int) fleet_rate from per_node group by 1),
             nd as (select node, d, count(*) n, sum(failed::int) n_failed, count(distinct "user") filter (where failed) users from per_node group by 1, 2)
        select node, d from nd join fleet using (d)
        where n_failed >= 5 and users >= 3 and n_failed::double / n >= 0.8 and n_failed::double / n >= 3 * fleet_rate""").fetchall()
    for node, day in concentrated:
        component, rack = index.get(node, (None, None))
        rows.append(episode("D", "failure_concentration", day, day + pd.Timedelta(days=1), day, "medium", component, node, rack))
    return rows


# Class B, the fleet-wide inlet temperature drift cut into weeks. Weeks within two days of a facility event are left out.
def drift_episodes(ops):
    rows = []
    for c in COMPUTE_COMPONENTS:
        start, stop = pd.Timestamp("2026-01-01", tz="UTC"), pd.Timestamp(DRIFT_END[c])
        while start < stop:
            end = min(start + pd.Timedelta(days=DRIFT_WEEK_DAYS), stop)
            if ops[(ops.window_start_ts - pd.Timedelta(days=DRIFT_GUARD_DAYS) < end) & (ops.window_end_ts > start)].empty:
                rows.append(episode("B", "environmental_drift", start, end, start, "confirmed", c))
            start = end
    return rows


# Class C faults injected in the live campaign, with the exact onset from the campaign logs, and class A peers that ran the same job without a fault.
def campaign_episodes(con, index):
    campaign = pd.read_csv(FAULT_CAMPAIGN)
    ids = ", ".join(str(int(j)) for j in campaign.job_id)
    jobs = {r[0]: r[1] for r in con.execute(f"select job_id, start_ts from '{MASTER}/jobs.parquet' where job_id in ({ids}) and expand").fetchall()}
    rows = []
    for c in campaign.itertuples():
        onset, end = pd.to_datetime(c.onset_utc, utc=True), pd.to_datetime(c.end_utc, utc=True)
        slug = c.fault.lower().replace(" ", "_").replace("-", "_")
        rows.append(episode("C", f"injected_{slug}", onset - pd.Timedelta(minutes=CAMPAIGN_PRE_MIN), end + pd.Timedelta(minutes=CAMPAIGN_POST_MIN), onset,
                            "confirmed", c.component, c.node, index.get(c.node, (None, None))[1], True))
        anchor = pd.Timestamp(jobs[int(c.job_id)]) if jobs.get(int(c.job_id)) is not None else onset
        for peer in (c.peers.split() if isinstance(c.peers, str) else []):
            rows.append(episode("A", "campaign_peer_control", anchor - pd.Timedelta(minutes=TRANSITION_PRE_MIN), anchor + pd.Timedelta(minutes=TRANSITION_POST_MIN),
                                anchor, "high", c.component, peer, index.get(peer, (None, None))[1]))
    return rows
