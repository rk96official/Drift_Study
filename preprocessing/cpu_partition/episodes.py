import pandas as pd

from preprocessing.cpu_partition.config import COMPUTE_COMPONENTS, EVALUATION, MASTER, RAW, WINDOW
from preprocessing.cpu_partition.record_episodes import (COLUMNS, TRANSITION_POST_MIN, TRANSITION_PRE_MIN, campaign_episodes, drift_episodes, episode,
                                                         facility_episodes, fault_episodes, job_failure_episodes, node_index)

COVERAGE_MIN = 0.9
INLET, CPU, FAN = "temperaturereading__systemboardinlettemp", "temperaturereading__cpu1temp", "rpmreading__fanembedded1a__fan"
# Hour-to-hour shifts are scaled per node with floors of 10 W, 100 rpm and 1 C and kept when they move at least 25 W, 300 rpm or 2 C.
MAD_FLOOR, MIN_SHIFT = (10.0, 100.0, 1.0), (25.0, 300.0, 2.0)
SHIFT_Z, SHIFT_PER_MONTH, SHIFT_PER_NODE_MONTH = 5.0, 60, 3


# Workload changes with at least 30 quiet minutes before and none in the 60 after, with the mean allocation, coverage and inlet on each side.
def transition_sql(component):
    start, end = WINDOW
    pre = "partition by node order by timestamp rows between 30 preceding and 1 preceding"
    post = "partition by node order by timestamp rows between 1 following and 60 following"
    sides = [("cpus", "allocated_cpus"), ("gpus", "allocated_gpus"), ("coverage", "(idrac_n_obs > 0)::int"), ("inlet_c", INLET)]
    aggs = ", ".join(f"avg({c}) over pre as pre_{n}, avg({c}) over post as post_{n}" for n, c in sides)
    return f"""
        with m as (select node, timestamp, workload_changed, minutes_since_workload_change, job_ids, allocated_cpus, allocated_gpus, idrac_n_obs, {INLET}
                   from read_parquet('{MASTER}/{component}/*.parquet', union_by_name=true)),
             w as (select node, timestamp, workload_changed, job_ids, sum(workload_changed::int) over post as changes_after,
                          lag(minutes_since_workload_change) over (partition by node order by timestamp) as quiet_before,
                          lag(job_ids) over (partition by node order by timestamp) as job_ids_prev, {aggs}
                   from m window pre as ({pre}), post as ({post}))
        select node, timestamp as anchor_ts, job_ids, job_ids_prev, pre_cpus, post_cpus, pre_gpus, post_gpus, pre_inlet_c, post_inlet_c
        from w where workload_changed and coalesce(quiet_before, {TRANSITION_PRE_MIN}) >= {TRANSITION_PRE_MIN} and changes_after = 0
              and timestamp >= timestamptz '{start}' + interval {TRANSITION_PRE_MIN} minute
              and timestamp < timestamptz '{end}' - interval {TRANSITION_POST_MIN} minute
              and pre_coverage >= {COVERAGE_MIN} and post_coverage >= {COVERAGE_MIN}"""


# Hour-to-hour shifts of power, fan speed and CPU temperature rise while the node's allocation and inlet stay steady, scaled per node.
def stable_shift_sql(component):
    return f"""
        with h as (select node, date_trunc('hour', timestamp) hour_ts, sum(workload_changed::int) changes, avg(allocated_cpus) cpus,
                          avg((idrac_n_obs > 0)::int) coverage, avg(systeminputpower) power_w, avg({FAN}) fan_rpm, avg({CPU} - {INLET}) cpu_rise_c,
                          avg({INLET}) inlet_c
                   from read_parquet('{MASTER}/{component}/*.parquet', union_by_name=true) group by 1, 2),
             s as (select *, lag(changes) over w as prev_changes, lead(changes) over w as next_changes, lag(cpus) over w as prev_cpus,
                          lag(coverage) over w as prev_coverage, lag(inlet_c) over w as prev_inlet_c,
                          power_w - lag(power_w) over w as d_power_w, fan_rpm - lag(fan_rpm) over w as d_fan_rpm,
                          cpu_rise_c - lag(cpu_rise_c) over w as d_cpu_rise_c, lead(power_w) over w as next_power_w, lead(fan_rpm) over w as next_fan_rpm,
                          lead(cpu_rise_c) over w as next_cpu_rise_c
                   from h window w as (partition by node order by hour_ts)),
             stable as (select * from s where changes = 0 and prev_changes = 0 and next_changes = 0 and abs(cpus - prev_cpus) < 1e-6
                                          and coverage >= {COVERAGE_MIN} and prev_coverage >= {COVERAGE_MIN}
                                          and (inlet_c is null or prev_inlet_c is null or abs(inlet_c - prev_inlet_c) < 0.5)),
             center as (select node, median(d_power_w) med_power, median(d_fan_rpm) med_fan, median(d_cpu_rise_c) med_rise from stable group by 1),
             scale as (select node, greatest(1.4826 * median(abs(d_power_w - med_power)), {MAD_FLOOR[0]}) mad_power,
                              greatest(1.4826 * median(abs(d_fan_rpm - med_fan)), {MAD_FLOOR[1]}) mad_fan,
                              greatest(1.4826 * median(abs(d_cpu_rise_c - med_rise)), {MAD_FLOOR[2]}) mad_rise
                       from stable join center using (node) group by 1)
        select node, hour_ts as anchor_ts, cpus, d_power_w / nullif(mad_power, 0) as z_power, d_fan_rpm / nullif(mad_fan, 0) as z_fan,
               d_cpu_rise_c / nullif(mad_rise, 0) as z_rise, abs(next_power_w - power_w) < 0.5 * abs(d_power_w) as persists_power,
               abs(next_fan_rpm - fan_rpm) < 0.5 * abs(d_fan_rpm) as persists_fan, abs(next_cpu_rise_c - cpu_rise_c) < 0.5 * abs(d_cpu_rise_c) as persists_rise
        from stable join scale using (node)
        where abs(d_power_w) >= {MIN_SHIFT[0]} or abs(d_fan_rpm) >= {MIN_SHIFT[1]} or abs(d_cpu_rise_c) >= {MIN_SHIFT[2]}"""


# True when an event of the node or a cluster-wide facility window overlaps [start, end].
def overlaps(events, ops, node, start, end):
    own = events[events.node == node]
    return bool(((own.start_ts < end) & (own.end_ts > start)).any() or ((ops.exclude_start_ts < end) & (ops.exclude_end_ts > start)).any())


# True for a transition when every job that starts or ends at its minute completed.
def job_outcomes(con, cand):
    if cand.empty:
        return []
    con.register("cand", cand[["node", "anchor_ts", "job_ids", "job_ids_prev"]])
    rows = con.execute(f"""
        with ids as (select node, anchor_ts, unnest(list_distinct(string_split(coalesce(job_ids, ''), ',') || string_split(coalesce(job_ids_prev, ''), ','))) job_id
                     from cand)
        select node, anchor_ts, bool_and(j.state = 'COMPLETED') from ids join '{MASTER}/jobs.parquet' j on j.job_id = try_cast(ids.job_id as bigint)
        where ids.job_id <> '' and (date_trunc('minute', j.start_ts) = ids.anchor_ts or date_trunc('minute', j.end_ts - interval 1 second) = ids.anchor_ts)
        group by 1, 2""").fetchall()
    done = {(node, pd.Timestamp(ts).value): ok for node, ts, ok in rows}
    return [done.get((r.node, pd.Timestamp(r.anchor_ts).value), False) for r in cand.itertuples()]


# Class A, workload transitions that move at least a quarter of the cpus or one GPU at a steady inlet and touch no node or facility event.
def transition_episodes(con, index, events, ops):
    rows = []
    for component in COMPUTE_COMPONENTS:
        cpus = con.execute(f"select max(logicalprocessorcount) from '{RAW}/{component}/public/nodes.parquet'").fetchone()[0]
        cand = con.execute(transition_sql(component)).df()
        cand = cand[((cand.post_cpus - cand.pre_cpus).abs() >= 0.25 * cpus) | ((cand.post_gpus - cand.pre_gpus).abs() >= 1)]
        cand = cand[cand.pre_inlet_c.isna() | cand.post_inlet_c.isna() | ((cand.post_inlet_c - cand.pre_inlet_c).abs() < 1.0)]
        window = pd.Timedelta(minutes=TRANSITION_PRE_MIN), pd.Timedelta(minutes=TRANSITION_POST_MIN)
        cand = cand[[not overlaps(events, ops, r.node, r.anchor_ts - window[0], r.anchor_ts + window[1]) for r in cand.itertuples()]]
        for r, completed in zip(cand.itertuples(), job_outcomes(con, cand)):
            rows.append(episode("A", "workload_transition", r.anchor_ts - window[0], r.anchor_ts + window[1], r.anchor_ts, "high" if completed else "medium",
                                component, r.node, index.get(r.node, (None, None))[1]))
    return rows


# Classes E and G, persistent shifts of at least SHIFT_Z outside facility windows and drains. Idle-node shifts keep at most 3 per node and month and
# 60 per month across both partitions, and shifts inside an allocation at most 3 per node and month.
def shift_episodes(con, index, ops):
    s = pd.concat([con.execute(stable_shift_sql(c)).df().assign(component=c) for c in COMPUTE_COMPONENTS], ignore_index=True)
    s["z_max"] = s[["z_power", "z_fan", "z_rise"]].abs().max(axis=1)
    s = s[(s.z_max >= SHIFT_Z) & (s.persists_power | s.persists_fan | s.persists_rise)].sort_values("z_max", ascending=False)
    drained = pd.read_parquet(EVALUATION / "facility_node_windows.parquet")
    keep = [not ((ops.exclude_start_ts <= t) & (ops.exclude_end_ts >= t)).any() and not ((drained.node == n) & (drained.start_ts <= t) & (drained.end_ts >= t)).any()
            for n, t in zip(s.node, s.anchor_ts)]
    s = s[keep].assign(month=lambda f: f.anchor_ts.dt.strftime("%Y-%m"))
    idle = s[s.cpus == 0].groupby(["node", "month"]).head(SHIFT_PER_NODE_MONTH).groupby("month").head(SHIFT_PER_MONTH)
    allocated = s[s.cpus > 0].groupby(["node", "month"]).head(SHIFT_PER_NODE_MONTH)
    hour = pd.Timedelta(hours=1)
    return [episode(cls, kind, r.anchor_ts - hour, r.anchor_ts + 2 * hour, r.anchor_ts, "low", r.component, r.node, index.get(r.node, (None, None))[1])
            for cls, kind, part in (("E", "unexplained_shift_candidate", idle), ("G", "within_allocation_shift", allocated)) for r in part.itertuples()]


# Assemble episodes.parquet from every episode class, A to G.
def build_episodes(con):
    events, ops, index = pd.read_parquet(EVALUATION / "node_events.parquet"), pd.read_parquet(EVALUATION / "facility_events.parquet"), node_index()
    rows = facility_episodes(ops) + fault_episodes(events, index) + job_failure_episodes(con, index, events) + drift_episodes(ops) + campaign_episodes(con, index)
    rows += transition_episodes(con, index, events, ops) + shift_episodes(con, index, ops)
    episodes = pd.DataFrame(rows, columns=COLUMNS).sort_values(["episode_class", "start_ts", "node"]).reset_index(drop=True)
    episodes["episode_id"] = [f"{c}{i:05d}" for c, i in zip(episodes.episode_class, episodes.groupby("episode_class").cumcount() + 1)]
    for col in ("start_ts", "end_ts", "anchor_ts"):
        episodes[col] = pd.to_datetime(episodes[col], utc=True)
    episodes.to_parquet(EVALUATION / "episodes.parquet", index=False)
