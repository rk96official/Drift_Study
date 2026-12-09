import re

import pandas as pd

from preprocessing.cpu_partition.config import ACCOUNTING_TZ, COMPUTE_COMPONENTS, MASTER, RAW, SLURM_METRIC_TABLES, STAGING, WINDOW

ACCOUNTING_JOBS = f"read_csv('{RAW}/slurm_accounting/jobs.psv', delim='|', header=true, all_varchar=true)"
# An attempt with no end whose time limit ran out this many days before the window end is a stale record, not a running job.
STALE_GRACE_DAYS = 1


# Expand a Slurm host list such as rpc-91-[1-3,5],rpg-93-2 into host names.
def expand_hostlist(hostlist):
    hosts = []
    for group in re.findall(r"[^,\[\]]+(?:\[[^\]]*\])?", hostlist or ""):
        match = re.match(r"(.*?)\[(.*)\]$", group)
        if not match:
            hosts.append(group)
            continue
        for part in match.group(2).split(","):
            first, _, last = part.partition("-")
            hosts += [f"{match.group(1)}{i}" for i in range(int(first), int(last or first) + 1)]
    return hosts


# Slurm time limit in minutes, or None for UNLIMITED and Partition_Limit.
def parse_timelimit_min(text):
    match = re.fullmatch(r"(?:(\d+)-)?(\d+):(\d+)(?::(\d+))?", text.strip()) if isinstance(text, str) else None
    if not match:
        return None
    days, first, second, third = match.groups()
    hours, minutes, seconds = (int(first), int(second), int(third)) if third is not None else (0, int(first), int(second))
    return int(days or 0) * 1440 + hours * 60 + minutes + seconds / 60


# sacct allocations, one row per requeue attempt, with UTC times, expanded node lists and the attempt number.
def load_sacct(con):
    local = lambda col: f"timezone('{ACCOUNTING_TZ}', try_strptime({col}, '%Y-%m-%dT%H:%M:%S'))"
    df = con.execute(f"""
        select cast(JobIDRaw as bigint) as job_id, JobID as job_id_str, "User" as "user", State as sacct_state,
               {local('Start')} as sacct_start_ts, {local('"End"')} as sacct_end_ts, Timelimit as sacct_timelimit, try_cast(NNodes as int) as sacct_nnodes,
               try_cast(NCPUS as int) as sacct_ncpus, NodeList as sacct_nodelist,
               coalesce(try_cast(regexp_extract(AllocTRES, 'gres/gpu=(\\d+)', 1) as double), 0) as sacct_gpus
        from {ACCOUNTING_JOBS} where JobIDRaw <> '' order by job_id, {local('Submit')}, sacct_start_ts""").df()
    df["sacct_nodes"] = df.sacct_nodelist.map(lambda x: expand_hostlist(x) if x and x != "None assigned" else [])
    df["attempt"] = df.groupby("job_id").cumcount() + 1
    df["n_attempts"] = df.groupby("job_id").job_id.transform("size")
    return df


# The monitoring database's job table of every component, with UTC times and node lists.
def load_monster(con):
    epoch = lambda col: f"case when {col} > 0 then to_timestamp({col}) end"
    frames = [con.execute(f"""
        select '{c}' as component, job_id, array_job_id, array_task_id, trim(job_state, '{{}}') as monster_state, nodes as monster_nodelist,
               node_count as monster_nnodes, cpus as monster_ncpus, time_limit as monster_timelimit_min, {epoch('start_time')} as monster_start_ts,
               {epoch('end_time')} as monster_end_ts
        from '{RAW}/{c}/slurm/jobs.parquet'""").df() for c in COMPUTE_COMPONENTS]
    df = pd.concat(frames, ignore_index=True)
    df["monster_nodes"] = df.monster_nodelist.map(lambda x: x.strip("{}").split(",") if x and x != "{}" else [])
    return df


# The monitoring database stores pending array tasks under temporary ids, so they are matched to their sacct id by array job and task.
def remap_array_task_ids(sacct, monster):
    tasks = sacct[sacct.job_id_str.str.contains("_", regex=False)].job_id_str.str.split("_", expand=True)
    key_to_raw = dict(zip(zip(tasks[0].astype(int), pd.to_numeric(tasks[1], errors="coerce")), sacct.loc[tasks.index, "job_id"]))
    monster["monster_job_id"] = monster.job_id
    unknown = ~monster.job_id.isin(sacct.job_id) & (monster.array_job_id > 0)
    remapped = [key_to_raw.get((int(a), int(t))) for a, t in zip(monster.array_job_id[unknown], monster.array_task_id[unknown])]
    monster.loc[unknown, "job_id"] = [r if r is not None else j for r, j in zip(remapped, monster.job_id[unknown])]
    return monster


# Merge the sacct attempts with the monitoring database's job rows and keep, per field, the sacct value when it exists.
def build_job_registry(con):
    sacct, monster = load_sacct(con), load_monster(con)
    monster = remap_array_task_ids(sacct, monster)
    final = sacct[sacct.attempt == sacct.n_attempts]
    merged = final.merge(monster, on="job_id", how="outer", indicator="provenance")
    merged["provenance"] = merged.provenance.map({"both": "both", "left_only": "sacct_only", "right_only": "monster_only"})
    earlier = sacct[sacct.attempt < sacct.n_attempts].assign(provenance="sacct_only")
    jobs = pd.concat([merged, earlier], ignore_index=True)
    for col in ("sacct_nodes", "monster_nodes"):
        jobs[col] = jobs[col].map(lambda x: x if isinstance(x, list) else [])
    jobs["attempt"] = jobs.attempt.fillna(1).astype(int)
    jobs["n_attempts"] = jobs.n_attempts.fillna(1).astype(int)
    for col in ("state", "start_ts", "end_ts", "nnodes", "ncpus"):
        jobs[col] = jobs[f"sacct_{col}"].combine_first(jobs[f"monster_{col}"])
    jobs["nodes"] = [s if s else m for s, m in zip(jobs.sacct_nodes, jobs.monster_nodes)]
    jobs["gpus"] = jobs.sacct_gpus.fillna(0)
    jobs["timelimit_min"] = jobs.sacct_timelimit.map(parse_timelimit_min).combine_first(jobs.monster_timelimit_min.where(jobs.monster_timelimit_min > 0))
    limit_end = jobs.start_ts + pd.to_timedelta(jobs.timelimit_min.fillna(0), unit="min") + pd.Timedelta(days=STALE_GRACE_DAYS)
    jobs["stale_open"] = jobs.end_ts.isna() & jobs.timelimit_min.notna() & (limit_end < pd.Timestamp(WINDOW[1]))
    jobs["expand"] = jobs.start_ts.notna() & (jobs.nodes.map(len) > 0) & (jobs.nnodes > 0) & ~jobs.stale_open
    jobs = jobs.sort_values(["job_id", "attempt"]).reset_index(drop=True)
    MASTER.mkdir(parents=True, exist_ok=True)
    jobs.to_parquet(MASTER / "jobs.parquet", index=False)


# One row per attempt and node for the minute expansion. Attempts still running are closed at the window end.
def register_job_nodes(con):
    jobs = pd.read_parquet(MASTER / "jobs.parquet", columns=["job_id", "start_ts", "end_ts", "nnodes", "ncpus", "gpus", "nodes", "expand"])
    jobs = jobs[jobs.expand]
    jobs["end_known"] = jobs.end_ts.notna()
    jobs["end_ts"] = jobs.end_ts.fillna(pd.Timestamp(WINDOW[1]))
    con.register("job_nodes", jobs.explode("nodes").rename(columns={"nodes": "hostname"}))


# Allocation context of every node minute from the registry, the job count, time-weighted allocations, and the jobs that start and end.
def interval_context_sql(component):
    start, end = WINDOW
    return f"""
        with jobs as (select job_id, hostname, ncpus / nnodes cpus_per_node, gpus / nnodes gpus_per_node, start_ts, end_ts, end_known from job_nodes),
             caps as (select nodeid, hostname from '{RAW}/{component}/public/nodes.parquet'),
             expanded as (select j.*, c.nodeid,
                                 unnest(generate_series(date_trunc('minute', greatest(j.start_ts, timestamptz '{start}')),
                                                        date_trunc('minute', least(j.end_ts, timestamptz '{end}') - interval 1 second), interval 1 minute)) ts
                          from jobs j join caps c using (hostname)
                          where j.end_ts > j.start_ts and j.start_ts < timestamptz '{end}' and j.end_ts > timestamptz '{start}'),
             shares as (select *, epoch(least(end_ts, ts + interval 1 minute) - greatest(start_ts, ts)) / 60.0 as minute_share from expanded)
        select ts as timestamp, nodeid, count(*) active_job_count, sum(cpus_per_node * minute_share) allocated_cpus,
               sum(gpus_per_node * minute_share) allocated_gpus, count(*) filter (where date_trunc('minute', start_ts) = ts) job_start_count_1m,
               count(*) filter (where end_known and date_trunc('minute', end_ts - interval 1 second) = ts) job_end_count_1m,
               string_agg(cast(job_id as varchar), ',' order by job_id) job_ids
        from shares group by 1, 2"""


# The load Slurm reports for every node minute.
def snapshot_context_sql(component):
    tables = [f"(select date_trunc('minute', timestamp) as timestamp, nodeid, avg(value) slurm_{t} from '{RAW}/{component}/slurm/{t}.parquet' group by 1, 2) {t}"
              for t in SLURM_METRIC_TABLES]
    return "select * from " + " full join ".join(tables[:1] + [f"{t} using (timestamp, nodeid)" for t in tables[1:]])


def build_slurm_context(con, component):
    start, end = WINDOW
    STAGING.mkdir(parents=True, exist_ok=True)
    register_job_nodes(con)
    out = STAGING / f"{component}_slurm_context.parquet"
    con.execute(f"""copy (select * from ({interval_context_sql(component)}) iv full join ({snapshot_context_sql(component)}) sn using (timestamp, nodeid)
                          where timestamp >= '{start}' and timestamp < '{end}' order by nodeid, timestamp) to '{out}' (format parquet, compression zstd)""")
