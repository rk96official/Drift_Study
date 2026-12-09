import csv
import glob
from collections import namedtuple
from pathlib import Path

import pandas as pd

from preprocessing.cpu_partition.config import AUDIT, CHANNEL_CONTRACT_END, COMPUTE_COMPONENTS, MASTER, NODE_GPUS, RACK_IRC, RAW, STAGING, WINDOW
from preprocessing.cpu_partition.sensor_catalog import load_catalog, valid_value_expr

CHANNEL_MIN_FILL = 0.5
NodeSpec = namedtuple("NodeSpec", "nodeid hostname cpus gpus")
# Allocation context columns of the masters, built from the job registry.
CONTEXT_COLUMNS = """active_job_count allocated_cpus allocated_gpus cpu_fraction_allocated gpu_fraction_allocated job_start_count_1m job_end_count_1m
    workload_changed minutes_since_workload_change""".split()


def grid_sql():
    start, end = WINDOW
    return f"select unnest(generate_series(timestamptz '{start}', timestamptz '{end}' - interval 1 minute, interval 1 minute)) as timestamp"


# One pass over every telemetry table that applies the envelopes, names the channels and writes long rows split by node.
def stage_by_node(con, component):
    start, end = WINDOW
    cat = load_catalog(component)
    con.register("sensor_map", cat[["metric", "source", "fqdd", "sensor"]])
    selects = " union all ".join(
        f"select timestamp, nodeid, source, fqdd, {valid_value_expr(m)} as value, '{m}' metric from '{RAW}/{component}/idrac/{m}.parquet'"
        for m in cat.metric.unique())
    con.execute(f"""copy (select date_trunc('minute', l.timestamp) as timestamp, l.nodeid, c.sensor, l.value
                          from ({selects}) l join sensor_map c using (metric, source, fqdd)
                          where l.value is not null and l.timestamp >= '{start}' and l.timestamp < '{end}')
                    to '{STAGING}/{component}' (format parquet, partition_by (nodeid), overwrite, compression zstd)""")


# One node's rows on the minute grid with its Slurm context and the allocation features derived from it.
def build_node_master(con, component, node, sensors):
    quoted = ", ".join(f"'{s}'" for s in sensors)
    n_obs = " + ".join(f'("{s}" is not null)::int' for s in sensors)
    gpu_fraction = f"allocated_gpus / {node.gpus}" if node.gpus else "cast(0 as double)"
    con.execute(f"""copy (
        with grid as ({grid_sql()}),
             wide as (pivot (select timestamp, sensor, value from '{STAGING}/{component}/nodeid={node.nodeid}/*.parquet') on sensor in ({quoted}) using avg(value) group by timestamp),
             ctx as (select * exclude (nodeid) from '{STAGING}/{component}_slurm_context.parquet' where nodeid = {node.nodeid}),
             base as (select g.timestamp, wide.* exclude (timestamp), coalesce(ctx.active_job_count, 0) active_job_count,
                             coalesce(ctx.allocated_cpus, 0) allocated_cpus, coalesce(ctx.allocated_gpus, 0) allocated_gpus,
                             coalesce(ctx.job_start_count_1m, 0) job_start_count_1m, coalesce(ctx.job_end_count_1m, 0) job_end_count_1m, ctx.job_ids,
                             ctx.slurm_cpu_load, ctx.slurm_memory_used, ctx.slurm_memoryusage, {n_obs} idrac_n_obs
                      from grid g left join wide using (timestamp) left join ctx using (timestamp)),
             derived as (select *, allocated_cpus / {node.cpus} cpu_fraction_allocated, {gpu_fraction} as gpu_fraction_allocated,
                             job_start_count_1m + job_end_count_1m > 0 as workload_changed,
                             date_diff('minute', max(case when job_start_count_1m + job_end_count_1m > 0 then timestamp end) over past, timestamp)
                             as minutes_since_workload_change
                         from base window past as (order by timestamp rows between unbounded preceding and current row))
        select timestamp, '{node.hostname}' node, * exclude (timestamp) from derived order by timestamp)
        to '{MASTER / component / f"{node.hostname}.parquet"}' (format parquet, compression zstd)""")


# Role of every master column, X for telemetry, C for allocation context, id or quality.
def write_column_roles(component, cat):
    rows = [("timestamp", "key", "grid", ""), ("node", "key", "public.nodes", "")]
    rows += [(r.sensor, "X", f"idrac.{r.metric}", r.units) for r in cat.itertuples()]
    rows += [(f"slurm_{t}", "X", f"slurm.{t}", "Slurm-observed load") for t in ("cpu_load", "memory_used", "memoryusage")]
    rows += [(c, "C", "jobs registry", "") for c in CONTEXT_COLUMNS]
    rows += [("job_ids", "id", "jobs registry", "job ids touching the minute"), ("idrac_n_obs", "quality", "derived", "telemetry channels present")]
    pd.DataFrame(rows, columns=["column", "role", "source", "units_or_note"]).to_csv(MASTER / f"{component}_columns.csv", index=False)


def build_masters(con, component, nodes=None):
    (MASTER / component).mkdir(parents=True, exist_ok=True)
    cat = load_catalog(component)
    specs = {nodeid: NodeSpec(nodeid, hostname, cpus, NODE_GPUS[component]) for nodeid, hostname, cpus in con.execute(
        f"select nodeid, hostname, logicalprocessorcount from '{RAW}/{component}/public/nodes.parquet'").fetchall()}
    for nodeid in sorted(int(Path(p).name.split("=")[1]) for p in glob.glob(f"{STAGING}/{component}/nodeid=*")):
        if not nodes or specs[nodeid].hostname in nodes:
            build_node_master(con, component, specs[nodeid], list(cat.sensor))
    write_column_roles(component, cat)


# Rack number in a host name, so rpc-91-3 gives 91.
def rack_of(hostname):
    return int(hostname.split("-")[1])


# Every compute node with its rack, the rack's power units and the in-row cooler in front of it.
def write_topology(con):
    rack_pdus = {}
    for (unit,) in con.execute(f"select hostname from '{RAW}/infra/public/nodes.parquet' where hostname like 'pdu-%' order by 1").fetchall():
        rack_pdus.setdefault(rack_of(unit), []).append(unit)
    rows = [(component, host, rack_of(host), " ".join(rack_pdus.get(rack_of(host), [])), RACK_IRC.get(rack_of(host)))
            for component in COMPUTE_COMPONENTS
            for (host,) in con.execute(f"select hostname from '{RAW}/{component}/public/nodes.parquet' order by nodeid").fetchall()]
    pd.DataFrame(rows, columns=["component", "node", "rack", "pdus", "irc"]).to_csv(MASTER / "topology.csv", index=False)


# Fill of every channel by month over the minutes with any telemetry. A channel stays when at least half its minutes are filled in every
# month before CHANNEL_CONTRACT_END.
def build_channel_availability(con):
    for component in COMPUTE_COMPONENTS:
        with open(MASTER / f"{component}_columns.csv") as handle:
            channels = [r["column"] for r in csv.DictReader(handle) if r["role"] == "X"]
        fills = ", ".join(f'count("{c}") / count(*) "{c}"' for c in channels)
        monthly = con.execute(f"""select strftime(timestamp, '%Y-%m') ym, {fills} from read_parquet('{MASTER}/{component}/*.parquet', union_by_name=true)
                                  where idrac_n_obs > 0 group by 1 order by 1""").df().set_index("ym").T
        monthly.index.name = "channel"
        monthly["min_month_fill"] = monthly[[m for m in monthly.columns if m < CHANNEL_CONTRACT_END[:7]]].min(axis=1)
        monthly["stream_long"] = monthly.min_month_fill >= CHANNEL_MIN_FILL
        monthly.round(4).to_csv(AUDIT / f"{component}_channel_availability.csv")
