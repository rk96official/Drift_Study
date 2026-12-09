import re

import duckdb
import pandas as pd

from preprocessing.cpu_partition.config import AUDIT, DUCKDB_MEMORY, DUCKDB_THREADS, ENVELOPES, MASTER_METRICS, MIN_CHANNEL_ROWS, RAW


def connect():
    con = duckdb.connect()
    con.execute(f"SET threads={DUCKDB_THREADS}; SET memory_limit='{DUCKDB_MEMORY}'; SET TimeZone='UTC'")
    return con


def lookup(con, component, table, name_col):
    return dict(con.execute(f"select id, {name_col} from '{RAW}/{component}/public/{table}.parquet'").fetchall())


# SQL that turns readings outside the metric's envelope into missing values.
def valid_value_expr(metric):
    lo, hi = ENVELOPES.get(metric, (None, None))
    bounds = [f"value >= {lo}" if lo is not None else "", f"value <= {hi}" if hi is not None else ""]
    cond = " and ".join(b for b in bounds if b)
    return f"case when {cond} then value end" if cond else "value"


# Column name of a channel, the metric followed by the device and the source when they are needed to tell channels apart.
def column_name(metric, fqdd, source, single_fqdd, multi_source):
    tail = re.sub(r"[^0-9a-zA-Z]", "", fqdd.split("#")[-1]).lower()
    name = metric if single_fqdd else f"{metric}__{tail}"
    return f"{name}__{re.sub(r'[^0-9a-zA-Z]', '', source).lower()}" if multi_source else name


# Save the channel catalog, every channel with its row count, value range, units, the reason a channel is dropped and the column name a kept
# channel gets.
def build_catalog(con, component):
    cat = pd.concat([con.execute(f"""select '{m}' metric, source, fqdd, count(*) "rows", min(value) vmin, max(value) vmax
                                     from '{RAW}/{component}/idrac/{m}.parquet' group by 1, 2, 3 order by 1, 2, 3""").df()
                     for m in MASTER_METRICS[component]], ignore_index=True)
    cat["source_name"] = cat.source.map(lookup(con, component, "source", "source"))
    cat["fqdd_name"] = cat.fqdd.map(lookup(con, component, "fqdd", "fqdd"))
    units = dict(con.execute(f"select lower(metric_id), units from '{RAW}/{component}/public/metrics_definition.parquet'").fetchall())
    cat["units"] = cat.metric.map(units)
    cat["drop_reason"] = ""
    cat.loc[cat.rows < MIN_CHANNEL_ROWS, "drop_reason"] = f"stray channel (<{MIN_CHANNEL_ROWS} rows)"
    cat.loc[(cat.drop_reason == "") & (cat.vmin == cat.vmax), "drop_reason"] = "constant channel"
    kept = cat[cat.drop_reason == ""]
    single_fqdd = kept.groupby("metric").fqdd.nunique().eq(1)
    multi_source = kept.groupby(["metric", "fqdd"]).source.nunique().gt(1)
    cat["sensor"] = ["" if r.drop_reason else column_name(r.metric, r.fqdd_name, r.source_name, single_fqdd[r.metric], multi_source[(r.metric, r.fqdd)])
                     for r in cat.itertuples()]
    AUDIT.mkdir(parents=True, exist_ok=True)
    cat.to_csv(AUDIT / f"{component}_sensor_catalog.csv", index=False)


def load_catalog(component):
    cat = pd.read_csv(AUDIT / f"{component}_sensor_catalog.csv", keep_default_na=False)
    return cat[cat.sensor != ""].reset_index(drop=True)
