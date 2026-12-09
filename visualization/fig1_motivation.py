import argparse
from multiprocessing import Pool

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from anomaly_detectors.data.datasets import CPU_PARTITION, RESULTS
from evaluation.cpu_streams import WINDOWS_PER_DAY
from evaluation.frozen_burden import SPANS
from preprocessing.tables import master_nodes
from visualization.common import BASELINE, DBL_W, INK, SPEC_COLORS, caption, cpu_dir, cpu_placements, data_dir, save, style_axes

# Fig. 1a shows idle-node fan power and the fixed MLP-AE's alarm episodes per node-day. Fig. 1b shows one late-onset 9 C placement in the test period
# under the fixed model with its calibrated threshold and under monthly retraining that masks its own alarms.
FIGURE = "fig1_motivation"
LINE, THIN = 1.2, 0.8
FLEET_START, AXIS_END, REFERENCE_END = pd.Timestamp("2026-01-01"), pd.Timestamp("2026-10-01"), pd.Timestamp("2026-02-15")
BURDEN = RESULTS / "evaluation" / "cpu-partition" / "frozen_burden" / "daily.csv"
VALIDATION_DAYS = (pd.Timestamp(SPANS[0][1]), pd.Timestamp(SPANS[0][2]))
VALIDATION_STYLE = dict(color=INK, linewidth=THIN, linestyle=(0, (3, 2)))
RETRAIN_STYLE = dict(color=INK, linewidth=1.4, linestyle=(0, (3, 1.5)))
SPAN = "#E6E4DE"
# The example placement is the median refit drop among late-onset placements that blind monthly retraining detects in the week before Sep 1.
FAMILY, RECORDS = "heat7d:9", ["zen4_test_late.json"] + [f"zen4_test_late_rot{r}.json" for r in range(1, 8)]
REFIT, START, END = pd.Timestamp("2026-09-01"), pd.Timestamp("2026-08-08"), pd.Timestamp("2026-10-01")
FROZEN, BLIND, MASKED = "frozen:level_reference", "monthly_blind:fixed", "monthly_filtered:fixed"
DETECTED, WEEK = 0.05, pd.Timedelta(days=7)
RESPONSES = ((FROZEN, "Fixed model,\ncalibrated threshold"), (MASKED, "Retraining without\nflagged windows"))


# Idle minutes and mean fan power of one node per day. A minute is idle with no allocation and CPU usage below 2 %.
def node_idle_fan(node):
    master = pd.read_parquet(CPU_PARTITION.prep / "master" / "zen4" / f"{node}.parquet", columns=["timestamp", "allocated_cpus", "cpuusage", "totalfanpower"])
    master["timestamp"] = master.timestamp.dt.tz_convert("UTC").dt.tz_localize(None).astype("datetime64[us]")
    master = master[(master.timestamp >= FLEET_START) & (master.timestamp < AXIS_END)]
    idle = master[(master.allocated_cpus.fillna(0) <= 0) & (master.cpuusage.fillna(0) < 2)]
    days = idle.groupby(idle.timestamp.dt.floor("D")).agg(idle_minutes=("timestamp", "size"), idle_fan_w=("totalfanpower", "mean"))
    return days.rename_axis("day").reset_index()


# Fleet idle-node fan power per day, the node means weighted by idle minutes. Writes fleet_daily.csv for Fig. 1a.
def write_fleet_daily(workers):
    with Pool(workers) as pool:
        rows = pd.concat(pool.map(node_idle_fan, master_nodes(CPU_PARTITION)), ignore_index=True)
    fan = lambda g: float(np.average(g.idle_fan_w.fillna(g.idle_fan_w.mean()), weights=g.idle_minutes)) if g.idle_minutes.sum() > 0 else np.nan
    daily = rows.groupby("day").apply(fan).rename("idle_fan_w").reset_index()
    daily.to_csv(data_dir() / "fleet_daily.csv", index=False)


def fleet_series():
    daily = pd.read_csv(data_dir() / "fleet_daily.csv")
    daily = daily.assign(day=pd.to_datetime(daily.day)).set_index("day").sort_index()
    frame = pd.DataFrame({"fan": daily.idle_fan_w})
    return frame[frame.index < AXIS_END].rolling(7, min_periods=4).mean()


# Seven-day rolling alarm episodes per node-day of the fixed MLP-AE, and its rate over the validation days.
def burden_series():
    table = pd.read_csv(BURDEN)
    table = table[(table.detector == "mlp_ae") & (table.variant == "all")].assign(day=lambda f: pd.to_datetime(f.day))
    days = table.groupby("day")[["windows", "episodes"]].sum()
    days = days.reindex(pd.date_range(days.index[0], days.index[-1], freq="D"), fill_value=0).rename_axis("day")
    days["node_days"] = days.windows / WINDOWS_PER_DAY
    rolled = days[["episodes", "node_days"]].rolling(7, min_periods=4).sum()
    days["rate_7d"] = rolled.episodes / rolled.node_days.where(rolled.node_days > 0)
    valid = days[(days.index >= VALIDATION_DAYS[0]) & (days.index < VALIDATION_DAYS[1])]
    return days, float(valid.episodes.sum() / valid.node_days.sum())


def onsets():
    return {(r, p["node"]): pd.Timestamp(p["first"]).tz_convert("UTC").tz_localize(None) for r in RECORDS for p in cpu_placements(r)["placements"]}


# Daily fault-attributable share of every late-onset placement, dated by the calendar day of each fault day's midpoint.
def daily_shares():
    folder = cpu_dir("mlp_ae", "test")
    daily, masked = pd.read_parquet(folder / "onset" / "onset_daily.parquet"), pd.read_parquet(folder / "onset_masked" / "onset_daily.parquet")
    daily = pd.concat([daily[daily.spec.isin([FROZEN, BLIND])], masked[masked.spec == MASKED]], ignore_index=True)
    daily = daily[daily.family == FAMILY].dropna(subset=["attr"])
    starts = onsets()
    onset = pd.to_datetime([starts[(r, n)] for r, n in zip(daily.record, daily.node)])
    return daily.assign(date=(onset + pd.to_timedelta(daily.day.to_numpy() + 0.5, unit="D")).floor("D"))


def example(daily):
    blind = daily[daily.spec == BLIND]
    before = blind[(blind.date >= REFIT - WEEK) & (blind.date < REFIT)].groupby(["record", "node"]).attr.mean()
    after = blind[(blind.date >= REFIT) & (blind.date < REFIT + WEEK)].groupby(["record", "node"]).attr.mean()
    table = pd.DataFrame({"before": before, "after": after}).dropna()
    table = table[table.before >= DETECTED].assign(drop=lambda f: f.before - f.after).reset_index().sort_values(["drop", "node"]).reset_index(drop=True)
    pick = table.iloc[len(table) // 2]
    return pick.record, pick.node, onsets()[(pick.record, pick.node)]


def box_legend(ax, handles, loc):
    legend = ax.legend(handles=handles, loc=loc, frameon=True, fancybox=False, edgecolor=BASELINE, facecolor="white", framealpha=1.0, borderaxespad=0.4,
                       handlelength=2.0, handletextpad=0.4, labelspacing=0.3)
    legend.get_frame().set_linewidth(THIN)


def month_axis(ax, fleet):
    style_axes(ax)
    ax.axvspan(fleet.index[0], REFERENCE_END, color=SPAN, zorder=0, linewidth=0)
    ax.set_xlim(fleet.index[0], AXIS_END)
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))


def draw_fan(ax, fleet):
    month_axis(ax, fleet)
    ax.plot(fleet.index, fleet.fan, color=INK, linewidth=LINE)
    ax.set_ylim(0, 1.15 * fleet.fan.max())
    ax.set_ylabel("idle-node fan\npower (W)")
    ax.tick_params(labelbottom=False)


def draw_burden(ax, fleet, burden):
    days, validation = burden
    month_axis(ax, fleet)
    ax.axhline(validation, zorder=1, **VALIDATION_STYLE)
    ax.plot(days.index, days.rate_7d, color=INK, linewidth=LINE, zorder=2)
    ax.set_ylim(0, np.ceil(2 * 1.15 * days.rate_7d.max()) / 2)
    ax.set_ylabel("alarm episodes\nper node-day")
    box_legend(ax, [Line2D([], [], color=INK, linewidth=LINE, label="fixed MLP-AE, 7-day rate"),
                    Line2D([], [], label="validation rate (Feb 10-14)", **VALIDATION_STYLE)], "upper left")


# Daily fault-attributable alarms with the fault-active span shaded and the retraining date dashed. Before onset the share is zero.
def draw_response(ax, shares, onset):
    style_axes(ax)
    ax.axvspan(onset, END, color=SPAN, zorder=0, linewidth=0)
    ax.axvline(REFIT, zorder=3, **RETRAIN_STYLE)
    series = shares.reindex(pd.date_range(START, END - pd.Timedelta(days=1), freq="D"))
    series.loc[series.index < onset.floor("D")] = 0.0
    handles = [Patch(facecolor=SPAN, edgecolor=BASELINE, linewidth=THIN / 2, label="injected fault active")]
    for spec, label in RESPONSES:
        ax.plot(series.index + pd.Timedelta(hours=12), 100 * series[spec].to_numpy(), color=SPEC_COLORS[spec], linewidth=LINE, clip_on=False)
        handles.append(Line2D([], [], color=SPEC_COLORS[spec], linewidth=LINE, label=label))
    handles.append(Line2D([], [], label="retraining date", **RETRAIN_STYLE))
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("fault-attributable alarms (%)")
    ax.set_xlim(START, END)
    ax.xaxis.set_major_locator(mdates.DayLocator(bymonthday=(1, 15)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %-d"))
    box_legend(ax, handles, "upper right")


def make_figure():
    fleet, burden, shares = fleet_series(), burden_series(), daily_shares()
    record_name, node, onset = example(shares)
    own = shares[(shares.record == record_name) & (shares.node == node)].pivot_table(index="date", columns="spec", values="attr")
    fig = plt.figure(figsize=(DBL_W, 2.7))
    grid = fig.add_gridspec(2, 2, height_ratios=[1, 2.6], hspace=0.12, wspace=0.3)
    fan = fig.add_subplot(grid[0, 0])
    alarms, response = fig.add_subplot(grid[1, 0], sharex=fan), fig.add_subplot(grid[:, 1])
    draw_fan(fan, fleet)
    draw_burden(alarms, fleet, burden)
    draw_response(response, own, onset)
    caption(alarms, "a", "Fixed-model alarm burden on production HPC telemetry")
    caption(response, "b", "Persistent-fault visibility after retraining")
    save(fig, FIGURE)


def main():
    parser = argparse.ArgumentParser(description="data step of Fig. 1a, the fleet's daily idle-node fan power")
    parser.add_argument("--workers", type=int, default=16)
    write_fleet_daily(parser.parse_args().workers)


if __name__ == "__main__":
    main()
