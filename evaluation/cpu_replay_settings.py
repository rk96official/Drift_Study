import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from evaluation.cpu_monthly import load_case as monthly_case
from evaluation.cpu_rotations import PERIODS, case_folder, cases_dir, read_dir, twin_screen, untwinned_of
from evaluation.cpu_streams import FR_MARGIN, alarm_base, background, base_name, levels_of, log_of, onsets_of, tag_of, tau_of

# Background burden and silent fault-days of the seven-day 9 C ramp at each configuration's own operating setting, seed 0. Sensor check
# flags count as alarms for every configuration.
INJECT = "heat7d:9"
BOOT = 4000
SCREEN_SOURCE = "frozen_screened"
# Key, replayed configuration, alarm rule and margin. CANDI and M2N2 take the setting chosen on development data.
CONFIGS = (("frozen_fixed", "frozen_screened", "fixed", 0.0), ("frozen_trailing", "frozen_screened", "own_trailing", 0.0),
           ("frozen_calibrated", "frozen_screened", "level_reference", FR_MARGIN),
           ("screened_local", "node_local_screened", "adaptive_level", 0.0), ("monthly_self_masked", "monthly_filtered", "fixed", 0.0),
           ("candi_tuned", "candi", "fixed", 0.0), ("screened_shared", "fleet_screened", "adaptive_level", 0.0),
           ("monthly_all_data", "monthly_blind", "fixed", 0.0), ("drift_triggered", "monthly_triggered", "fixed", 0.0),
           ("m2n2_tuned", "m2n2", "fixed", 0.0))
# Shared configurations learn from the whole fleet, so their replay without faults is saved once, under the period's first record.
SHARED = ("fleet", "fleet_screened")
REFERENCE = "frozen_fixed"


# Replay folder of the setting of CANDI or M2N2 chosen on development data.
def tuned_setting(detector, seed, method):
    return json.loads((read_dir(detector, seed, "development") / "tuned" / "selective_points.json").read_text())["primary"][method].split(":")[0]


def replay_record(record, configuration, inject):
    if inject is None and configuration in SHARED:
        return "zen4_test.json" if record.startswith("zen4_test") else "zen4.json"
    return record


# Raw scores and unmodified-window scores of every node, None when the case is missing.
def raw_run(folder, nodes):
    if not (folder / "summary.json").exists():
        return None
    columns = [c for c in ("node", "timestamp", "score", "screened") if c in pq.read_schema(folder / "ledger.parquet").names]
    led = pd.read_parquet(folder / "ledger.parquet", columns=columns, filters=[("node", "in", list(nodes))])
    twin = pd.read_parquet(folder / "twin.parquet", filters=[("node", "in", list(nodes))]) if (folder / "twin.parquet").exists() else None
    out = {}
    for node, g in led.groupby("node"):
        g = g[np.isfinite(g.score.astype(np.float64))].sort_values("timestamp")
        t = g.timestamp.to_numpy().astype("datetime64[m]")
        tw = twin[twin.node == node].set_index("timestamp").twin_score.reindex(pd.to_datetime(t)).to_numpy(np.float64) if twin is not None else None
        out[node] = (t, g.score.to_numpy(np.float64), tw)
    return out


# Streams of one configuration on a record with their log alarm base, inject None giving the replay without faults.
def streams(root, record, configuration, rule, margin, inject, levels):
    folder, nodes = case_folder(root, replay_record(record, configuration, inject), inject, configuration), sorted(onsets_of(record))
    family = inject.split(":")[0] if inject else "natural"
    if configuration.startswith("monthly_"):
        run = monthly_case(folder, nodes)
        return None if run is None else {n: (t, s, tw, bases[rule]) for n, (t, s, tw, bases) in run.items()}
    run = raw_run(folder, nodes)
    if run is None:
        return None
    tau = tau_of(folder)
    return {n: (t, s, tw, alarm_base(rule, s, t, levels.get((base_name(configuration), n, family)), tau, margin)) for n, (t, s, tw) in run.items()}


# Sensor check flags of one replay, taken from the screened frozen replay.
def screen_flags(folder, nodes):
    led = pd.read_parquet(folder / "ledger.parquet", columns=["node", "timestamp", "screened"], filters=[("node", "in", list(nodes))])
    return {n: pd.Series(g.screened.to_numpy(bool), index=pd.to_datetime(g.timestamp.to_numpy().astype("datetime64[m]"))) for n, g in led.groupby("node")}


# Flags at the given minutes, minutes the flags do not cover counting as unflagged.
def flags_at(series, t):
    return np.zeros(len(t), bool) if series is None else series.reindex(pd.to_datetime(t), fill_value=False).to_numpy(bool)


# Fault-days from the first one through the scoring end, the silent ones among them and whether the fault was ever detected.
def fault_days(t, sel, attr):
    days = np.unique(t[sel].astype("datetime64[D]"))
    hit = np.unique(t[sel & attr].astype("datetime64[D]"))
    return len(days), len(days) - len(hit), bool(len(hit))


# Background rate and silent share of every configuration and placement node of one record.
def record_task(task):
    root, record, rotation, configs, live = task
    onsets = onsets_of(record)
    nodes = sorted(onsets)
    family = INJECT.split(":")[0]
    levels = {INJECT: levels_of(root, record, family, tag_of(INJECT)), None: levels_of(root, record, "natural")}
    source = case_folder(root, record, INJECT, SCREEN_SOURCE)
    span = json.loads((source / "summary.json").read_text())
    flags = {INJECT: screen_flags(source, nodes), None: screen_flags(case_folder(root, record, None, SCREEN_SOURCE), nodes)}
    untwinned = untwinned_of(root, record, INJECT)
    rows, admission = [], []
    for key, configuration, rule, margin in configs:
        fault, natural = (streams(root, record, configuration, rule, margin, inj, levels[inj]) for inj in (INJECT, None))
        if fault is None or natural is None:
            continue
        summary = json.loads((case_folder(root, record, INJECT, configuration) / "summary.json").read_text())
        counts = {k: float(summary[k]) if summary.get(k) is not None else np.nan for k in ("windows", "admitted", "updates")}
        admission.append(dict(config=key, record=record, **counts))
        for node in (n for n in nodes if n in fault and n in natural):
            nat_t, nat_s, _, nat_base = natural[node]
            bg = background(nat_t, (log_of(nat_s) > nat_base) | flags_at(flags[None].get(node), nat_t), live)
            t, s, tw, base = fault[node]
            valid = np.isfinite(tw) if tw is not None else np.zeros(len(t), bool)
            sel = (t >= live[0]) & (t < live[1]) & valid & (t >= onsets[node]) & ~np.isin(t, untwinned.get(node, []))
            flag, twin_flag = flags_at(flags[INJECT].get(node), t), flags_at(twin_screen(node, span["seed_start"], span["horizon"]), t)
            ls, lt = log_of(s), log_of(np.where(valid, tw, s) if tw is not None else s)
            days, silent, detected = fault_days(t, sel, ((ls > base) | flag) & ~((lt > base) | twin_flag))
            rows.append(dict(record=record, rotation=rotation, node=node, config=key, burden=bg["episodes"] / bg["node_days"] if bg["node_days"] else np.nan,
                             silent=silent / days if days else np.nan))
    return pd.DataFrame(rows), pd.DataFrame(admission)


# Row positions of each two-stage bootstrap draw, rotations first and then the placements within them.
def draws(rotations, rng):
    groups = [np.flatnonzero(rotations == r) for r in np.unique(rotations)]
    for _ in range(BOOT):
        yield np.concatenate([rng.choice(groups[i], len(groups[i])) for i in rng.integers(0, len(groups), len(groups))])


# Points with 95 % intervals and paired differences from fixed frozen, over the placements every configuration scores.
def summarise(rows, rng):
    wide = rows.pivot_table(index=["rotation", "record", "node"], columns="config", values=["burden", "silent"])
    eligible = wide.dropna()
    configs = list(eligible["burden"].columns)
    burden, silent = eligible["burden"][configs].to_numpy(), 100 * eligible["silent"][configs].to_numpy()
    boot = np.array([np.r_[burden[i].mean(0), silent[i].mean(0)] for i in draws(eligible.index.get_level_values("rotation").to_numpy(), rng)])
    point, n = np.r_[burden.mean(0), silent.mean(0)], len(configs)
    lo, hi = np.percentile(boot, 2.5, axis=0), np.percentile(boot, 97.5, axis=0)
    summary = pd.DataFrame(dict(config=configs, placements=len(eligible), rotations=eligible.index.get_level_values("rotation").nunique(),
                                burden=point[:n], burden_lo=lo[:n], burden_hi=hi[:n], silent=point[n:], silent_lo=lo[n:], silent_hi=hi[n:]))
    pairs = []
    for a, b in [(c, REFERENCE) for c in configs if c != REFERENCE and REFERENCE in configs]:
        i, j = configs.index(a), configs.index(b)
        for offset, coordinate in ((0, "burden"), (n, "silent")):
            d = boot[:, offset + i] - boot[:, offset + j]
            pairs.append(dict(config=a, versus=b, coordinate=coordinate, mean=point[offset + i] - point[offset + j],
                         lo95=float(np.percentile(d, 2.5)), hi95=float(np.percentile(d, 97.5)), share_draws_above=float((d > 0).mean())))
    return summary, pd.DataFrame(pairs)


def main():
    parser = argparse.ArgumentParser(description="burden and silent fault-days at each configuration's operating setting, CPU partition")
    parser.add_argument("--detector", choices=("mlp_ae", "gru"), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--period", choices=sorted(PERIODS), default="test")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    start, end, records = PERIODS[args.period]
    root = cases_dir(args.detector, args.seed)
    out = read_dir(args.detector, args.seed, args.period) / "heat9" / "replay_settings_extended"
    tuned = {method: tuned_setting(args.detector, args.seed, method) for method in ("candi", "m2n2")}
    configs = tuple((k, tuned.get(c, c), r, m) for k, c, r, m in CONFIGS)
    tasks = [(root, record, i, configs, (start, end)) for i, record in enumerate(records)]
    with ProcessPoolExecutor(min(args.workers, len(tasks))) as ex:
        parts = list(ex.map(record_task, tasks, chunksize=1))
    summary, pairs = summarise(pd.concat([p[0] for p in parts if len(p[0])], ignore_index=True), np.random.default_rng(0))
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "summary.csv", index=False)
    pairs.to_csv(out / "pairs.csv", index=False)
    pd.concat([p[1] for p in parts if len(p[1])], ignore_index=True).to_csv(out / "admission.csv", index=False)


if __name__ == "__main__":
    main()
