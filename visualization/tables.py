import numpy as np
import pandas as pd

from anomaly_detectors.data.datasets import RESULTS
from visualization.common import DETECTORS, VISUALIZATION, cpu_dir

# Table 4 holds the CPU test burden and silent fault-days at the saved settings, fixed frozen as values and every other row as its change from fixed frozen.
# Table 5 holds the silent fault-days of the seven-day 9 C ramp with background episodes matched to 1.5 times trailing frozen.
# Tables 6 to 9 hold the seed and learning-rate sensitivity, the M100 temperature changes and the silence after first detection.
FAMILY, TARGET, REFERENCE = "heat7dk9", 1.5, "frozen_fixed"
CELLS = (("mlp_ae", "development"), ("mlp_ae", "test"), ("gru", "development"), ("gru", "test"))
SAVED = (("CANDI", "candi_tuned"), ("Monthly, all data", "monthly_all_data"), ("Drift-triggered", "drift_triggered"), ("M2N2", "m2n2_tuned"),
         ("Shared", "screened_shared"), ("Local", "screened_local"))
MATCHED = (("Fixed frozen", "frozen:fixed"), ("Trailing frozen", "frozen:own_trailing"), ("Calibrated frozen", "frozen:level_reference"),
           ("Local", "node_local_screened:adaptive_level"), ("Local, step scaled by 1/N", "rate_matched:fixed"), ("Shared", "fleet_screened:adaptive_level"),
           ("Monthly, all data", "monthly_blind:fixed"), ("Monthly, self-masked", "monthly_filtered:fixed"), ("Drift-triggered", "monthly_triggered:fixed"),
           ("CANDI", "candi_"), ("M2N2", "m2n2_"), ("Local, fault-excluded", "node_local_clean:adaptive_level"),
           ("Shared, fault-excluded", "fleet_clean:adaptive_level"), ("Monthly, fault-excluded", "monthly_oracle_pert:fixed"))
CPU_READS, M100_READS = RESULTS / "evaluation" / "cpu-partition", RESULTS / "evaluation" / "m100"
LEARNING_RATE_ROWS = (*((f"Local, rate {lr:g}", f"Local, lr {lr:g}") for lr in (0.1, 0.03, 0.01, 0.003, 0.001)),
                      ("Local, step scaled by 1/N", "Local, step scaled by 1/N"), ("Calibrated frozen", "Calibrated frozen"),
                      ("Trailing frozen", "Trailing frozen"), ("Fixed frozen", "Fixed frozen"))
CHANGE_ROWS = (("Unmodified", "no fault", "onset"), ("Unmodified", "no fault", "day 7"), ("Nagios event", "Nagios event", "onset"))
INJECTED_ROWS = (("Seven-day thermal ramp", "heat7d:9", "day 7"), ("28-day thermal ramp", "heat28d:9", "day 7"), ("Offset", "offset:2", "day 7"),
                 ("Six-hour ramp", "ramp:2", "onset"), ("Six-hour ramp", "ramp:2", "day 7"), ("Stuck", "stuck:0", "day 7"),
                 ("Variance", "variance:2", "day 7"), ("Correlation break", "corr_break:0", "day 7"))


# Table 4 rows with the episodes per node-day and the silent share of each detector, each value with its 95 % interval.
def saved_rows():
    out = [dict(configuration="Fixed frozen")] + [dict(configuration=label) for label, _ in SAVED]
    for det, _ in DETECTORS:
        folder = cpu_dir(det, "test") / "heat9" / "replay_settings_extended"
        fixed = pd.read_csv(folder / "summary.csv").set_index("config").loc[REFERENCE]
        pairs = pd.read_csv(folder / "pairs.csv")
        pairs = pairs[pairs.versus == REFERENCE].set_index(["config", "coordinate"])
        for measure in ("burden", "silent"):
            out[0].update({f"{det}_{measure}": fixed[measure], f"{det}_{measure}_lo": fixed[f"{measure}_lo"], f"{det}_{measure}_hi": fixed[f"{measure}_hi"]})
            for row, (_, key) in zip(out[1:], SAVED):
                p = pairs.loc[(key, measure)]
                row.update({f"{det}_{measure}": p["mean"], f"{det}_{measure}_lo": p.lo95, f"{det}_{measure}_hi": p.hi95})
    return pd.DataFrame(out)


# Matched rows of one detector and period from the screened read and the read of the published methods.
def retention_cell(detector, period):
    base = cpu_dir(detector, period) / "heat9"
    frames = [pd.read_csv(base / "screened" / "extras" / "retention_by_family.csv")]
    frames += [pd.read_csv(p) for p in sorted((base / "tuned").rglob("retention_by_family.csv"))]
    t = pd.concat(frames, ignore_index=True)
    return t[(t.family == FAMILY) & (t.subset == "all") & (t.match == "episodes") & np.isclose(t.target, TARGET)]


# A published method has one setting selected on development data, the fixed-threshold spec that is not its default.
def spec_in(table, spec):
    if spec.endswith("_"):
        return sorted(s for s in table.spec.unique() if s.startswith(spec) and s.endswith(":fixed") and s != f"{spec.rstrip('_')}:fixed")[0]
    return spec


# Silent share of a spec, from its own row when it has one, else from its paired row.
def silent_of(table, spec):
    return 100 * table[table.spec == spec].sort_values("versus", na_position="first").silent_common.iloc[0]


# Table 5 rows with the silent share of every configuration in each detector and period.
def matched_rows():
    cells = {f"{det}_{period}": retention_cell(det, period) for det, period in CELLS}
    return pd.DataFrame([dict(configuration=label, **{key: silent_of(table, spec_in(table, spec)) for key, table in cells.items()}) for label, spec in MATCHED])


# Table 6 rows with Local minus calibrated frozen in silent fault-days per training seed, in percentage points with the 95 % interval.
def seed_rows():
    t = pd.read_csv(CPU_READS / "seeds" / "seeds.csv").query("subset == 'all'")
    out = []
    for seed, g in t.groupby("seed"):
        row = dict(seed=seed)
        for r in g.itertuples():
            row.update({f"{r.detector}_{r.period}": 100 * r.difference, f"{r.detector}_{r.period}_lo": 100 * r.lo95, f"{r.detector}_{r.period}_hi": 100 * r.hi95})
        out.append(row)
    return pd.DataFrame(out)


# Table 7 rows with silent fault-days and the fixed-threshold crossing ratio of every learning rate and reference.
def learning_rate_rows():
    t = pd.read_csv(CPU_READS / "learning_rate" / "learning_rate.csv").set_index(["label", "detector", "period"])
    return pd.DataFrame([dict(configuration=name, **{f"{det}_{period}_silent": 100 * t.loc[(label, det, period), "silent"] for det, period in CELLS},
                              **{f"{det}_{period}_crossing": t.loc[(label, det, period), "drift_tracking"] for det, period in CELLS})
                         for name, label in LEARNING_RATE_ROWS])


# Table 8 rows with the size of mean core temperature changes on M100, against the seven days before onset or against the original window.
def temperature_rows():
    t = pd.read_csv(M100_READS / "temperature_changes" / "summary.csv").set_index(["source", "window"])
    out = [dict(group="Change from the seven-day baseline", source=name, window=window, median_c=t.loc[(key, window), "core_mean_c_median"],
                p90_c=t.loc[(key, window), "core_mean_c_p90"], median_sd=t.loc[(key, window), "core_mean_z_median"]) for name, key, window in CHANGE_ROWS]
    out += [dict(group="Injected change relative to the original window", source=name, window=window,
                 median_c=t.loc[(key, window), "effect_core_mean_c_median"], p90_c=np.nan, median_sd=t.loc[(key, window), "effect_core_mean_z_median"])
            for name, key, window in INJECTED_ROWS]
    return pd.DataFrame(out).replace({"window": {"onset": "Onset", "day 7": "Day 7"}})


# Table 9 rows with the longest silent stretch after both configurations first detected the fault, and the median paired difference.
def after_detection_rows():
    t = pd.read_csv(CPU_READS / "after_detection" / "summary.csv").set_index(["detector", "period"])
    return pd.DataFrame([dict(detector=det, period=period, placements=int(r.both_detected - r.zero_follow_up), calibrated_frozen=r.frozen_longest_median,
                              local=r.local_longest_median, difference=r.longest_median_difference, lo=r.longest_median_lo95, hi=r.longest_median_hi95)
                         for det, period in CELLS for r in [t.loc[(det, period)]]])


def write_tables():
    out = VISUALIZATION / "tables"
    out.mkdir(exist_ok=True)
    saved_rows().to_csv(out / "table4_saved_settings.csv", index=False)
    matched_rows().to_csv(out / "table5_silent_matched.csv", index=False)
    seed_rows().to_csv(out / "table6_training_seeds.csv", index=False)
    learning_rate_rows().to_csv(out / "table7_learning_rate.csv", index=False)
    temperature_rows().to_csv(out / "table8_m100_temperature.csv", index=False)
    after_detection_rows().to_csv(out / "table9_after_detection.csv", index=False)
