import numpy as np
import pandas as pd

from visualization.common import DETECTORS, VISUALIZATION, cpu_dir

# Table 4 holds the CPU test burden and silent fault-days at the saved settings, fixed frozen as values and every other row as its change from fixed frozen.
# Table 5 holds the silent fault-days of the seven-day 9 C ramp with background episodes matched to 1.5 times trailing frozen.
FAMILY, TARGET, REFERENCE = "heat7dk9", 1.5, "frozen_fixed"
CELLS = (("mlp_ae", "development"), ("mlp_ae", "test"), ("gru", "development"), ("gru", "test"))
SAVED = (("CANDI", "candi_tuned"), ("Monthly, all data", "monthly_all_data"), ("Drift-triggered", "drift_triggered"), ("M2N2", "m2n2_tuned"),
         ("Shared", "screened_shared"), ("Local", "screened_local"))
MATCHED = (("Fixed frozen", "frozen:fixed"), ("Trailing frozen", "frozen:own_trailing"), ("Calibrated frozen", "frozen:level_reference"),
           ("Local", "node_local_screened:adaptive_level"), ("Local, step scaled by 1/N", "rate_matched:fixed"), ("Shared", "fleet_screened:adaptive_level"),
           ("Monthly, all data", "monthly_blind:fixed"), ("Monthly, self-masked", "monthly_filtered:fixed"), ("Drift-triggered", "monthly_triggered:fixed"),
           ("CANDI", "candi_"), ("M2N2", "m2n2_"), ("Local, fault-excluded", "node_local_clean:adaptive_level"),
           ("Shared, fault-excluded", "fleet_clean:adaptive_level"), ("Monthly, fault-excluded", "monthly_oracle_pert:fixed"))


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


def write_tables():
    out = VISUALIZATION / "tables"
    out.mkdir(exist_ok=True)
    saved_rows().to_csv(out / "table4_saved_settings.csv", index=False)
    matched_rows().to_csv(out / "table5_silent_matched.csv", index=False)
