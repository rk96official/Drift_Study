import numpy as np
import pandas as pd

from anomaly_detectors.data.datasets import RESULTS
from evaluation.cpu_retention import summaries
from evaluation.cpu_rotations import FR, PERIODS, read_dir
from evaluation.cpu_streams import NL, label_of
from runs.cpu_partition_extras import HEAT

# Silent fault-days at a 3, 6 and 9 C rise over 7 and 28 days, development period seed 0, alarm episodes matched at 1.5 times trailing
# frozen, with the paired difference from calibrated frozen.
SPECS = (FR, "frozen_screened:level_reference", NL, "node_local_screened:adaptive_level", "fleet_screened:adaptive_level",
         "node_local_clean:adaptive_level")
TARGET = 1.5
OUT = RESULTS / "evaluation" / "heat_dose"


# Silent shares of one detector for every heat ramp and spec, on all and on visible placements.
def silence(detector, rng):
    rows, records = pd.read_parquet(read_dir(detector, 0, "development") / "heat" / "screened" / "retention_rows.parquet"), PERIODS["development"][2]
    out = []
    for inject in HEAT:
        label, days, rise = label_of(inject), int(inject.split("d:")[0].removeprefix("heat")), int(inject.split(":")[1])
        table = summaries(rows[rows.family == label], records, rng)
        keep = (table.match == "episodes") & np.isclose(table.target, TARGET) & table.spec.isin(SPECS)
        out.append(table[keep].assign(detector=detector, ramp_days=days, rise_c=rise))
    return pd.concat(out, ignore_index=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    pd.concat([silence(d, rng) for d in ("mlp_ae", "gru")], ignore_index=True).to_csv(OUT / "dose_silence.csv", index=False)
