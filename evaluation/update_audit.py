import argparse

import pandas as pd

from anomaly_detectors.data.datasets import RESULTS
from runs.cpu_partition import PERIODS, case
from runs.update_audit import FAMILIES, VARIANTS, audit_dir

# An update at hour h absorbs the fault when it lowers the alarms on the fault rows of hour h + 1, strongly when by at least STRONG, and
# raises it when it adds alarms there.
STRONG = 0.10
DEST = RESULTS / "evaluation" / "cpu-partition" / "update_audit"


# Update rows of every audited case of a detector, empty when nothing is written yet.
def load(detector, seed, smoke):
    parts = []
    for family in FAMILIES:
        for variant in VARIANTS:
            for record in PERIODS["development"]:
                c = case(detector, seed, record, "node_local", family, variant, 1)
                c.smoke = smoke
                folder = audit_dir(c)
                if (folder / "summary.json").exists():
                    labels = pd.read_parquet(folder / "labels.parquet")
                    checks = pd.read_parquet(folder / "checks.parquet", columns=["node", "hour"]).assign(checked=True)
                    frame = checks.merge(labels, on=["node", "hour"], how="outer") if len(labels) else checks
                    parts.append(frame.assign(detector=detector, family=family, variant=variant, unit=record + "/" + frame.node))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


# Counts of updates that see fault rows, and of those that absorb, raise or strongly absorb the fault.
def summary(f):
    rows = f.fault_rows.fillna(0) if "fault_rows" in f else pd.Series(0, index=f.index)
    d_h = (f.fault_alarms_before - f.fault_alarms_after) / rows.clip(lower=1)
    cand = rows > 0
    absorbing, raising = int((cand & (d_h > 0)).sum()), int((cand & (d_h < 0)).sum())
    return dict(units=f.unit.nunique(), updates=int(f.checked.fillna(False).astype(bool).sum()), candidates=int(cand.sum()),
                unchanged=int((cand & (d_h == 0)).sum()), absorbing=absorbing, raising=raising, strong=int((cand & (d_h >= STRONG)).sum()),
                absorbing_of_changed=absorbing / max(absorbing + raising, 1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="counts of absorbing and raising Local updates under the 9 C ramps")
    parser.add_argument("--detectors", default="mlp_ae,gru")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    rows = []
    for detector in args.detectors.split(","):
        f = load(detector, args.seed, args.smoke)
        for variant, g in (f.groupby("variant") if len(f) else ()):
            rows += [dict(detector=detector, variant=variant, family=name, **summary(h)) for name, h in [("heat 7d + 28d", g), *g.groupby("family")]]
    DEST.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(DEST / f"summary{'_smoke' if args.smoke else ''}.csv", index=False)
