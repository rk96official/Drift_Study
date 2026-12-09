import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from anomaly_detectors.data.datasets import M100
from preprocessing.sensor_checks import constant_age, steps, thresholds_path
from preprocessing.tables import load_node, x_columns

# Sensor check thresholds of M100 on its 15 min rows, fitted on the usable reference rows of the development group. Per channel and alpha the flatline
# length is the shortest one flagging at most alpha of the rows on 90 % of nodes, and the rate limit is the 1 - alpha quantile of the steps.
ALPHAS, NODE_Q = (1e-3, 1e-4, 1e-5, 1e-6), 0.9
FLAT_GRID = (2, 4, 8, 16, 32, 48, 96, 192, 384, 672, 1344)


def utc(literal):
    stamp = pd.Timestamp(literal)
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


# Usable rows observed per channel, the rows at each flatline age and the steps of one development-group node.
def reference_task(task):
    node, channels, mask = task
    stamps, _, values = load_node(M100, node, channels, *(utc(t) for t in M100.reference))
    usable = np.isin(stamps.astype("datetime64[ns]"), mask)
    age = constant_age(values)[usable]
    return np.isfinite(values[usable]).sum(axis=0), np.stack([(age >= f).sum(axis=0) for f in FLAT_GRID]), steps(values)[usable]


def main():
    parser = argparse.ArgumentParser(description="M100 sensor check thresholds, flatline and rate of change")
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    channels = x_columns(M100)
    mask = pd.read_parquet(M100.prep / "evaluation" / M100.mask_file, columns=["timestamp", "node", "component", "usable_for_reference"])
    mask = mask[mask.usable_for_reference & (mask.component == M100.component)]
    by_node = {n: g.timestamp.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy().astype("datetime64[ns]") for n, g in mask.groupby("node")}
    with ProcessPoolExecutor(args.workers) as ex:
        parts = list(ex.map(reference_task, [(n, channels, m) for n, m in by_node.items()], chunksize=1))
    observed, flat, step = np.stack([p[0] for p in parts]), np.stack([p[1] for p in parts]), np.concatenate([p[2] for p in parts])
    rows = []
    for alpha in ALPHAS:
        for j, channel in enumerate(channels):
            seen = observed[:, j] > 0
            rate = np.quantile(flat[seen, :, j] / observed[seen, None, j], NODE_Q, axis=0) if seen.any() else np.ones(len(FLAT_GRID))
            rows.append(dict(alpha=alpha, channel=channel, flatline_min=next((f for f, r in zip(FLAT_GRID, rate) if r <= alpha), None), active_min=None,
                             rate_max=float(np.nanquantile(step[:, j], 1 - alpha)), reference_rows=int(observed[:, j].sum())))
    path = thresholds_path("m100")
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


if __name__ == "__main__":
    main()
