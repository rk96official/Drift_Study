import csv
import os
from pathlib import Path

import numpy as np
import pandas as pd

# Where the raw datasets and the preprocessed tables live. DRIFT_RESULTS moves every output to another results folder.
REPO = Path(__file__).resolve().parent.parent
DATASETS = REPO / "datasets"
RESULTS = Path(os.getenv("DRIFT_RESULTS", REPO / "results")) / "preprocessing"
CPU_RAW = DATASETS / "cpu-partition" / "raw_repacss_01_09"
CPU_ANNOTATIONS = DATASETS / "cpu-partition" / "annotations"
CPU_OUT = RESULTS / "cpu-partition"
M100_RAW = DATASETS / "m100" / "aggregated" / "extracted"
M100_OUT = RESULTS / "m100"


def master_nodes(fleet):
    return sorted(p.stem for p in (fleet.prep / "master" / fleet.component).glob("*.parquet"))


# Detector channels of a fleet, the telemetry columns that stay present through the whole stream.
def x_columns(fleet):
    with open(fleet.prep / "master" / f"{fleet.component}_columns.csv") as handle:
        telemetry = [r["column"] for r in csv.DictReader(handle) if r["role"] == "X" and r["source"].startswith("idrac.")]
    with open(fleet.prep / "audit" / f"{fleet.component}_channel_availability.csv") as handle:
        present = {r["channel"] for r in csv.DictReader(handle) if r["stream_long"] == "True"}
    return [c for c in telemetry if c in present]


# Timestamps, observation counts and float32 telemetry of one node over [start, end), the whole stream when no bounds are given.
def load_node(fleet, node, channels, start=None, end=None):
    frame = pd.read_parquet(fleet.prep / "master" / fleet.component / f"{node}.parquet", columns=["timestamp", "idrac_n_obs"] + channels)
    if start is not None:
        frame = frame[frame.timestamp >= pd.Timestamp(start)]
    if end is not None:
        frame = frame[frame.timestamp < pd.Timestamp(end)]
    stamps = frame.timestamp.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy()
    return stamps, frame.idrac_n_obs.to_numpy(), frame[channels].to_numpy(dtype=np.float32)
