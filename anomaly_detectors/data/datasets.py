import json
import os
from collections import namedtuple
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
RESULTS = Path(os.getenv("DRIFT_RESULTS", REPO / "results"))
PREPROCESSED = RESULTS / "preprocessing"
MODELS = RESULTS / "anomaly_detectors"
CONFIGURATION_RESULTS = RESULTS / "configurations"
THRESHOLD_QUANTILES = (0.95, 0.99, 0.999)

# How a dataset is split and sampled for training a detector on its reference period.
Dataset = namedtuple(
    "Dataset",
    "name component prep mask_file reference validation_start step_min regime_mix "
    "draw_without_replacement train_windows validation_windows scaler_windows",
)

# The CPU partition reference is 97 % idle, so the training draw is balanced across allocation regimes.
CPU_PARTITION = Dataset(
    "cpu-partition",
    "zen4",
    PREPROCESSED / "cpu-partition",
    "reference_mask.parquet",
    ("2026-01-01 00:00:00+00", "2026-02-14 22:59:00+00"),
    "2026-02-10 00:00:00+00",
    1,
    {"idle": 0.5, "partial": 0.25, "full": 0.25},
    False,
    1_000_000,
    100_000,
    500_000,
)
# M100 trains on the development rack group g1 with one regime drawn without replacement.
M100 = Dataset(
    "m100",
    "m100",
    PREPROCESSED / "m100" / "g1",
    "reference_mask_m100.parquet",
    ("2020-05-01 00:00:00+00", "2020-07-01 00:00:00+00"),
    "2020-06-27 00:00:00+00",
    15,
    {"all": 1.0},
    True,
    1_000_000,
    100_000,
    500_000,
)
DATASETS = {d.name: d for d in (CPU_PARTITION, M100)}


def model_dir(dataset_name, detector, seed):
    return MODELS / dataset_name / f"{detector}_s{seed}"


# Results folder of one detector and seed. M100 adds the rack group.
def detector_root(dataset_name, group, detector, seed):
    return CONFIGURATION_RESULTS / dataset_name / ("" if dataset_name == "cpu-partition" else f"g{group}") / f"{detector}_s{seed}"


# M100 rack groups share the g1 detector but read their own preprocessed tables.
def group_dataset(dataset_name, group):
    base = DATASETS[dataset_name]
    return base if dataset_name == "cpu-partition" else base._replace(prep=PREPROCESSED / "m100" / f"g{group}")


def master_nodes(dataset):
    return sorted(p.stem for p in (dataset.prep / "master" / dataset.component).glob("*.parquet"))


def load_record(dataset, name):
    return json.loads((dataset.prep / "placements" / name).read_text())


def naive_utc_array(series):
    return series.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy()


def naive_utc(literal):
    return pd.Timestamp(literal).tz_convert("UTC").tz_localize(None).to_datetime64()
