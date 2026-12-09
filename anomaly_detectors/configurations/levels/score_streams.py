import os
from collections import namedtuple
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch

from anomaly_detectors.data.datasets import detector_root, group_dataset, master_nodes, model_dir
from anomaly_detectors.data.windows import gather_windows, window_validity
from anomaly_detectors.train import DETECTORS
from preprocessing.tables import load_node, x_columns

# The frozen detector scores every window of every node on the recorded telemetry. Invalid windows stay on the grid without a score.
SPANS = {"cpu-partition": ("2026-01-01 00:00:00+00", "2026-08-01 00:00:00+00"),
         "m100": ("2020-06-24 00:00:00+00", "2022-09-29 00:00:00+00")}
CHUNK = 50_000
StreamTask = namedtuple("StreamTask", "dataset group detector seed node threads")


def stream_dir(dataset_name, group, detector, seed):
    return detector_root(dataset_name, group, detector, seed) / "streams" / "natural"


def score_node(task):
    torch.set_num_threads(task.threads)
    dataset = group_dataset(task.dataset, task.group)
    model = DETECTORS[task.detector][0].load_state(model_dir(task.dataset, task.detector, task.seed))
    window = model.config["window"]
    stamps, obs, values = load_node(dataset, task.node, x_columns(dataset), *SPANS[task.dataset])
    valid = window_validity(obs, values, window)[0]
    ends, scores = np.flatnonzero(valid), np.full(len(stamps), np.nan, np.float32)
    for i in range(0, len(ends), CHUNK):
        scores[ends[i:i + CHUNK]] = model.score(gather_windows(values, ends[i:i + CHUNK], window))
    out = stream_dir(task.dataset, task.group, task.detector, task.seed)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / f"{task.node}.{os.getpid()}.parquet"
    pd.DataFrame(dict(timestamp=stamps, score=scores, valid=valid)).to_parquet(tmp, index=False)
    os.replace(tmp, out / f"{task.node}.parquet")


# Score every node of the given groups that has no stream yet.
def main_for(dataset_name, groups, detector, seed, parallel, threads):
    tasks = []
    for g in ([1] if dataset_name == "cpu-partition" else groups):
        folder = stream_dir(dataset_name, g, detector, seed)
        tasks += [StreamTask(dataset_name, g, detector, seed, n, threads) for n in master_nodes(group_dataset(dataset_name, g))
                  if not (folder / f"{n}.parquet").exists()]
    if not tasks:
        return
    with ProcessPoolExecutor(max(1, min(parallel, len(tasks)))) as ex:
        list(ex.map(score_node, tasks, chunksize=1))
