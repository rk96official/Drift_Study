import argparse
import json
import os
import time

import numpy as np
import torch

from anomaly_detectors.configurations.selective import le_et_al, memstream
from anomaly_detectors.data.datasets import DATASETS, model_dir
from anomaly_detectors.data.windows import reference_mask, reference_nodes, reference_windows
from anomaly_detectors.mlp_ae.model import SETTINGS, MlpAutoencoder
from preprocessing.injection.placement import x_columns

# Le et al. and MemStream bring their own detectors. Each is fitted once per dataset on a reference draw of 20,000 plus 20,000 windows with
# the MLP-AE scaler.
FIT_WINDOWS, FIT_VALIDATION, SEED = 20_000, 20_000, 0


def fit_method(method, dataset_name, out=None):
    dataset = DATASETS[dataset_name]._replace(train_windows=FIT_WINDOWS, validation_windows=FIT_VALIDATION)
    out, started = out or model_dir(dataset_name, method, SEED), time.perf_counter()
    base_model = MlpAutoencoder.load_state(model_dir(dataset_name, "mlp_ae", SEED))
    channels, mask = x_columns(dataset), reference_mask(dataset)
    sets = reference_windows(
        dataset, reference_nodes(mask), channels, SETTINGS[dataset_name]["window"], np.random.default_rng(SEED), mask, log=lambda line: None
    )
    log = lambda line: print(f"[{method} {dataset_name}] {line.strip()}", flush=True)
    if method == "memstream":
        tau = memstream.fit(sets, base_model.mean, base_model.std, out, log=log)
    else:
        tau = le_et_al.fit(sets, base_model.mean, base_model.std, out, dataset, channels, log=log)
    print(
        json.dumps(dict(method=method, dataset=dataset_name, tau=tau, out=str(out), seconds=round(time.perf_counter() - started))),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description="fit the own detectors of Le et al. and MemStream")
    parser.add_argument("--method", choices=("memstream", "le"), required=True)
    parser.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    parser.add_argument("--out", help="output folder, default results/anomaly_detectors/<dataset>/<method>_s0")
    args = parser.parse_args()
    torch.set_num_threads(int(os.getenv("DRIFT_THREADS", "16")))
    fit_method(args.method, args.dataset, args.out)


if __name__ == "__main__":
    main()
