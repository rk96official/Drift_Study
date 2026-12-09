import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from anomaly_detectors.data.datasets import DATASETS, THRESHOLD_QUANTILES, model_dir
from anomaly_detectors.data.windows import reference_mask, reference_nodes, reference_windows
from anomaly_detectors.gru.model import SETTINGS as GRU_SETTINGS, GruForecaster
from anomaly_detectors.mlp_ae.model import SETTINGS as MLP_AE_SETTINGS, MlpAutoencoder
from preprocessing.injection.placement import x_columns

DETECTORS = {"mlp_ae": (MlpAutoencoder, MLP_AE_SETTINGS), "gru": (GruForecaster, GRU_SETTINGS)}


def new_detector(detector_name, dataset_name, channels, seed, epochs=None):
    cls, settings = DETECTORS[detector_name]
    s = dict(settings[dataset_name])
    if epochs:
        s["epochs"] = epochs
    return cls(s.pop("window"), channels, seed=seed, **s)


def validation_thresholds(scores):
    return {f"q{q}": float(np.quantile(scores, q)) for q in THRESHOLD_QUANTILES}


# Train one detector on the reference period and save its weights, scaler, validation thresholds and a training summary.
# A model that is already trained is kept, so a rerun only trains what is missing.
def train(detector_name, dataset_name, seed, out):
    if (Path(out) / "training_summary.json").exists():
        print(f"  {detector_name} {dataset_name} seed {seed}: already trained in {out}", flush=True)
        return
    dataset, window = DATASETS[dataset_name], DETECTORS[detector_name][1][dataset_name]["window"]
    started, rng = time.perf_counter(), np.random.default_rng(seed)
    log = lambda line: print(line, flush=True)
    channels, mask = x_columns(dataset), reference_mask(dataset)
    nodes = reference_nodes(mask)
    sets = reference_windows(dataset, nodes, channels, window, rng, mask, log=log)
    detector = new_detector(detector_name, dataset_name, len(channels), seed)
    detector.fit_scaler(sets["scaler"])
    detector.fit(sets["train"], sets["validation"], log=log)
    val_scores = detector.score(sets["validation"])
    thresholds = validation_thresholds(val_scores)
    detector.save_state(out)
    summary = dict(
        detector=detector_name,
        dataset=dataset_name,
        seed=seed,
        component=dataset.component,
        channels=channels,
        nodes=nodes,
        reference=list(dataset.reference),
        validation_start=dataset.validation_start,
        train_windows=int(len(sets["train"])),
        train_regimes=sets["train_regimes"],
        validation_windows=int(len(sets["validation"])),
        validation_score_mean=float(val_scores.mean()),
        thresholds=thresholds,
        history=detector.history,
        seconds=round(time.perf_counter() - started),
    )
    (Path(out) / "training_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"  {detector_name} {dataset_name} seed {seed}: thresholds {thresholds}, model in {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="train the MLP-AE or GRU detector on a dataset's reference period")
    parser.add_argument("--detector", choices=sorted(DETECTORS), required=True)
    parser.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", help="output folder, default results/anomaly_detectors/<dataset>/<detector>_s<seed>")
    args = parser.parse_args()
    torch.set_num_threads(int(os.getenv("DRIFT_THREADS", "16")))
    train(args.detector, args.dataset, args.seed, Path(args.out) if args.out else model_dir(args.dataset, args.detector, args.seed))


if __name__ == "__main__":
    main()
