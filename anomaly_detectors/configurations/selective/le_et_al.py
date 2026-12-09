import json
import os
import sys
from collections import Counter
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from anomaly_detectors.base_model import Z_CLIP
from anomaly_detectors.configurations.policy import Policy, scope
from anomaly_detectors.data.datasets import REPO, model_dir, naive_utc_array
from anomaly_detectors.data.windows import gather_windows, window_validity
from preprocessing.injection.placement import load_node

# Le et al. with its own detector, the TCN-VAE of the upstream code that setup_external.sh clones. Gradient profiles are clustered and a
# batch is admitted by majority label.
UPSTREAM = Path(os.getenv("DRIFT_LE_UPSTREAM", REPO / "external" / "Drift-Aware_AD"))
LABELS, TARGET_LABELS, INFER_BATCH, BATCH = ("normal", "normal_drift", "abnormal"), ("normal", "normal_drift"), 2048, 64
MODEL_CONFIG = dict(TCN_FILTERS=64, NUM_TCN_BLOCKS=3, LATENT_DIM=10, KERNEL_SIZE=3, DROPOUT_RATE=0.2, ACTIVATION="relu", LEARNING_RATE=1e-3)
ARMS, BOOTSTRAP_PER_CLASS, OVERSAMPLE = ("le", "frozen", "unrestricted"), 500, 6
# Last month of labels the cluster bootstrap may use, before each dataset's test period.
BOOTSTRAP_END_MONTH = {"zen4": "2026-07", "m100": "2021-07"}
# Normal comes from the reference period, normal drift from benign drift after it, and abnormal from labelled faults.
CLASS_FILTERS = {
    "normal": "in_reference and \"label\" not in ('fault', 'excluded')",
    "normal_drift": "not in_reference and \"label\" = 'benign_drift'",
    "abnormal": "not in_reference and \"label\" = 'fault'",
}


# The full method and the unrestricted arm keep one state for the whole fleet. The frozen arm scores only the placements.
def layout(arm):
    return scope("placements" if arm == "frozen" else "fleet", paired="placements")


# Standardized windows scaled into the range from -1 to 1 that the TCN-VAE expects.
def unit_scale(windows, mean, std):
    z = (windows - mean) / std
    return np.clip(np.nan_to_num(z, nan=0.0), -Z_CLIP, Z_CLIP).astype(np.float32) / Z_CLIP


# Import the upstream TensorFlow code from the pinned clone without changing it.
def upstream():
    if not UPSTREAM.exists():
        raise SystemExit(f"Le et al. upstream code missing at {UPSTREAM}: run bash setup_external.sh")
    if str(UPSTREAM) not in sys.path:
        sys.path.insert(0, str(UPSTREAM))
    from arcus_runtime.gradients import compute_all_gradients
    from arcus_runtime.kmeans_update import CentroidUpdater
    from arcus_runtime.model_loader import build_model
    return build_model, compute_all_gradients, CentroidUpdater


# The TCN-VAE trained on reference windows, gradient profiles from a frozen copy, and clusters mapped to normal, normal drift and abnormal.
class LeGradientKMeans:

    def __init__(
        self, window, channels, epochs=20, batch_size=64, n_clusters=3, sample_per_class=500, update_every=5, min_batch_size=32, seed=0
    ):
        self.config = dict(
            window=window,
            channels=channels,
            epochs=epochs,
            batch_size=batch_size,
            n_clusters=n_clusters,
            sample_per_class=sample_per_class,
            update_every=update_every,
            min_batch_size=min_batch_size,
            seed=seed,
            model=dict(MODEL_CONFIG, SEQUENCE_LENGTH=window, INPUT_FEATURES=channels),
        )
        self.build_model, self.compute_all_gradients, self.CentroidUpdater = upstream()
        import tensorflow as tf
        tf.random.set_seed(seed)
        (
            self.tf,
            self.model,
            self.model_frozen,
            self.step,
            self.scaler,
            self.kmeans,
            self.cluster_to_label,
            self.composition,
            self.updater,
        ) = (tf, None, None, None, None, None, None, None, None)

    def new_model(self):
        model = self.build_model(self.config["model"])
        model(self.tf.zeros([1, self.config["window"], self.config["channels"]]))
        model.compile(optimizer=self.tf.keras.optimizers.Adam(self.config["model"]["LEARNING_RATE"]))
        return model

    # Compile the upstream train step. The batch counter is set first so tracing skips its debug branch.
    def compiled_step(self, model):
        model.num_batch = 1
        return self.tf.function(model.train_step, reduce_retracing=True)

    # Train the VAE on shuffled reference batches, then keep a frozen copy for the gradient profiles.
    def fit(self, windows, log=print):
        self.model, x, rng = self.new_model(), windows.astype(np.float32), np.random.default_rng(self.config["seed"])
        self.step = self.compiled_step(self.model)
        for epoch in range(self.config["epochs"]):
            order = rng.permutation(len(x))
            for start in range(0, len(x), self.config["batch_size"]):
                loss = self.step(self.tf.constant(x[order[start:start + self.config["batch_size"]]]))
            log(f"  tcn-vae epoch {epoch + 1}/{self.config['epochs']} loss {float(loss['loss']):.5f}")
        self.model_frozen = self.new_model()
        self.model_frozen.set_weights(self.model.get_weights())
        return self

    def gradients(self, windows):
        return (
            self.compute_all_gradients(self.model_frozen, windows.astype(np.float32), infer_batch=INFER_BATCH)
            .reshape(len(windows), -1)
            .astype(np.float64)
        )

    # Cluster a balanced sample of labelled profiles and name each cluster by its majority label.
    def fit_clusters(self, windows, labels, log=print):
        grads, labels, rng = self.gradients(windows), np.asarray(labels), np.random.default_rng(self.config["seed"])
        self.scaler = StandardScaler().fit(grads)
        pick = np.concatenate(
            [
                rng.choice(np.flatnonzero(labels == l), min(self.config["sample_per_class"], int((labels == l).sum())), replace=False)
                for l in LABELS
                if (labels == l).any()
            ]
        )
        self.kmeans = KMeans(n_clusters=self.config["n_clusters"], random_state=self.config["seed"], n_init=10).fit(
            self.scaler.transform(grads[pick])
        )
        assigned = self.kmeans.labels_
        self.composition = {
            int(c): {k: int(v) for k, v in Counter(labels[pick][assigned == c]).items()} for c in range(self.config["n_clusters"])
        }
        self.cluster_to_label = {c: (max(counts, key=counts.get) if counts else "unknown") for c, counts in self.composition.items()}
        self.updater = self.CentroidUpdater(
            self.kmeans, self.cluster_to_label, update_every=self.config["update_every"], target_labels=list(TARGET_LABELS)
        )
        log(f"  clusters -> labels {self.cluster_to_label}; composition {self.composition}")

    # The anomaly score is the distance to the nearest centroid labelled normal.
    def profile(self, windows):
        grads = self.scaler.transform(self.gradients(windows))
        distances = self.kmeans.transform(grads)
        labels = np.array([self.cluster_to_label[int(c)] for c in self.kmeans.predict(grads)])
        normal = [c for c, l in self.cluster_to_label.items() if l == "normal"] or list(range(self.config["n_clusters"]))
        return grads, labels, distances[:, normal].min(axis=1)

    def score(self, windows):
        return self.profile(windows)[2]

    # The batch's majority label feeds the centroid update. A batch whose majority is normal admits its normal windows.
    def admit_batch(self, grads, labels):
        majority = Counter(labels).most_common(1)[0][0]
        self.updater.buffer(majority, grads)
        self.updater.update_if_needed()
        for label in set(self.updater.buffers) - set(TARGET_LABELS):
            self.updater.buffers[label].clear()
        return np.isin(labels, TARGET_LABELS) if majority in TARGET_LABELS else np.zeros(len(labels), bool)

    # One train step per admitted batch, each on a random sample of min_batch_size windows.
    def update(self, windows, steps=1):
        x, size = self.tf.constant(windows.astype(np.float32)), min(self.config["min_batch_size"], len(windows))
        for _ in range(steps):
            self.step(self.tf.gather(x, self.tf.random.shuffle(self.tf.range(len(windows)))[:size]))

    def save_state(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_weights(str(path / "vae.weights.h5"))
        self.model_frozen.save_weights(str(path / "vae_frozen.weights.h5"))
        joblib.dump(
            dict(scaler=self.scaler, kmeans=self.kmeans, cluster_to_label=self.cluster_to_label, composition=self.composition),
            path / "clusters.pkl",
        )
        (path / "config.json").write_text(json.dumps(self.config, indent=2))

    # Restore a fitted state, including the optimizer of the adapted VAE.
    @classmethod
    def load_state(cls, path):
        path = Path(path)
        config = json.loads((path / "config.json").read_text())
        detector = cls(**{k: v for k, v in config.items() if k != "model"})
        detector.model, detector.model_frozen = detector.new_model(), detector.new_model()
        detector.model.optimizer.build(detector.model.trainable_variables)
        detector.model.load_weights(str(path / "vae.weights.h5"))
        detector.model_frozen.load_weights(str(path / "vae_frozen.weights.h5"))
        detector.step = detector.compiled_step(detector.model)
        clusters = joblib.load(path / "clusters.pkl")
        detector.scaler, detector.kmeans, detector.cluster_to_label, detector.composition = (
            clusters["scaler"],
            clusters["kmeans"],
            clusters["cluster_to_label"],
            clusters.get("composition"),
        )
        detector.updater = detector.CentroidUpdater(
            detector.kmeans, detector.cluster_to_label, update_every=config["update_every"], target_labels=list(TARGET_LABELS)
        )
        return detector


# Scores raw replay windows with the MLP-AE scaler and keeps the block's profiles for the admission step.
class LeScorer:
    def __init__(self, le, mean, std):
        self.le, self.mean, self.std, self.cached = le, mean, std, None

    def score(self, windows):
        x = unit_scale(windows, self.mean, self.std)
        grads, labels, scores = self.le.profile(x)
        self.cached = (windows, grads, labels)
        return scores

    def profiled(self, windows):
        if self.cached is None or self.cached[0] is not windows:
            raise RuntimeError("admission asked for a block that was not the last one scored")
        return self.cached[1:]

    def update(self, windows, steps=1):
        self.le.update(unit_scale(windows, self.mean, self.std), steps)


# The published method admits by batch majority, the frozen arm never changes, and the unrestricted arm admits every window.
class LePolicy(Policy):
    def __init__(self, detector, arm):
        super().__init__(detector)
        self.arm, self.batches, self.name = arm, 0, "le" if arm == "le" else f"le_{arm}"

    # Unrestricted batches feed the centroid update under their majority label when it is normal or normal drift, and under normal
    # otherwise.
    def select(self, windows, scores, stamp):
        le = self.detector.le
        grads, labels = self.detector.profiled(windows)
        admitted, self.batches = np.zeros(len(windows), bool), 0
        if self.arm != "frozen":
            for start in range(0, len(windows), BATCH):
                batch = slice(start, min(start + BATCH, len(windows)))
                if self.arm == "le":
                    admitted[batch] = le.admit_batch(grads[batch], labels[batch])
                else:
                    majority = Counter(labels[batch]).most_common(1)[0][0]
                    le.updater.buffer(majority if majority in TARGET_LABELS else "normal", grads[batch])
                    le.updater.update_if_needed()
                    admitted[batch] = True
                self.batches += int(admitted[batch].any())
        return admitted.astype(np.int8)

    def learn(self, windows, labels):
        admitted = labels != 0
        if not admitted.any():
            return -1
        self.detector.update(windows[admitted], self.batches)
        self.updates += 1
        return self.updates


# Labelled windows for naming the clusters, drawn per class in a fixed hash order up to BOOTSTRAP_END_MONTH.
def bootstrap_windows(dataset, channels, window, seed=0, log=print):
    picks, labels_file = [], dataset.prep / "evaluation" / f"sample_labels_{dataset.component}.parquet"
    for label, condition in CLASS_FILTERS.items():
        query = (f"select node, timestamp from '{labels_file}' where {condition} "
                 f"and strftime(timestamp, '%Y-%m') <= '{BOOTSTRAP_END_MONTH[dataset.component]}' "
                 f"order by hash(node, epoch(timestamp), {seed}) limit {OVERSAMPLE * BOOTSTRAP_PER_CLASS}")
        rows = duckdb.connect().execute(query).df()
        picks.append(rows.assign(label=label))
    picks = pd.concat(picks, ignore_index=True)
    picks["timestamp"] = naive_utc_array(picks.timestamp)
    windows, labels = [], []
    for node, group in picks.groupby("node"):
        stamps, obs, values = load_node(dataset, node, channels)
        valid = window_validity(obs, values, window)[0]
        ends = np.searchsorted(stamps, group.timestamp.to_numpy())
        ok = (ends < len(stamps)) & valid[np.minimum(ends, len(stamps) - 1)]
        if ok.any():
            windows.append(gather_windows(values, ends[ok], window))
            labels.append(group.label.to_numpy()[ok])
    windows, labels = np.concatenate(windows), np.concatenate(labels)
    keep = np.concatenate([np.flatnonzero(labels == l)[:BOOTSTRAP_PER_CLASS] for l in CLASS_FILTERS])
    log(f"  bootstrap windows {dict(zip(*np.unique(labels[keep], return_counts=True)))}")
    return windows[keep], labels[keep]


# Fit on a reference draw, name the clusters on the labelled windows and return q0.99 of the validation scores as the threshold.
def fit(sets, mean, std, out, dataset, channels, log=print):
    limit_tensorflow(int(os.getenv("DRIFT_THREADS", "16")))
    window = sets["train"].shape[1]
    model = LeGradientKMeans(window, sets["train"].shape[2]).fit(unit_scale(sets["train"], mean, std), log=log)
    windows, labels = bootstrap_windows(dataset, channels, window, log=log)
    model.fit_clusters(unit_scale(windows, mean, std), labels, log=log)
    model.save_state(out)
    tau = float(np.quantile(model.score(unit_scale(sets["validation"], mean, std)), 0.99))
    (Path(out) / "threshold.json").write_text(json.dumps(dict(tau=tau, quantile=0.99, windows=int(len(sets["validation"]))), indent=1))
    return tau


# TensorFlow uses the case's thread count. It can be set only once per process.
def limit_tensorflow(threads):
    import tensorflow as tf
    try:
        tf.config.threading.set_intra_op_parallelism_threads(threads)
        tf.config.threading.set_inter_op_parallelism_threads(min(2, threads))
    except RuntimeError:
        pass


# A fresh copy of the fitted model in results/anomaly_detectors/<dataset>/le_s0.
def build(case_setup, arm):
    import torch
    limit_tensorflow(torch.get_num_threads())
    folder = model_dir(case_setup.case.dataset, "le", 0)
    policy = LePolicy(LeScorer(LeGradientKMeans.load_state(folder), case_setup.base_model.mean, case_setup.base_model.std), arm)
    policy.own_threshold = json.loads((folder / "threshold.json").read_text())["tau"]
    return policy
