import argparse
import json
import os

import numpy as np
import torch

from anomaly_detectors.configurations.policy import Policy, scope
from anomaly_detectors.data.datasets import DATASETS, model_dir
from anomaly_detectors.data.windows import reference_mask, reference_nodes, reference_windows
from anomaly_detectors.train import DETECTORS, validation_thresholds
from preprocessing.injection.placement import x_columns

# M2N2's three published MLP settings of test-time learning rate and detrender decay, for SWaT, SMD machine-1-4 and SMD machine-2-1.
SETTINGS = {"swat": dict(ttlr=0.005, gamma=0.99999), "smd14": dict(ttlr=0.1, gamma=0.4), "smd21": dict(ttlr=0.05, gamma=0.99)}
# The CPU tuning grid crosses the published learning rates with the published decays.
GRID = {f"lr{lr:g}_g{g:g}": dict(ttlr=lr, gamma=g) for lr in (0.005, 0.05, 0.1) for g in (0.4, 0.99, 0.99999)}
ROW_THRESHOLDS = "row_thresholds.json"


# The detector with a running per-channel mean that is subtracted from its input, and plain SGD on all of its weights.
class M2N2Detector:
    def __init__(self, base_model, forecaster, ttlr, gamma):
        self.base_model, self.forecaster, self.gamma, self.config = base_model, forecaster, gamma, base_model.config
        self.window, self.channels = base_model.config["window"], base_model.config["channels"]
        self.mean = torch.zeros(1, 1, self.channels)
        self.optimizer = torch.optim.SGD(base_model.parameters(), lr=ttlr)

    def tensor(self, windows):
        x = self.base_model.prepare(windows).to(self.base_model.place())
        return x.reshape(len(x), self.window, self.channels)

    def observe(self, windows):
        x = self.tensor(windows)
        self.mean = self.mean.to(x.device)
        self.mean.lerp_(x.mean(dim=(0, 1), keepdim=True).detach(), 1 - self.gamma)

    # Error of each row after the running mean is removed. The GRU has one row per window, the predicted one.
    def timestep_error(self, x):
        z = x - self.mean.to(x.device)
        if self.forecaster:
            return ((self.base_model.reconstruct(z) - z[:, -1]) ** 2).mean(dim=1, keepdim=True)
        out = self.base_model.reconstruct(z.reshape(len(z), -1)).reshape(z.shape)
        return ((out - z) ** 2).mean(dim=2)

    @torch.no_grad()
    def score(self, windows):
        self.base_model.encoder.eval(), self.base_model.decoder.eval()
        return self.timestep_error(self.tensor(windows)).mean(dim=1).cpu().numpy()

    # One step on the rows whose error is below tau. Returns which windows had any such row.
    def update(self, windows, tau):
        x = self.tensor(windows)
        self.base_model.encoder.train(), self.base_model.decoder.train()
        a = self.timestep_error(x)
        kept = a < tau
        loss = (a * kept.float()).mean()
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return kept.any(dim=1).cpu().numpy()

    # Per-row error without the running mean, used to set the row threshold on validation windows.
    @torch.no_grad()
    def row_errors(self, windows, batch_size=8192):
        mean, self.mean = self.mean, torch.zeros_like(self.mean)
        out = [
            self.timestep_error(self.tensor(windows[i : i + batch_size])).flatten().cpu().numpy()
            for i in range(0, len(windows), batch_size)
        ]
        self.mean = mean
        return np.concatenate(out) if out else np.zeros(0, np.float32)


# Every block after the reference period updates the running mean, is scored, and then feeds one masked update.
class M2N2(Policy):
    name = "m2n2"

    def __init__(self, detector, tau, reference_end):
        super().__init__(detector)
        self.tau, self.reference_end, self.observed = tau, reference_end, None

    # Update the running mean once per block. Paired scoring calls this first so both copies of a window see the same mean.
    def pre_block(self, windows, stamp):
        if stamp >= self.reference_end and self.observed != stamp:
            self.detector.observe(windows)
            self.observed = stamp

    def step(self, windows, stamp, node_ends):
        live = stamp >= self.reference_end
        self.pre_block(windows, stamp)
        scores, fed = self.detector.score(windows), np.zeros(len(windows), bool)
        update_id = -1
        if live:
            fed = self.detector.update(windows, self.tau)
            self.updates += 1
            update_id = self.updates
        return scores, fed, update_id


# The threshold compares with per-row errors, as in the authors' code. The GRU row is its window, and the MLP-AE uses q0.99 of its
# validation row errors.
def row_tau(case_setup):
    if case_setup.forecaster:
        return case_setup.tau
    path = case_setup.model_folder / ROW_THRESHOLDS
    if not path.exists():
        raise SystemExit(f"{path} missing, run anomaly_detectors/run_detectors.slurm first")
    return float(json.loads(path.read_text())["q0.99"])


def build(case_setup, setting):
    return M2N2(
        M2N2Detector(case_setup.base_model, case_setup.forecaster, **{**SETTINGS, **GRID}[setting]),
        row_tau(case_setup),
        case_setup.reference_end,
    )


def layout(setting):
    return scope()


# Rebuild the MLP-AE validation draw from its seed, check it reproduces the saved thresholds, then save the per-row error quantiles beside
# the model.
def write_row_thresholds(dataset_name, seed):
    dataset, window = DATASETS[dataset_name], DETECTORS["mlp_ae"][1][dataset_name]["window"]
    folder, rng = model_dir(dataset_name, "mlp_ae", seed), np.random.default_rng(seed)
    mask = reference_mask(dataset)
    sets = reference_windows(dataset, reference_nodes(mask), x_columns(dataset), window, rng, mask, log=lambda line: None)
    base_model, saved = DETECTORS["mlp_ae"][0].load_state(folder), json.loads((folder / "training_summary.json").read_text())["thresholds"]
    rebuilt = validation_thresholds(base_model.score(sets["validation"]))
    if any(not np.isclose(rebuilt[k], saved[k], rtol=1e-6, atol=0) for k in saved):
        raise SystemExit(f"{dataset_name} mlp_ae s{seed}: rebuilt validation draw gives {rebuilt}, saved thresholds are {saved}")
    rows = M2N2Detector(base_model, False, **SETTINGS["swat"]).row_errors(sets["validation"])
    out = dict(
        source="validation draw of the backbone, per-row error without the detrender",
        validation_windows=len(sets["validation"]),
        rows=len(rows),
        window_thresholds=rebuilt,
        **validation_thresholds(rows),
    )
    (folder / ROW_THRESHOLDS).write_text(json.dumps(out, indent=2))
    print(
        f"  {dataset_name} mlp_ae s{seed}: window q0.99 {rebuilt['q0.99']:.4f} matches the saved model, row q0.99 {out['q0.99']:.4f}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description="per-row validation thresholds of the MLP-AE for M2N2")
    parser.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(int(os.getenv("DRIFT_THREADS", "16")))
    write_row_thresholds(args.dataset, args.seed)


if __name__ == "__main__":
    main()
