import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from anomaly_detectors.base_model import Z_CLIP
from anomaly_detectors.configurations.policy import Policy, scope
from anomaly_detectors.data.datasets import model_dir

# MemStream with its own detector, a 2,048-slot memory, k 1, gamma 0, lr 1e-2 and 1,000 epochs. Beta is the validation q0.99.
NOISE, MEMORY_LEN, EPOCHS = 1e-3, 2048, 1000


# The full method and the unrestricted arm keep one memory for the whole fleet. The frozen arm scores only the placements.
def layout(arm):
    return scope("placements" if arm == "frozen" else "fleet", paired="placements")


# Standardize with the MLP-AE scaler, put missing cells at the reference mean and clip to Z_CLIP.
def standardize(windows, mean, std):
    z = (windows - mean) / std
    return np.clip(np.nan_to_num(z, nan=0.0), -Z_CLIP, Z_CLIP).astype(np.float32)


# A one-layer autoencoder fitted once on the first memory. A window scores by its distance to the nearest stored encodings, and new windows
# replace the oldest slots.
class MemStream:
    def __init__(self, in_dim, memory_len=MEMORY_LEN, lr=1e-2, epochs=EPOCHS, k=1, gamma=0.0, beta=None, seed=0):
        self.config = dict(in_dim=in_dim, memory_len=memory_len, lr=lr, epochs=epochs, k=k, gamma=gamma, beta=beta, seed=seed)
        torch.manual_seed(seed)
        self.encoder, self.decoder = nn.Sequential(nn.Linear(in_dim, 2 * in_dim), nn.Tanh()), nn.Linear(2 * in_dim, in_dim)
        self.memory, self.mem_data, self.count = torch.zeros(memory_len, 2 * in_dim), torch.zeros(memory_len, in_dim), 0
        self.mean = self.std = None
        self.discount = torch.tensor([gamma ** i for i in range(k)], dtype=torch.float32)

    def flat(self, windows):
        return torch.from_numpy(np.ascontiguousarray(windows, dtype=np.float32).reshape(len(windows), -1))

    # Standardize by the current memory, with constant dimensions set to 0.
    def normalize(self, x):
        new = (x - self.mean) / self.std
        new[:, self.std == 0] = 0
        return new

    def refresh_stats(self):
        self.mean, self.std = self.mem_data.mean(0), self.mem_data.std(0)

    # The first memory_len windows form the memory and train the autoencoder in one batch. Beta is set from the validation scores.
    def fit(self, windows, validation, log=print):
        x = self.flat(windows)[:self.config["memory_len"]]
        self.mem_data = x.clone()
        self.refresh_stats()
        optimizer, loss_fn = (
            torch.optim.Adam(list(self.encoder.parameters()) + list(self.decoder.parameters()), lr=self.config["lr"]),
            nn.MSELoss(),
        )
        new = self.normalize(x)
        for epoch in range(self.config["epochs"]):
            optimizer.zero_grad()
            loss = loss_fn(self.decoder(self.encoder(new + NOISE * torch.randn_like(new))), new)
            loss.backward()
            optimizer.step()
            if (epoch + 1) % 100 == 0:
                log(f"  memstream epoch {epoch + 1}/{self.config['epochs']} loss {loss.item():.5f}")
        with torch.no_grad():
            self.memory = self.encoder(new)
        for p in list(self.encoder.parameters()) + list(self.decoder.parameters()):
            p.requires_grad = False
        self.config["beta"] = float(np.quantile(self.score(validation), 0.99))
        log(f"  memstream beta = validation q0.99: {self.config['beta']:.4f}")
        return self

    @torch.no_grad()
    def score(self, windows, batch_size=2048):
        x, out = self.flat(windows), []
        for i in range(0, len(x), batch_size):
            enc = self.encoder(self.normalize(x[i:i + batch_size]))
            nearest = torch.topk(torch.cdist(enc, self.memory, p=1), k=self.config["k"], dim=1, largest=False).values
            out.append((nearest * self.discount).sum(1) / self.discount.sum())
        return torch.cat(out).numpy()

    # Write admitted windows into the oldest slots in stream order, then refresh the statistics once.
    @torch.no_grad()
    def update(self, windows, steps=1):
        x, n, length = self.flat(windows), len(windows), self.config["memory_len"]
        x = x[-length:]
        enc = self.encoder(self.normalize(x))
        slots = (self.count + n - len(x) + np.arange(len(x))) % length
        self.memory[slots] = enc
        self.mem_data[slots] = x
        self.count += n
        self.refresh_stats()
        return float(n)

    def save_state(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        torch.save(
            dict(
                config=self.config,
                encoder=self.encoder.state_dict(),
                decoder=self.decoder.state_dict(),
                memory=self.memory,
                mem_data=self.mem_data,
                count=self.count,
            ),
            path / "memstream.pt",
        )
        (path / "config.json").write_text(json.dumps(self.config, indent=2))

    @classmethod
    def load_state(cls, path):
        saved = torch.load(Path(path) / "memstream.pt", weights_only=False)
        detector = cls(**saved["config"])
        detector.encoder.load_state_dict(saved["encoder"])
        detector.decoder.load_state_dict(saved["decoder"])
        detector.memory, detector.mem_data, detector.count = saved["memory"], saved["mem_data"], saved["count"]
        detector.refresh_stats()
        return detector


# Scores raw replay windows after the MLP-AE standardization.
class MemStreamScorer:
    def __init__(self, memstream, mean, std):
        self.memstream, self.mean, self.std = memstream, mean, std

    def score(self, windows):
        return self.memstream.score(standardize(windows, self.mean, self.std))

    def update(self, windows, steps=1):
        return self.memstream.update(standardize(windows, self.mean, self.std), steps)


# The published method writes a window when its score is at or below beta, the frozen arm never writes, and the unrestricted arm writes
# every window.
class MemStreamPolicy(Policy):
    def __init__(self, detector, arm):
        super().__init__(detector)
        self.arm, self.name = arm, "memstream" if arm == "memstream" else f"memstream_{arm}"
        self.order = None

    # The replay hands the block node by node, so remember the time order of its windows for the memory write.
    def step(self, windows, stamp, node_ends):
        ends = np.concatenate([e for _, e in node_ends])
        self.order = np.argsort(ends, kind="stable")
        return super().step(windows, stamp, node_ends)

    # Write in time order with the nodes interleaved, as a record-by-record stream would.
    def learn(self, windows, labels):
        return super().learn(windows[self.order], labels[self.order])

    def admit(self, windows, scores, stamp):
        if self.arm == "frozen":
            return np.zeros(len(scores), bool)
        if self.arm == "unrestricted":
            return np.ones(len(scores), bool)
        return scores <= self.detector.memstream.config["beta"]


def fit(sets, mean, std, out, log=print):
    train, validation = standardize(sets["train"], mean, std), standardize(sets["validation"], mean, std)
    model = MemStream(train.shape[1] * train.shape[2]).fit(train, validation, log=log)
    model.save_state(out)
    return model.config["beta"]


# A fresh copy of the fitted model in results/anomaly_detectors/<dataset>/memstream_s0.
def build(case_setup, arm):
    model = MemStream.load_state(model_dir(case_setup.case.dataset, "memstream", 0))
    policy = MemStreamPolicy(MemStreamScorer(model, case_setup.base_model.mean, case_setup.base_model.std), arm)
    policy.own_threshold = model.config["beta"]
    return policy
