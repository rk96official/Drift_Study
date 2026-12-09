import math

import numpy as np
import torch
from scipy.stats import chi2
from torch import nn

from anomaly_detectors.configurations.policy import Policy, scope
from anomaly_detectors.configurations.stream_replay import Ledger, load_fleet, replay

# CANDI at the authors' six published settings. smd17 is also the setting the M100 runs use.
SETTINGS = {
    "smd17": dict(gating_init=0.5, lr=1e-3, steps=1),
    "smd18": dict(gating_init=0.5, lr=0.1, steps=1),
    "smd21": dict(gating_init=0.5, lr=0.03, steps=5),
    "smd24": dict(gating_init=0.5, lr=0.01, steps=5),
    "smd32": dict(gating_init=0.1, lr=0.03, steps=1),
    "swat": dict(gating_init=0.5, lr=0.1, steps=5),
}
ALPHA = 1.0
MIN_SAMPLES, CHI2_P, BANK_WINDOWS = 16, 0.05, 100_000


# Latents of the last reference days. They give the distance metric, a hard bank of the highest-scoring latents, a moderate bank of the
# middle half and a distance gate.
class LatentBank:
    def __init__(self, latent_dim, seed=0, anomaly_ratio=0.01):
        self.rng, self.seen, self.ready, self.anomaly_ratio = np.random.default_rng(seed), 0, False, anomaly_ratio
        self.bank_scores, self.bank_latents = np.zeros(0, np.float32), np.zeros((0, latent_dim), np.float32)

    # Keep a random sample of at most BANK_WINDOWS validation windows, filled block by block.
    def collect(self, scores, latents):
        take = min(BANK_WINDOWS - len(self.bank_scores), len(scores))
        if take > 0:
            self.bank_scores, self.bank_latents = np.concatenate([self.bank_scores, scores[:take]]), np.concatenate(
                [self.bank_latents, latents[:take]]
            )
            self.seen += take
            scores, latents = scores[take:], latents[take:]
        if len(scores):
            slot = self.rng.integers(0, self.seen + np.arange(len(scores)) + 1)
            keep = slot < BANK_WINDOWS
            self.bank_scores[slot[keep]], self.bank_latents[slot[keep]] = scores[keep], latents[keep]
            self.seen += len(scores)

    # Fix the banks once the reference days end. An empty middle half falls back to the inclusive range, then to the whole bank.
    def finalize(self):
        z, s = self.bank_latents, self.bank_scores
        if len(s) < MIN_SAMPLES:
            raise ValueError(f"latent bank collected {len(s)} validation windows: the replay must start inside the reference tail")
        self.precision = torch.linalg.pinv(torch.cov(torch.from_numpy(z.T).float())).numpy()
        k = max(1, int(len(s) * self.anomaly_ratio))
        q1, q3 = np.percentile(s, [25, 75])
        moderate = np.flatnonzero((s > q1) & (s < q3))
        if not len(moderate):
            moderate = np.flatnonzero((s >= q1) & (s <= q3))
        if not len(moderate):
            moderate = np.arange(len(s))
        self.banks = {
            name: (bank, (bank @ self.precision * bank).sum(1))
            for name, bank in (("hard", z[np.argpartition(s, -k)[-k:]]), ("moderate", z[moderate]))
        }
        self.gate, self.ready = float(chi2.ppf(CHI2_P, df=z.shape[1])), True

    # True for latents farther than the gate from every latent of the bank.
    def far(self, z, name):
        bank, bank_norm = self.banks[name]
        zp = z @ self.precision
        return np.maximum(((zp * z).sum(1)[:, None] + bank_norm[None, :] - 2.0 * zp @ bank.T).min(axis=1), 0.0) >= self.gate


# CANDI's published correction module. Each channel is embedded over time, one Transformer layer mixes the channels and a gated head maps
# back to the window.
class OfficialSana(nn.Module):
    def __init__(self, window, channels, gating_init=0.5, d_model=512, n_heads=8, d_ff=512):
        super().__init__()
        self.channels, self.d_model = channels, d_model
        self.embed = nn.Conv1d(channels, channels * d_model, kernel_size=3, padding=1, groups=channels)
        self.encoder = nn.TransformerEncoderLayer(d_model, n_heads, d_ff, dropout=0.0, activation="gelu", batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        bound = 1.0 / math.sqrt(d_model)
        self.head_weight = nn.Parameter(torch.empty(channels, d_model, window).uniform_(-bound, bound))
        self.head_bias = nn.Parameter(torch.empty(channels, window).uniform_(-bound, bound))
        self.gating = nn.Parameter(torch.full((channels,), float(gating_init)))

    def forward(self, x):
        tokens = torch.relu(self.embed(x.transpose(1, 2))).reshape(len(x), self.channels, self.d_model, -1).mean(dim=3)
        tokens = self.norm(self.encoder(tokens))
        out = torch.einsum("bcd,cdw->bcw", tokens, self.head_weight) + self.head_bias
        return (out * torch.tanh(self.gating)[None, :, None]).transpose(1, 2)


# The frozen detector between an input and an output correction. Updates train only the two corrections. The GRU form corrects the context
# rows and the predicted row.
class SanaAdapter:
    def __init__(self, base_model, forecaster, gating_init, lr):
        self.base_model, self.window, self.channels, self.forecaster = (
            base_model,
            base_model.config["window"],
            base_model.config["channels"],
            forecaster,
        )
        for p in base_model.parameters():
            p.requires_grad = False
        rows_in, rows_out = (self.window - 1, 1) if forecaster else (self.window, self.window)
        self.sana_in, self.sana_out = OfficialSana(rows_in, self.channels, gating_init), OfficialSana(rows_out, self.channels, gating_init)
        self.config, self.lr, self.optimizer, self.score_batch = base_model.config, lr, None, 1024

    # The MLP-AE corrects the whole window and the GRU only its context rows.
    def corrected_input(self, x):
        xw = x.reshape(len(x), self.window, self.channels)
        if self.forecaster:
            context = xw[:, :-1]
            return torch.cat([context + self.sana_in(context), xw[:, -1:]], dim=1)
        return (xw + self.sana_in(xw)).reshape(x.shape)

    def reconstruction_error(self, x):
        if self.forecaster:
            pred = self.base_model.reconstruct(self.corrected_input(x))[:, None, :]
            return (((pred - self.sana_out(pred))[:, 0] - x.reshape(len(x), self.window, self.channels)[:, -1]) ** 2).mean(dim=1)
        recon = self.base_model.reconstruct(self.corrected_input(x)).reshape(len(x), self.window, self.channels)
        recon = (recon - self.sana_out(recon)).reshape(x.shape)
        return ((recon - x) ** 2).reshape(len(x), -1).mean(dim=1)

    @torch.no_grad()
    def score(self, windows):
        x = self.base_model.prepare(windows)
        return torch.cat([self.reconstruction_error(x[i:i + self.score_batch]) for i in range(0, len(x), self.score_batch)]).numpy()

    def update(self, windows, steps=1):
        x = self.base_model.prepare(windows)
        if self.optimizer is None:
            params = list(self.sana_in.parameters()) + list(self.sana_out.parameters())
            self.optimizer = torch.optim.SGD(
                params, lr=self.lr, momentum=0.9, nesterov=True, weight_decay=self.base_model.config["weight_decay"]
            )
        for _ in range(steps):
            loss = self.reconstruction_error(x).mean()
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
        return float(loss.item())

    # Unit-length encoder output of the corrected input, used to compare windows with the banks.
    @torch.no_grad()
    def encode(self, windows):
        z = self.base_model.encoder(self.corrected_input(self.base_model.prepare(windows)))
        return nn.functional.normalize(z, p=2, dim=1).numpy()


# During the last reference days the bank collects every block. Later, high-scoring windows close to the hard bank and low-scoring windows
# close to the moderate bank are buffered apart, and each buffer feeds an update once it holds MIN_SAMPLES windows.
class Candi(Policy):
    name = "candi"

    def __init__(self, detector, tau, reference_end, validation_start, latent_dim, alpha, steps):
        super().__init__(detector, steps)
        self.tau, self.reference_end, self.validation_start, self.previous_stamp = tau, reference_end, validation_start, None
        self.bank, self.buffers = LatentBank(latent_dim, 0, anomaly_ratio=alpha / 100.0), {"hard": [], "moderate": []}

    # Plus one for a hard candidate, minus one for a moderate candidate and zero otherwise. Nothing is a candidate during the reference
    # period.
    def select(self, windows, scores, stamp):
        span, self.previous_stamp = (stamp - self.previous_stamp if self.previous_stamp is not None else None), stamp
        if stamp < self.reference_end:
            if stamp >= self.validation_start or (span is not None and stamp + span > self.validation_start):
                self.bank.collect(self.detector.base_model.score(windows), self.detector.encode(windows))
            return np.zeros(len(scores), np.int8)
        if not self.bank.ready:
            self.bank.finalize()
        latents = self.detector.encode(windows)
        hard = (scores > self.tau) & ~self.bank.far(latents, "hard")
        moderate = (scores <= self.tau) & ~self.bank.far(latents, "moderate")
        return hard.astype(np.int8) - moderate.astype(np.int8)

    def learn(self, windows, labels):
        update_id = -1
        for stream, sign in (("hard", 1), ("moderate", -1)):
            mask = labels == sign
            if mask.any():
                self.buffers[stream].append(windows[mask])
            if sum(len(b) for b in self.buffers[stream]) >= MIN_SAMPLES:
                self.detector.update(np.concatenate(self.buffers[stream]), self.steps)
                self.buffers[stream], self.updates = [], self.updates + 1
                update_id = self.updates
        return update_id


# CANDI around the detector, with its bank filled by replaying the case nodes over the last reference days.
def build(case_setup, setting="smd17"):
    s = SETTINGS[setting]
    detector = SanaAdapter(case_setup.base_model, case_setup.forecaster, s["gating_init"], s["lr"])
    policy = Candi(
        detector,
        case_setup.tau,
        case_setup.reference_end,
        case_setup.validation_start,
        case_setup.base_model.config["latent"],
        ALPHA,
        s["steps"],
    )
    stamps, data = load_fleet(case_setup.dataset, case_setup.nodes, case_setup.channels, case_setup.window, *case_setup.validation_span)
    replay(policy, stamps, data, case_setup.window, Ledger(), case_setup.block)
    if not policy.bank.ready:
        policy.bank.finalize()
    return policy


def layout(setting="smd17"):
    return scope()
