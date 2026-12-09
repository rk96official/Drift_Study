import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn

Z_CLIP = 10.0


def torch_device():
    return torch.device(os.getenv("DRIFT_DEVICE", "cpu"))


# Shared parts of the MLP-AE and the GRU forecaster. A subclass builds the two networks, sets the input shape and defines the per-window
# error.
class WindowModel:
    input_shape = None

    def __init__(self, window, channels, latent, lr, weight_decay, batch_size, epochs, warmup_epochs, grad_clip=0.5, tta_lr=1e-4, seed=0):
        self.config = dict(
            window=window,
            channels=channels,
            latent=latent,
            lr=lr,
            weight_decay=weight_decay,
            batch_size=batch_size,
            epochs=epochs,
            warmup_epochs=warmup_epochs,
            grad_clip=grad_clip,
            tta_lr=tta_lr,
            seed=seed,
        )
        torch.manual_seed(seed)
        self.encoder, self.decoder = self.build_networks(window, channels, latent)
        self.mean = self.std = self.optimizer = None
        self.history = []

    def parameters(self):
        return list(self.encoder.parameters()) + list(self.decoder.parameters())

    # Channel mean and spread over every observed cell, with constant channels kept at spread 1.
    def fit_scaler(self, windows):
        flat = windows.reshape(-1, windows.shape[-1])
        self.mean = np.nanmean(flat, axis=0).astype(np.float32)
        std = np.nanstd(flat, axis=0).astype(np.float32)
        self.std = np.where(std > 1e-6, std, 1.0).astype(np.float32)

    def place(self):
        device = torch_device()
        self.encoder.to(device), self.decoder.to(device)
        return device

    # Standardize the windows, put missing cells at the reference mean and clip to Z_CLIP.
    def prepare(self, windows):
        z = (windows - self.mean) / self.std
        z = np.clip(np.nan_to_num(z, nan=0.0), -Z_CLIP, Z_CLIP).astype(np.float32)
        return torch.from_numpy(z.reshape(len(z), *self.input_shape))

    def reconstruct(self, x):
        return self.decoder(self.encoder(x))

    # Linear warmup, then cosine decay to zero.
    def epoch_lr(self, epoch):
        c = self.config
        if epoch < c["warmup_epochs"]:
            return c["lr"] * (epoch + 1) / c["warmup_epochs"]
        progress = (epoch - c["warmup_epochs"]) / max(1, c["epochs"] - c["warmup_epochs"])
        return 0.5 * c["lr"] * (1 + math.cos(math.pi * progress))

    # Train with Adam and keep the epoch with the lowest validation loss, or training loss when there is no validation set.
    def fit(self, windows, validation=None, log=print):
        if self.mean is None:
            self.fit_scaler(windows)
        device = self.place()
        x, c = self.prepare(windows).to(device), self.config
        x_val = self.prepare(validation).to(device) if validation is not None else None
        params = self.parameters()
        optimizer = torch.optim.Adam(params, lr=c["lr"], weight_decay=c["weight_decay"])
        generator = torch.Generator().manual_seed(c["seed"])
        best, best_state = float("inf"), None
        for epoch in range(c["epochs"]):
            for group in optimizer.param_groups:
                group["lr"] = self.epoch_lr(epoch)
            self.encoder.train(), self.decoder.train()
            order, total = torch.randperm(len(x), generator=generator).to(device), 0.0
            for start in range(0, len(x) - c["batch_size"] + 1, c["batch_size"]):
                batch = x[order[start:start + c["batch_size"]]]
                loss = self.reconstruction_error(batch).mean()
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(params, c["grad_clip"])
                optimizer.step()
                total += loss.item() * len(batch) if device.type == "cpu" else loss.detach() * len(batch)
            train_loss = float(total) / (len(x) - len(x) % c["batch_size"])
            val_loss = float(self.score_tensor(x_val).mean()) if x_val is not None else None
            self.history.append(dict(epoch=epoch, lr=self.epoch_lr(epoch), train_loss=train_loss, val_loss=val_loss))
            log(
                f"  epoch {epoch + 1}/{c['epochs']} lr {self.epoch_lr(epoch):.2e} train {train_loss:.5f} "
                f"val {val_loss if val_loss is None else round(val_loss, 5)}"
            )
            selector = val_loss if val_loss is not None else train_loss
            if selector < best:
                best, best_state = selector, {k: v.detach().clone() for k, v in self.state_dict().items()}
        self.load_state_dict(best_state)
        return self

    @torch.no_grad()
    def score_tensor(self, x, batch_size=8192):
        device = self.place()
        self.encoder.eval(), self.decoder.eval()
        return torch.cat([self.reconstruction_error(x[i:i + batch_size].to(device)) for i in range(0, len(x), batch_size)]).cpu().numpy()

    # Anomaly score of each raw window, higher means more unusual.
    def score(self, windows):
        return self.score_tensor(self.prepare(windows))

    def new_optimizer(self):
        return torch.optim.SGD(
            self.parameters(), lr=self.config["tta_lr"], momentum=0.9, nesterov=True, weight_decay=self.config["weight_decay"]
        )

    # Gradient steps on new windows. The optimizer is kept between calls so its momentum carries through the stream.
    def update(self, windows, steps=1):
        x, c = self.prepare(windows).to(self.place()), self.config
        params = self.parameters()
        if self.optimizer is None:
            self.optimizer = self.new_optimizer()
        self.encoder.train(), self.decoder.train()
        for _ in range(steps):
            loss = self.reconstruction_error(x).mean()
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, c["grad_clip"])
            self.optimizer.step()
        return float(loss.item())

    # Encoder output of each window, scaled to unit length by default.
    @torch.no_grad()
    def encode(self, windows, normalize=True):
        self.encoder.eval()
        z = self.encoder(self.prepare(windows).to(self.place()))
        return (nn.functional.normalize(z, p=2, dim=1) if normalize else z).cpu().numpy()

    def state_dict(self):
        return {
            **{f"encoder.{k}": v for k, v in self.encoder.state_dict().items()},
            **{f"decoder.{k}": v for k, v in self.decoder.state_dict().items()},
        }

    def load_state_dict(self, state):
        self.encoder.load_state_dict({k[len("encoder."):]: v for k, v in state.items() if k.startswith("encoder.")})
        self.decoder.load_state_dict({k[len("decoder."):]: v for k, v in state.items() if k.startswith("decoder.")})

    def save_state(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        torch.save(dict(config=self.config, mean=self.mean, std=self.std, state=self.state_dict(), history=self.history,
                        optimizer=self.optimizer.state_dict() if self.optimizer is not None else None), path / "detector.pt")
        (path / "config.json").write_text(json.dumps(self.config, indent=2))

    # Restore weights and scaler, and for an adapted model also its optimizer with the momentum it had built up.
    @classmethod
    def load_state(cls, path):
        saved = torch.load(Path(path) / "detector.pt", weights_only=False, map_location="cpu")
        detector = cls(**saved["config"])
        detector.mean, detector.std, detector.history = saved["mean"], saved["std"], saved["history"]
        detector.load_state_dict(saved["state"])
        if saved.get("optimizer") is not None:
            detector.optimizer = detector.new_optimizer()
            detector.optimizer.load_state_dict(saved["optimizer"])
        return detector
