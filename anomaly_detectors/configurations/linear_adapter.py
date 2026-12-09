import numpy as np
import torch

from anomaly_detectors.configurations.policy import Policy, scope
from anomaly_detectors.configurations.stream_replay import load_fleet

MOMENTUM = 0.9
SHARED = "__fleet__"
# Every adapter configuration uses SGD at lr 0.1 with Nesterov momentum 0.9, four steps per hour block and gates starting at 0.5.
SETTING = dict(lr=0.1, steps=4, gating_init=0.5)


# A gated linear correction on the frozen detector's input and output, one per node or one shared, starting as the identity. All nodes share
# one tensor per parameter, so a block updates in one pass with each node kept separate.
class LinearAdapter:
    PARAMS = ("w_in", "b_in", "g_in", "w_out", "b_out", "g_out")

    def __init__(
        self, base_model, forecaster, shared=False, alpha=None, scaled_nodes=(), lr=SETTING["lr"], gating_init=SETTING["gating_init"]
    ):
        self.base_model, self.window, self.channels = base_model, base_model.config["window"], base_model.config["channels"]
        for p in base_model.parameters():
            p.requires_grad = False
        self.forecaster, self.shared, self.alpha, self.scaled_nodes = forecaster, shared, alpha, set(scaled_nodes)
        self.lr, self.gating_init = float(lr), float(gating_init)
        self.config = dict(
            base_model.config, updater="linear_adapter", adapter_lr=self.lr, gating_init=self.gating_init, shared=shared, alpha=alpha
        )
        self.nodes, self.index, self.row_nodes, self.score_batch = [], {}, None, 4096
        self.params = {name: torch.zeros(self.shape(name, 0)) for name in self.PARAMS}
        self.momentum = {name: torch.zeros_like(p) for name, p in self.params.items()}

    # The GRU output side corrects only the one predicted row.
    def shape(self, name, n):
        w, c = self.window, self.channels
        if self.forecaster and name == "w_out":
            return (n, c, 1, 1)
        if self.forecaster and name == "b_out":
            return (n, 1, c)
        return (n, c, w, w) if name.startswith("w") else (n, w, c) if name.startswith("b") else (n, c)

    def register(self, nodes):
        new = [n for n in nodes if n not in self.index]
        if not new:
            return
        for name in self.PARAMS:
            extra = (
                torch.full(self.shape(name, len(new)), self.gating_init)
                if name.startswith("g")
                else torch.zeros(self.shape(name, len(new)))
            )
            self.params[name] = torch.cat([self.params[name].detach(), extra]).requires_grad_(True)
            self.momentum[name] = torch.cat([self.momentum[name], torch.zeros_like(extra)])
        for n in new:
            self.index[n] = len(self.nodes)
            self.nodes.append(n)

    # Map every window of the coming block to its node's parameters, or to the one shared set.
    def bind_node_ends(self, node_ends):
        if not node_ends:
            self.row_nodes = None
            return
        if self.shared:
            self.register([SHARED])
            self.row_nodes = torch.zeros(sum(len(ends) for _, ends in node_ends), dtype=torch.long)
            return
        self.register([node for node, _ in node_ends])
        self.row_nodes = torch.as_tensor(
            np.concatenate([np.full(len(ends), self.index[node]) for node, ends in node_ends]), dtype=torch.long
        )

    def correction(self, xw, idx, side):
        w, b, g = self.params[f"w_{side}"][idx], self.params[f"b_{side}"][idx], self.params[f"g_{side}"][idx]
        return (torch.einsum("bwc,bcvw->bvc", xw, w) + b) * torch.tanh(g)[:, None, :]

    # Error of the corrected path against the uncorrected input. The GRU input side sees the context with the target row zeroed.
    def reconstruction_error(self, x, idx):
        xw = x.reshape(len(x), self.window, self.channels)
        if self.forecaster:
            context = torch.cat([xw[:, :-1], torch.zeros_like(xw[:, -1:])], dim=1)
            pred = self.base_model.reconstruct(xw + self.correction(context, idx, "in"))[:, None, :]
            return (((pred - self.correction(pred, idx, "out"))[:, 0] - xw[:, -1]) ** 2).mean(dim=1)
        corrected = (xw + self.correction(xw, idx, "in")).reshape(x.shape)
        recon = self.base_model.reconstruct(corrected).reshape(len(x), self.window, self.channels)
        recon = (recon - self.correction(recon, idx, "out")).reshape(x.shape)
        return ((recon - x) ** 2).reshape(len(x), -1).mean(dim=1)

    # Windows without bound nodes are scored by the frozen detector.
    @torch.no_grad()
    def score(self, windows):
        if self.row_nodes is None or len(self.row_nodes) != len(windows):
            return self.base_model.score(windows)
        x = self.base_model.prepare(windows)
        return torch.cat(
            [
                self.reconstruction_error(x[i : i + self.score_batch], self.row_nodes[i : i + self.score_batch])
                for i in range(0, len(x), self.score_batch)
            ]
        ).numpy()

    # Gradient clip factor of each node over all six tensors, using the detector's own clip norm.
    def clip_factors(self, present):
        total = torch.zeros(len(self.nodes))
        for p in self.params.values():
            total += (p.grad.reshape(len(self.nodes), -1) ** 2).sum(dim=1)
        factor = torch.clamp(self.base_model.config["grad_clip"] / (total.sqrt() + 1e-6), max=1.0)
        return torch.where(present, factor, torch.zeros_like(factor))

    # Constant gradient scale, alpha on the scaled nodes and 1 elsewhere, or None when the adapter is not scaled.
    def gate(self, present):
        if self.alpha is None:
            return None
        alpha = torch.ones(len(self.nodes), self.channels)
        for i in torch.nonzero(present).flatten().tolist():
            if self.nodes[i] in self.scaled_nodes:
                alpha[i] = torch.full((self.channels,), float(self.alpha))
        return alpha

    # SGD steps on the admitted rows of the bound block. Each node's mean loss is summed, then gradients are scaled, clipped and applied
    # with momentum.
    def update(self, windows, steps=1, rows=None):
        if self.row_nodes is None:
            raise ValueError("adapter update without bound segments")
        idx = self.row_nodes if rows is None else self.row_nodes[torch.as_tensor(np.asarray(rows), dtype=torch.long)]
        x, c, n = self.base_model.prepare(windows), self.base_model.config, len(self.nodes)
        counts = torch.zeros(n).index_add_(0, idx, torch.ones(len(idx)))
        present = counts > 0
        alpha = self.gate(present)
        if alpha is not None:
            self.row_nodes = idx
        for _ in range(steps):
            loss = (torch.zeros(n).index_add_(0, idx, self.reconstruction_error(x, idx)) / counts.clamp(min=1)).sum()
            for p in self.params.values():
                p.grad = None
            loss.backward()
            if alpha is not None:
                with torch.no_grad():
                    for name, p in self.params.items():
                        p.grad *= alpha[:, :, None, None] if name.startswith("w") else alpha[:, None, :] if name.startswith("b") else alpha
            factor = self.clip_factors(present)
            with torch.no_grad():
                for name, p in self.params.items():
                    mask = present.reshape((-1,) + (1,) * (p.dim() - 1))
                    grad = p.grad * factor.reshape(mask.shape) + c["weight_decay"] * p * mask
                    self.momentum[name] = torch.where(mask, MOMENTUM * self.momentum[name] + grad, self.momentum[name])
                    p -= self.lr * (grad + MOMENTUM * self.momentum[name]) * mask
        return float(loss.item() / max(int(present.sum()), 1))

    def encode(self, windows, normalize=True):
        return self.base_model.encode(windows, normalize)


# Every window updates the adapter, and each block first maps its windows to their nodes' parameters.
class AdapterPolicy(Policy):
    name = "unrestricted"

    def score(self, windows, node_ends):
        self.detector.bind_node_ends(node_ends)
        return self.detector.score(windows)

    def admit(self, windows, scores, stamp):
        return np.ones(len(scores), bool)

    def apply_update(self, windows, admitted):
        self.detector.update(windows[admitted], self.steps, rows=np.flatnonzero(admitted))


def nodes_with_reference(case_setup):
    _, fleet = load_fleet(case_setup.dataset, case_setup.nodes, case_setup.channels, case_setup.window, *case_setup.validation_span)
    return [n for n, (_, valid) in fleet.items() if valid.any()]


# Local keeps one adapter per node, shared keeps one for the fleet, and rate matched scales each node's gradient by 1 over the fleet size.
def build(case_setup, kind):
    if kind == "node_local":
        adapter = LinearAdapter(case_setup.base_model, case_setup.forecaster)
    elif kind == "fleet":
        adapter = LinearAdapter(case_setup.base_model, case_setup.forecaster, shared=True)
    else:
        adapter = LinearAdapter(
            case_setup.base_model, case_setup.forecaster, alpha=1.0 / len(case_setup.fleet), scaled_nodes=nodes_with_reference(case_setup)
        )
    return AdapterPolicy(adapter, SETTING["steps"])


def layout(kind):
    if kind == "rate_matched":
        return scope()
    return scope("fleet" if kind == "fleet" else "placements", ("faulty_data", "clean"))
