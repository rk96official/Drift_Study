import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch

from anomaly_detectors.configurations.linear_adapter import SETTING, AdapterPolicy, LinearAdapter
from anomaly_detectors.configurations.policy import PolicyWrapper
from anomaly_detectors.configurations.run_replay import case_dir, load_base_model, prepare_case
from anomaly_detectors.configurations.stream_replay import LearnFromOriginal, load_fleet, replay
from anomaly_detectors.data.datasets import CONFIGURATION_RESULTS, CPU_PARTITION
from anomaly_detectors.data.windows import gather_windows, load_reference_node, reference_mask
from preprocessing.injection import overlay
from preprocessing.tables import x_columns
from runs.cpu_partition import PERIODS, case

# Audit of every Local update under the 9 C ramps. An update at hour h is scored on hour h + 1 before and after it, on the node's own stream
# and its unmodified windows, without changing any decision.
FAMILIES = ("heat7d:9", "heat28d:9")
VARIANTS = ("faulty_data", "clean")
ALARM_Q, BATCH, SCORE_FLOOR = 0.99, 8192, 1e-12
NAME = "node_local_audit"


# Gated linear correction of a (batch, rows, channels) tensor under one node's parameters.
def correction(params, xw, i, side):
    w, b, g = params[f"w_{side}"][i], params[f"b_{side}"][i], params[f"g_{side}"][i]
    return (torch.einsum("bwc,cvw->bvc", xw, w) + b) * torch.tanh(g)


# Error of prepared windows under one node's adapter parameters.
def adapted_error(adapter, params, x, i):
    xw = x.reshape(len(x), adapter.window, adapter.channels)
    if adapter.forecaster:
        context = torch.cat([xw[:, :-1], torch.zeros_like(xw[:, -1:])], dim=1)
        pred = adapter.base_model.reconstruct(xw + correction(params, context, i, "in"))[:, None, :]
        return (((pred - correction(params, pred, i, "out"))[:, 0] - xw[:, -1]) ** 2).mean(dim=1)
    corrected = (xw + correction(params, xw, i, "in")).reshape(x.shape)
    recon = adapter.base_model.reconstruct(corrected).reshape(len(x), adapter.window, adapter.channels)
    recon = (recon - correction(params, recon, i, "out")).reshape(x.shape)
    return ((recon - x) ** 2).reshape(len(x), -1).mean(dim=1)


# Scores of prepared windows under the frozen detector when params is None, else under one node's adapter.
@torch.no_grad()
def node_scores(adapter, params, x, i):
    parts = [
        adapter.base_model.reconstruction_error(x[s : s + BATCH]) if params is None else adapted_error(adapter, params, x[s : s + BATCH], i)
        for s in range(0, len(x), BATCH)
    ]
    return torch.cat(parts).numpy() if parts else np.zeros(0, np.float32)


# Scaled and clipped windows as (n, W, C), and back to the detector's input layout.
def scaled(base_model, windows):
    return base_model.prepare(windows).numpy().reshape(len(windows), base_model.config["window"], base_model.config["channels"])


def as_input(adapter, bases):
    x = torch.from_numpy(np.ascontiguousarray(bases, np.float32))
    return x if adapter.forecaster else x.reshape(len(bases), -1)


# Alarm counts at a threshold under the three states, and the mean log score before and after the update.
def tallies(prefix, scores, tau):
    out = {f"{prefix}_alarms_{state}": int((s > tau).sum()) for state, s in zip(("frozen", "before", "after"), scores)}
    out.update(
        {
            f"{prefix}_log_{state}": float(np.log(np.maximum(s, SCORE_FLOOR)).mean()) if len(s) else np.nan
            for state, s in zip(("before", "after"), scores[1:])
        }
    )
    return out


# Wraps the Local policy. Each block is first scored under the state before the last update, which labels that update, and then passed on
# unchanged.
class UpdateAudit(PolicyWrapper):
    def __init__(self, policy, ctx, stamps, twin_fleet, taus):
        super().__init__(policy)
        self.stamps, self.twin_fleet, self.window, self.taus = stamps, twin_fleet, ctx.window, taus
        self.adapter, self.component = policy.detector, ctx.dataset.component
        self.pending, self.rows, self.checks = None, [], []
        # Largest relative gap between the audit's scores after an update and the replay's own scores of the same block.
        self.expected, self.mismatch = {}, 0.0

    # Scaled unmodified windows at the given ends that have one, with those ends.
    def twin_windows(self, node, ends):
        values, valid = self.twin_fleet[node]
        ok = ends[valid[ends]]
        return (scaled(self.adapter.base_model, gather_windows(values, ok, self.window)) if len(ok) else None), ok

    # Labels of the pending update from this block's fault rows and unmodified rows under the three states.
    def label(self, windows, segments):
        snapshot, hour, changed = self.pending
        offset = 0
        for node, ends in segments:
            n, part = len(ends), slice(offset, offset + len(ends))
            offset += n
            i = self.adapter.index.get(node)
            if i not in changed or node not in self.twin_fleet or node not in self.taus:
                continue
            tau = self.taus[node]
            stream = as_input(self.adapter, scaled(self.adapter.base_model, windows[part]))
            own = [node_scores(self.adapter, p, stream, i) for p in (None, snapshot, self.adapter.params)]
            self.expected[node] = (part, own[2])
            twin_x, twin_ends = self.twin_windows(node, ends)
            twin = (
                [node_scores(self.adapter, p, as_input(self.adapter, twin_x), i) for p in (None, snapshot, self.adapter.params)]
                if twin_x is not None
                else [np.zeros(0)] * 3
            )
            injected = overlay.episode_flags(self.component, node, self.stamps[ends])[0]
            fault = injected & np.isin(ends, twin_ends)
            on_twin = np.isin(twin_ends, ends[fault])
            self.rows.append(
                dict(node=node, hour=hour, rows=n, injected_rows=int(injected.sum()), fault_rows=int(fault.sum()), twin_rows=len(twin_ends),
                     tau=tau, **tallies("fault", [s[fault] for s in own], tau), **tallies("fault_twin", [s[on_twin] for s in twin], tau),
                     **tallies("twin", twin, tau))
            )

    def changed_nodes(self, snapshot):
        diff = torch.zeros(len(self.adapter.nodes))
        for name, p in self.adapter.params.items():
            diff = torch.maximum(diff, (p.detach() - snapshot[name]).abs().reshape(len(diff), -1).amax(dim=1))
        return set(torch.nonzero(diff > 0).flatten().tolist())

    def step(self, windows, stamp, segments):
        self.expected = {}
        if self.pending is not None:
            self.label(windows, segments)
        self.adapter.register([node for node, _ in segments])
        snapshot = {name: p.detach().clone() for name, p in self.adapter.params.items()}
        out = self.policy.step(windows, stamp, segments)
        for part, expected in self.expected.values():
            gap = np.abs(out[0][part] - expected) / np.maximum(np.abs(out[0][part]), SCORE_FLOOR)
            self.mismatch = max(self.mismatch, float(gap.max()) if len(gap) else 0.0)
        changed = self.changed_nodes(snapshot)
        self.checks += [dict(node=n, hour=stamp) for n in self.adapter.nodes if self.adapter.index[n] in changed and n in self.taus]
        self.pending = (snapshot, stamp, changed)
        return out

    def frames(self):
        return pd.DataFrame(self.rows), pd.DataFrame(self.checks)


def reference_dir(detector, seed):
    return CONFIGURATION_RESULTS / "cpu-partition" / f"{detector}_s{seed}" / "audit_reference"


# Alarm threshold of one node, the q0.99 of its frozen scores over its reference windows, written once.
def node_reference(task):
    detector, seed, node, rows, threads = task
    path = reference_dir(detector, seed) / f"{node}.npz"
    if path.exists():
        return f"{node}: done before"
    torch.set_num_threads(threads)
    base_model, _ = load_base_model("cpu-partition", detector, seed)
    window = base_model.config["window"]
    values, ends, _, _ = load_reference_node(CPU_PARTITION, node, x_columns(CPU_PARTITION), rows, window)
    scores = (
        np.concatenate([base_model.score(gather_windows(values, ends[s : s + BATCH], window)) for s in range(0, len(ends), BATCH)])
        if len(ends)
        else np.zeros(0)
    )
    tau = float(np.quantile(scores, ALARM_Q)) if len(scores) else np.nan
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(f".{os.getpid()}.tmp.npz")
    np.savez(part, tau=tau, windows=len(ends))
    part.replace(path)
    return f"{node}: tau {tau:.4g}, {len(ends):,} reference windows"


# Threshold of one node, None for a node without reference windows, which the audit leaves out.
def load_tau(detector, seed, node):
    with np.load(reference_dir(detector, seed) / f"{node}.npz") as f:
        tau = float(f["tau"])
    return tau if np.isfinite(tau) else None


def ensure_references(detector, seed, records, parallel, threads):
    nodes = sorted({p["node"] for r in records for p in json.loads((CPU_PARTITION.prep / "placements" / r).read_text())["placements"]})
    missing = [n for n in nodes if not (reference_dir(detector, seed) / f"{n}.npz").exists()]
    if not missing:
        return
    mask = reference_mask(CPU_PARTITION)
    tasks = [(detector, seed, n, mask[mask.node == n], threads) for n in missing]
    with ProcessPoolExecutor(min(parallel, len(tasks))) as ex:
        for line in ex.map(node_reference, tasks, chunksize=1):
            print(f"  reference {line}", flush=True)


# Output folder of an audit case, beside the plain Local case.
def audit_dir(c):
    plain = case_dir(c)
    return plain.with_name(plain.name.replace("node_local", NAME, 1))


# The audit keeps its own rows, so the replay's ledger is dropped.
class NoLedger:
    def add(self, *args, **kwargs):
        pass


def run_case(c):
    out = audit_dir(c)
    if (out / "summary.json").exists():
        return f"{out.relative_to(CONFIGURATION_RESULTS)}: done before"
    torch.manual_seed(0)
    torch.set_num_threads(c.threads)
    started, ctx = time.perf_counter(), prepare_case(c)
    policy = AdapterPolicy(LinearAdapter(ctx.base_model, ctx.forecaster), SETTING["steps"])
    stamps, data = load_fleet(ctx.dataset, ctx.nodes, ctx.channels, ctx.window, ctx.seed_start, ctx.end)
    with overlay.suspended():
        _, unmodified_data = load_fleet(ctx.dataset, ctx.paired_nodes, ctx.channels, ctx.window, ctx.seed_start, ctx.end)
    if c.variant == "clean":
        policy = LearnFromOriginal(policy, unmodified_data, ctx.window)
    taus = {n: load_tau(c.detector, c.seed, n) for n in ctx.nodes}
    unaudited = sorted(n for n, t in taus.items() if t is None)
    audit = UpdateAudit(policy, ctx, stamps, unmodified_data, {n: t for n, t in taus.items() if t is not None})
    replay(audit, stamps, data, ctx.window, NoLedger(), ctx.block)
    overlay.clear()
    rows, checks = audit.frames()
    out.mkdir(parents=True, exist_ok=True)
    rows.to_parquet(out / "labels.parquet", index=False)
    checks.to_parquet(out / "checks.parquet", index=False)
    summary = dict(detector=c.detector, seed=c.seed, record=c.record, family=c.family, variant=c.variant, smoke=c.smoke, nodes=ctx.nodes,
                   unaudited=unaudited, labels=len(rows), checks=len(checks), updates=int(policy.updates), score_mismatch=audit.mismatch,
                   seconds=round(time.perf_counter() - started))
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    name = out.relative_to(CONFIGURATION_RESULTS)
    return f"{name}: {len(checks):,} updates, {len(rows):,} labels, score mismatch {audit.mismatch:.2e}, {summary['seconds']} s"


def main():
    parser = argparse.ArgumentParser(description="audit of every Local update under the 9 C ramps, CPU partition development rotations")
    parser.add_argument("--detector", choices=("mlp_ae", "gru"), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--families", default=",".join(FAMILIES))
    parser.add_argument("--variants", default=",".join(VARIANTS))
    parser.add_argument("--records", default=",".join(PERIODS["development"]))
    parser.add_argument("--parallel", type=int, default=16)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument(
        "--smoke", action="store_true", help="first record, first fault, all data, two nodes over three days, into *_smoke folders"
    )
    args = parser.parse_args()
    records, families, variants = args.records.split(","), args.families.split(","), args.variants.split(",")
    if args.smoke:
        records, families, variants = records[:1], families[:1], variants[:1]
    ensure_references(args.detector, args.seed, records, args.parallel, args.threads)
    tasks = [case(args.detector, args.seed, r, "node_local", f, v, args.threads) for f in families for v in variants for r in records]
    for t in tasks:
        t.smoke = args.smoke
    print(f"{len(tasks)} audit cases, {args.parallel} parallel x {args.threads} threads", flush=True)
    with ProcessPoolExecutor(min(args.parallel, len(tasks))) as ex:
        for line in ex.map(run_case, tasks, chunksize=1):
            print(line, flush=True)


if __name__ == "__main__":
    main()
