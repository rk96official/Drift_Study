import numpy as np
import pandas as pd

from anomaly_detectors.configurations.policy import PolicyWrapper
from anomaly_detectors.data.windows import gather_windows, window_validity
from preprocessing.injection.overlay import load_node

BLOCK_MIN = 60


# Telemetry of every node on one shared time grid, each with the mask of rows that end a valid window.
def load_fleet(dataset, nodes, channels, window, start=None, end=None):
    stamps, fleet = None, {}
    for node in nodes:
        node_stamps, obs, values = load_node(dataset, node, channels, start, end)
        if stamps is None:
            stamps = node_stamps
        elif len(node_stamps) != len(stamps) or (node_stamps != stamps).any():
            raise ValueError(f"{node} is not on the shared grid")
        fleet[node] = (values, window_validity(obs, values, window)[0])
    return stamps, fleet


# Every valid window ending inside rows [first, last), with the window ends of each node.
def block_windows(fleet, first, last, window):
    parts, index = [], []
    for node, (values, valid) in fleet.items():
        ends = np.flatnonzero(valid[first:last]) + first
        if len(ends):
            parts.append(gather_windows(values, ends, window))
            index.append((node, ends))
    return (np.concatenate(parts) if parts else None), index


# Replay the stream one hour at a time. Each block is scored under the current model before the policy may update it, so nothing sees the
# future.
def replay(policy, stamps, fleet, window, ledger, block_rows):
    for first in range(window - 1, len(stamps), block_rows):
        last = min(first + block_rows, len(stamps))
        windows, node_ends = block_windows(fleet, first, last, window)
        if windows is None:
            continue
        scores, admitted, update_id = policy.step(windows, stamps[first], node_ends)
        offset = 0
        for node, ends in node_ends:
            part = slice(offset, offset + len(ends))
            ledger.add(node, stamps[ends], scores[part], admitted[part], update_id, stamps[first], policy.screen.flagged(node, ends))
            offset += len(ends)


# Every scored window with its score at that moment, whether it was admitted, the update it fed, its block and whether the sensor check
# flagged it.
class Ledger:
    def __init__(self):
        self.nodes, self.stamps, self.scores, self.admitted, self.update_ids, self.decisions, self.screened = [], [], [], [], [], [], []

    def add(self, node, stamps, scores, admitted, update_id, decision, screened):
        self.nodes.append(np.full(len(stamps), node, dtype=object))
        self.stamps.append(stamps)
        self.scores.append(scores.astype(np.float32))
        self.admitted.append(np.asarray(admitted, bool))
        self.update_ids.append(np.where(admitted, update_id, -1).astype(np.int32))
        self.decisions.append(np.full(len(stamps), decision, dtype="datetime64[ns]"))
        self.screened.append(np.asarray(screened, bool))

    # The update number is saved in the mutation_id column that the reads expect.
    def frame(self):
        return pd.DataFrame(dict(node=np.concatenate(self.nodes), timestamp=np.concatenate(self.stamps), score=np.concatenate(self.scores),
                                 admitted=np.concatenate(self.admitted), mutation_id=np.concatenate(self.update_ids),
                                 decision_ts=np.concatenate(self.decisions), screened=np.concatenate(self.screened)))

    def summary(self):
        admitted, update_ids = np.concatenate(self.admitted), np.concatenate(self.update_ids)
        return dict(windows=int(len(admitted)), admitted=int(admitted.sum()), updates=int(len(np.unique(update_ids[update_ids >= 0]))))


# Learning from the original recordings. The ledger scores the windows with the added fault, but selection and update see the unmodified
# windows.
class LearnFromOriginal(PolicyWrapper):
    def __init__(self, policy, unmodified_fleet, window):
        super().__init__(policy)
        self.unmodified_fleet, self.window, self.unpaired = unmodified_fleet, window, 0

    # Unmodified windows of the block, their positions in the block and their window ends per node.
    def unmodified_block(self, windows, node_ends):
        parts, keep, unmodified_node_ends, offset = [], [], [], 0
        for node, ends in node_ends:
            n = len(ends)
            if node in self.unmodified_fleet:
                values, valid = self.unmodified_fleet[node]
                ok = valid[ends]
                self.unpaired += int((~ok).sum())
                if ok.any():
                    parts.append(gather_windows(values, ends[ok], self.window))
                    keep.append(offset + np.flatnonzero(ok))
                    unmodified_node_ends.append((node, ends[ok]))
            else:
                parts.append(windows[offset:offset + n])
                keep.append(offset + np.arange(n))
                unmodified_node_ends.append((node, ends))
            offset += n
        if not parts:
            return None, np.zeros(0, np.int64), []
        return np.concatenate(parts), np.concatenate(keep), unmodified_node_ends

    def step(self, windows, stamp, node_ends):
        scores = self.policy.score(windows, node_ends)
        admitted, update_id = np.zeros(len(windows), bool), -1
        unmodified, keep, unmodified_node_ends = self.unmodified_block(windows, node_ends)
        if unmodified is None:
            return scores, admitted, update_id
        labels = self.policy.select(unmodified, self.policy.score(unmodified, unmodified_node_ends), stamp)
        update_id = self.policy.learn(unmodified, labels)
        admitted[keep] = labels != 0
        return scores, admitted, update_id


# Paired scoring. Before the policy scores a block, the unmodified window paired with each window with an added fault inside [first, last)
# is scored by the same model state.
class PairedScoring(PolicyWrapper):
    def __init__(self, policy, stamps, unmodified_fleet, window, first, last):
        super().__init__(policy)
        self.stamps, self.unmodified_fleet, self.window, self.first, self.last = stamps, unmodified_fleet, window, first, last
        self.nodes, self.ends, self.scores = [], [], []

    def record(self, node_ends):
        for node, ends in node_ends:
            if node not in self.unmodified_fleet:
                continue
            ends = ends[(self.stamps[ends] >= self.first) & (self.stamps[ends] < self.last)]
            if not len(ends):
                continue
            self.nodes.append(np.full(len(ends), node, dtype=object))
            self.ends.append(self.stamps[ends])
            unmodified = gather_windows(self.unmodified_fleet[node][0], ends, self.window)
            self.scores.append(self.policy.score(unmodified, [(node, ends)]).astype(np.float32))

    # The per-block state change, like the M2N2 detrender, comes first so both copies of a window share the state.
    def step(self, windows, stamp, node_ends):
        self.policy.pre_block(windows, stamp)
        self.record(node_ends)
        return self.policy.step(windows, stamp, node_ends)

    def frame(self):
        if not self.scores:
            return pd.DataFrame(columns=["node", "timestamp", "twin_score"])
        return pd.DataFrame(
            dict(node=np.concatenate(self.nodes), timestamp=np.concatenate(self.ends), twin_score=np.concatenate(self.scores))
        )
