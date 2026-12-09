import numpy as np


# Which nodes a configuration replays, which of them are paired with their unmodified windows and which variants it runs.
def scope(nodes="placements", variants=("faulty_data",), paired="all"):
    return dict(nodes=nodes, paired=paired, variants=variants)


# The screen of a configuration without the sensor check. It flags nothing.
class NoScreen:
    def prepare(self, stamps, fleet):
        pass

    def flagged(self, node, ends):
        return np.zeros(len(ends), bool)


# Scores an hour block, labels the windows allowed to update the model and applies one update. Every policy and wrapper offers the same
# methods, and node_ends always lists each node with the ends of its windows in the block.
class Policy:
    name = "frozen"

    def __init__(self, detector, steps=1):
        self.detector, self.steps, self.updates = detector, steps, 0
        self.screen, self.own_threshold = NoScreen(), None

    # A change of state that must happen once per block before any window is scored.
    def pre_block(self, windows, stamp):
        pass

    def score(self, windows, node_ends):
        return self.detector.score(windows)

    # Returns the scores, the admitted mask and the update number, which is -1 when nothing was admitted.
    def step(self, windows, stamp, node_ends):
        scores = self.score(windows, node_ends)
        labels = self.select(windows, scores, stamp)
        return scores, labels != 0, self.learn(windows, labels)

    def select(self, windows, scores, stamp):
        return self.admit(windows, scores, stamp).astype(np.int8)

    def admit(self, windows, scores, stamp):
        return np.zeros(len(scores), bool)

    def learn(self, windows, labels):
        admitted = labels != 0
        if not admitted.any():
            return -1
        self.apply_update(windows, admitted)
        self.updates += 1
        return self.updates

    def apply_update(self, windows, admitted):
        self.detector.update(windows[admitted], self.steps)


# Base of the classes that wrap a policy. Each method passes through unless the wrapper changes it.
class PolicyWrapper:
    def __init__(self, policy):
        self.policy = policy

    @property
    def detector(self):
        return self.policy.detector

    @property
    def screen(self):
        return self.policy.screen

    @property
    def updates(self):
        return self.policy.updates

    @property
    def own_threshold(self):
        return self.policy.own_threshold

    def pre_block(self, windows, stamp):
        self.policy.pre_block(windows, stamp)

    def score(self, windows, node_ends):
        return self.policy.score(windows, node_ends)

    def step(self, windows, stamp, node_ends):
        return self.policy.step(windows, stamp, node_ends)

    def select(self, windows, scores, stamp):
        return self.policy.select(windows, scores, stamp)

    def learn(self, windows, labels):
        return self.policy.learn(windows, labels)


# The frozen detector never updates. Its thresholds are applied to the saved scores afterwards.
def build(case_setup):
    return Policy(case_setup.base_model)


def layout():
    return scope()
