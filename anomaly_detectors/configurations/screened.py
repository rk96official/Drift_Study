import numpy as np

from anomaly_detectors.configurations.policy import PolicyWrapper
from preprocessing.sensor_checks import flags, load_limits

# A screened configuration puts a base configuration behind the sensor check. A flagged window counts as an alarm and never updates the
# model, and alpha 1e-5 catches every stuck placement within a day.
SCREEN_ALPHA, SCREEN_RULES = 1e-5, ("flatline", "rate")


# Sensor-check flags of every row of every replayed node, computed once from the loaded telemetry, which holds the fault in a faulty run.
class Screen:
    def __init__(self, channels, alpha=SCREEN_ALPHA, rules=SCREEN_RULES, dataset="cpu-partition"):
        self.limits, self.rules, self.rows = load_limits(alpha, channels, dataset), rules, {}

    def prepare(self, stamps, fleet):
        for node, (values, _) in fleet.items():
            per_rule, _ = flags(values, self.limits)
            self.rows[node] = np.logical_or.reduce([per_rule[r] for r in self.rules])

    def flagged(self, node, ends):
        rows = self.rows.get(node)
        return rows[ends] if rows is not None else np.zeros(len(ends), bool)


# Flagged windows are scored under the current state but kept out of the base policy's update.
class ScreenedPolicy(PolicyWrapper):
    def __init__(self, policy, sensor_screen):
        super().__init__(policy)
        self.sensor_screen = sensor_screen

    @property
    def screen(self):
        return self.sensor_screen

    def step(self, windows, stamp, node_ends):
        marks = [self.sensor_screen.flagged(n, e) for n, e in node_ends]
        flag = np.concatenate(marks) if marks else np.zeros(len(windows), bool)
        if not flag.any():
            return self.policy.step(windows, stamp, node_ends)
        kept = [(n, e[~m]) for (n, e), m in zip(node_ends, marks) if (~m).any()]
        held = [(n, e[m]) for (n, e), m in zip(node_ends, marks) if m.any()]
        scores, admitted, update_id = np.zeros(len(windows), np.float32), np.zeros(len(windows), bool), -1
        scores[flag] = self.policy.score(windows[flag], held)
        if (~flag).any():
            scores[~flag], admitted[~flag], update_id = self.policy.step(windows[~flag], stamp, kept)
        return scores, admitted, update_id


def build(case_setup, base_policy):
    return ScreenedPolicy(base_policy, Screen(case_setup.channels, dataset=case_setup.dataset.name))
