from contextlib import contextmanager

import numpy as np
import pandas as pd

from preprocessing.injection.families import AGGREGATES, inject, is_heat
from preprocessing.injection.physical import inject_node, load_ceilings, load_model, physical
from preprocessing.tables import load_node as load_clean

# Injected cells per (component, node). Every later load of that node sees them in place of the recorded values.
PATCHES = {}
# Faulty minutes per (component, node), and whether this run labels them as faults so the oracle retrains can leave them out.
EPISODES = {}
STATE = {"suspended": False}


def clear():
    PATCHES.clear()
    EPISODES.clear()


def active():
    return bool(PATCHES or EPISODES)


def label_episodes(fault):
    for key, (minutes, _) in list(EPISODES.items()):
        EPISODES[key] = (minutes, bool(fault))


# Which loaded rows of a node carry the injected fault, and which of those are labelled as fault.
def episode_flags(component, node, stamps):
    entry = EPISODES.get((component, node))
    if entry is None or STATE["suspended"]:
        empty = np.zeros(len(stamps), bool)
        return empty, empty
    minutes, fault = entry
    injected = np.isin(stamps, minutes)
    return injected, injected & fault


# Loads inside this block see the fault-free recording.
@contextmanager
def suspended():
    STATE["suspended"] = True
    try:
        yield
    finally:
        STATE["suspended"] = False


def apply_patch(component, node, stamps, channels, values):
    patch = PATCHES.get((component, node))
    if patch is None or STATE["suspended"] or not len(stamps):
        return values
    patch_stamps, columns, patch_values = patch
    pos = np.searchsorted(stamps, patch_stamps)
    hit = (pos < len(stamps)) & (stamps[np.minimum(pos, len(stamps) - 1)] == patch_stamps)
    if not hit.any():
        return values
    values = values.copy()
    index = {c: j for j, c in enumerate(channels)}
    for j, column in enumerate(columns):
        if column in index:
            values[pos[hit], index[column]] = patch_values[hit, j]
    return values


# Telemetry of one node with any registered fault applied.
def load_node(dataset, node, channels, start=None, end=None):
    stamps, obs, values = load_clean(dataset, node, channels, start, end)
    return stamps, obs, apply_patch(dataset.component, node, stamps, channels, values)


# Register one fault family and strength on every placement of a record. The fault lasts from the placement's onset to the record's end.
def register(dataset, record, family, k):
    clear()
    episode = pd.Timedelta(minutes=record["episode_min"])
    horizon = pd.Timestamp(record["horizon_end"]).tz_convert("UTC")
    model = load_model(dataset) if physical(family) else None
    ceiling = load_ceilings(dataset) if is_heat(family) or physical(family) else None
    for placement in record["placements"]:
        first = pd.Timestamp(placement["first"]).tz_convert("UTC")
        if model is not None:
            PATCHES[(dataset.component, placement["node"])] = inject_node(dataset, record, placement, family, k, model, ceiling)
        else:
            metrics = placement["metrics"]
            columns = [m[a] for m in metrics for a in AGGREGATES if m.get(a)]
            stamps, _, values = load_clean(dataset, placement["node"], columns, first - 2 * episode, horizon)
            frame = dict(zip(columns, values.T))
            a = np.searchsorted(stamps, first.tz_localize(None).to_datetime64())
            b = np.searchsorted(stamps, horizon.tz_localize(None).to_datetime64())
            out = inject(stamps, frame, metrics, a, b, family, k, placement["sigma"], record["episode_min"], placement["corr"], ceiling)
            PATCHES[(dataset.component, placement["node"])] = (np.asarray(stamps[a:b], "datetime64[ns]"), columns,
                                                               np.stack([out[c] for c in columns], axis=1).astype(np.float32))
        minutes = np.arange(first.tz_localize(None).to_datetime64(), horizon.tz_localize(None).to_datetime64(), np.timedelta64(record["step_min"], "m"))
        EPISODES[(dataset.component, placement["node"])] = (np.unique(np.asarray(minutes, "datetime64[ns]")), False)
