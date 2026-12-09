import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from scipy.stats import ks_2samp

from anomaly_detectors.configurations.periodic.refit_data import utc
from anomaly_detectors.configurations.periodic.monthly import (SMOKE, MonthlyTask, case_dir, refit_nodes, family_parts, model_tag,
                                                               score_pair, write_case)
from anomaly_detectors.configurations.periodic.refit import CARRY, make_retrain_setup, score_segment, train_one
from anomaly_detectors.data.datasets import group_dataset, load_record
from preprocessing.injection import overlay

# Refit with the monthly blind recipe when a drift test fires. Each hour the fleet's mean log score over RECENT_H hours is compared with the
# REFERENCE_H hours before, and refits are at least GAP_D days apart.
RECENT_H, REFERENCE_H, ALPHA, GAP_D, MAX_REFITS = 24, 168, 0.005, 7, 12


def fleet_hourly(retrain_setup, label, model, start, end, nodes):
    frame, _ = score_segment(retrain_setup, label, model, start, start, end, nodes)
    hours = frame.timestamp.astype("datetime64[ns]").dt.floor("h")
    return np.log(np.maximum(frame.score.astype(np.float64), 1e-12)).groupby(hours).mean().sort_index()


# First hour at or after earliest where the two-sample Kolmogorov-Smirnov test rejects, or None when the series never drifts.
def kswin_detection(series, earliest):
    values, index = series.to_numpy(), series.index
    for i in range(REFERENCE_H + RECENT_H, len(values) + 1):
        if index[i - 1] < earliest:
            continue
        if ks_2samp(values[i - RECENT_H:i], values[i - RECENT_H - REFERENCE_H:i - RECENT_H]).pvalue < ALPHA:
            return index[i - 1]
    return None


# The chain starts with the monthly blind model at the deployment and refits after each detection until the record ends.
def triggered_models(retrain_setup, record, nodes, tag, log, size):
    first = record["deployment"]
    horizon = pd.Timestamp(record["horizon_end"]).tz_convert("UTC")
    models = [(first, train_one(retrain_setup, "blind", first, nodes, tag=tag, log=log, **size))]
    while len(models) <= MAX_REFITS:
        deployment, model = models[-1]
        start = utc(deployment)
        series = fleet_hourly(retrain_setup, deployment, model, start, horizon, nodes)
        hit = kswin_detection(series, (start + pd.Timedelta(days=GAP_D)).tz_localize(None))
        if hit is None:
            break
        nxt = (pd.Timestamp(hit) + pd.Timedelta(days=1)).normalize()
        if nxt.tz_localize("UTC") >= horizon:
            break
        date = nxt.strftime("%Y-%m-%d")
        retrain_setup.plan.deployments = tuple(d for d, _ in models) + (date,)
        model = train_one(retrain_setup, "triggered", date, nodes, tag=tag, log=log, **size)
        if (model / CARRY).exists():
            break
        models.append((date, model))
    retrain_setup.plan.deployments = tuple(d for d, _ in models)
    return models


# Takes the same task record as the monthly arms, with arm triggered and one fault.
def run_task(task):
    task = MonthlyTask(*task)
    torch.manual_seed(0)
    torch.set_num_threads(task.threads)
    started, lines = time.perf_counter(), []
    dataset = group_dataset(task.dataset, task.group)
    record = load_record(dataset, task.record)
    retrain_setup = make_retrain_setup(task.dataset, task.group, task.detector, task.seed, record)
    retrain_setup.plan = SimpleNamespace(**vars(retrain_setup.plan))
    family = task.families[0]
    if (case_dir(retrain_setup, task.record, family, "triggered", task.smoke) / "summary.json").exists():
        return f"{task.record} triggered {task.families}: done before"
    placed = sorted(p["node"] for p in record["placements"])[:SMOKE["case_nodes"] if task.smoke else None]
    nodes = refit_nodes(retrain_setup, placed, task.smoke)
    overlay.clear()
    if family:
        overlay.register(dataset, record, *family_parts(family))
    size = dict(epochs=SMOKE["epochs"], train_windows=SMOKE["train_windows"]) if task.smoke else {}
    models = triggered_models(retrain_setup, record, nodes, model_tag(retrain_setup, task.record, family, "blind", task.smoke),
                              lines.append, size)
    led, calib, unmodified, records = score_pair(retrain_setup, models, placed, bool(family))
    summary = dict(dataset=task.dataset, group=task.group, detector=task.detector, seed=task.seed, record=task.record, family=family,
                   configuration="monthly_triggered", arm="triggered", nodes=placed, corpus_nodes=len(nodes), refits=[d for d, _ in models],
                   smoke=task.smoke, seconds=round(time.perf_counter() - started))
    write_case(case_dir(retrain_setup, task.record, family, "triggered", task.smoke), led, calib, unmodified, records, models, summary)
    overlay.clear()
    refits = ", ".join(d for d, _ in models)
    return f"{task.record} {family or 'natural'} triggered: {len(models)} models ({refits}), {len(led):,} windows, {summary['seconds']} s"
