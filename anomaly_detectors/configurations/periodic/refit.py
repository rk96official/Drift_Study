import json
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd

from anomaly_detectors.configurations.periodic.refit_data import INJECTED, refit_windows, cpu_plan, deployment_key, m100_plan, window_span
from anomaly_detectors.data.datasets import detector_root, group_dataset, model_dir, naive_utc
from anomaly_detectors.data.windows import gather_windows, window_validity
from anomaly_detectors.train import DETECTORS, new_detector, validation_thresholds
from preprocessing.injection.overlay import load_node
from preprocessing.injection.placement import x_columns

CHUNK, CARRY = 200_000, "carry_forward.json"


# Everything a retraining arm needs for one detector and seed. Refit models live under root.
def make_retrain_setup(dataset_name, group, detector, seed, record):
    dataset, folder = group_dataset(dataset_name, group), detector_root(dataset_name, group, detector, seed)
    plan = cpu_plan(record) if dataset_name == "cpu-partition" else m100_plan()
    return SimpleNamespace(
        dataset=dataset,
        dataset_name=dataset_name,
        detector=detector,
        seed=seed,
        plan=plan,
        window=DETECTORS[detector][1][dataset_name]["window"],
        channels=x_columns(dataset),
        root=folder / "periodic",
        reference=model_dir(dataset_name, detector, seed),
        case_root=folder,
    )


# The oracle leaves out labelled and fault windows, the fault-only oracle leaves out injected windows, and every other arm keeps all of
# them.
def exclusion(arm):
    return INJECTED if arm == "oracle_pert" else arm == "oracle"


def model_folder(root, arm, deployment, tag=""):
    return root / "models" / f"{arm}_{deployment_key(deployment)}{tag}"


# One monthly refit of a fresh detector on the arm's refit data. Refit data that is too small leaves a carry-forward note instead of a
# model.
def train_one(retrain_setup, arm, deployment, nodes, tag="", flagged=None, epochs=None, train_windows=None, log=print):
    out = model_folder(retrain_setup.root, arm, deployment, tag)
    if (out / "training_summary.json").exists() or (out / CARRY).exists():
        return out
    started, plan = time.perf_counter(), retrain_setup.plan
    rng = np.random.default_rng([retrain_setup.seed, list(plan.deployments).index(deployment)])
    sets, stats = refit_windows(
        retrain_setup.dataset,
        plan,
        retrain_setup.window,
        nodes,
        retrain_setup.channels,
        deployment,
        rng,
        exclusion(arm),
        train_windows or retrain_setup.dataset.train_windows,
        flagged if arm == "filtered" else None,
    )
    out.mkdir(parents=True, exist_ok=True)
    if sets is None:
        (out / CARRY).write_text(
            json.dumps(dict(deployment=deployment, arm=arm, reason="refit data below 25 % of its expected windows", **stats), indent=2)
        )
        return out
    model = new_detector(retrain_setup.detector, retrain_setup.dataset_name, len(retrain_setup.channels), retrain_setup.seed, epochs)
    model.fit_scaler(sets["scaler"])
    model.fit(sets["train"], sets["validation"], log=log)
    thresholds = validation_thresholds(model.score(sets["validation"]))
    model.save_state(out)
    summary = dict(
        arm=arm,
        deployment=deployment,
        seed=retrain_setup.seed,
        init_dir=None,
        **stats,
        train_windows=int(len(sets["train"])),
        validation_windows=int(len(sets["validation"])),
        thresholds=thresholds,
        history=model.history,
        seconds=round(time.perf_counter() - started),
    )
    (out / "training_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    log(f"  refit {arm} {deployment}: thresholds {thresholds}, {summary['seconds']} s")
    return out


# The model live at a deployment is its own refit, or for a carried deployment the latest earlier refit, or the reference model when there
# is none.
def live_model(retrain_setup, arm, deployment, tag=""):
    for d in reversed(list(retrain_setup.plan.deployments)[:list(retrain_setup.plan.deployments).index(deployment) + 1]):
        folder = model_folder(retrain_setup.root, arm, d, tag)
        if not (folder / CARRY).exists():
            return folder
    return retrain_setup.reference


# Scores of every valid window of one node ending in [seed_start, end), marking the calibration week before start.
def score_node(model, retrain_setup, node, seed_start, start, end):
    stamps, obs, values = load_node(
        retrain_setup.dataset,
        node,
        retrain_setup.channels,
        seed_start - pd.Timedelta(window_span(retrain_setup.window, retrain_setup.plan)),
        end,
    )
    valid = window_validity(obs, values, retrain_setup.window)[0] & (stamps >= naive_utc(seed_start))
    ends = np.flatnonzero(valid)
    if not len(ends):
        return None
    scores = np.concatenate(
        [model.score(gather_windows(values, ends[i : i + CHUNK], retrain_setup.window)) for i in range(0, len(ends), CHUNK)]
    )
    return pd.DataFrame(dict(node=node, timestamp=stamps[ends], score=scores.astype(np.float32), calib=stamps[ends] < naive_utc(start)))


# Score one segment with its model, refusing a model whose refit data ends after the scored start.
def score_segment(retrain_setup, label, folder, seed_start, start, end, nodes):
    summary = json.loads((folder / "training_summary.json").read_text())
    corpus_end = summary.get("corpus", [None, None])[1]
    if corpus_end is not None and pd.Timestamp(corpus_end) > start:
        raise SystemExit(f"{folder}: corpus ends {corpus_end}, after the scored start {start}")
    model = DETECTORS[retrain_setup.detector][0].load_state(folder)
    frames = [f for f in (score_node(model, retrain_setup, node, seed_start, start, end) for node in nodes) if f is not None]
    frame = pd.concat(frames, ignore_index=True).assign(deployment=label)
    record = dict(
        deployment=label,
        model_dir=str(folder),
        seed_start=seed_start.isoformat(),
        start=start.isoformat(),
        end=end.isoformat(),
        corpus_end=corpus_end,
        tau_fixed=summary["thresholds"]["q0.99"],
        windows=int((~frame.calib).sum()),
        calib_windows=int(frame.calib.sum()),
    )
    return frame, record
