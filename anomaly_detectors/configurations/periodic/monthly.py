import argparse
import json
import os
import time
from collections import namedtuple
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
import torch

from anomaly_detectors.configurations.periodic.refit_data import refit_period, minutes, segment_bounds, utc
from anomaly_detectors.configurations.periodic.events import chain_alarms, chain_segment, trailing_alarms
from anomaly_detectors.configurations.periodic.refit import CARRY, make_retrain_setup, score_segment, train_one
from anomaly_detectors.configurations.run_replay import FAMILIES
from anomaly_detectors.configurations.thresholds import padded_minutes
from anomaly_detectors.data.datasets import DATASETS, group_dataset, load_record, master_nodes, naive_utc
from anomaly_detectors.train import DETECTORS
from preprocessing.injection import overlay

# One detector per fleet or rack group, retrained fresh at the record's deployment and the month after. Blind keeps every window, filtered
# drops windows near its own alarms, oracle drops faulty and labelled windows and oracle_pert drops only faulty ones.
ARMS = ("blind", "filtered", "oracle", "oracle_pert")
EXTRA_ARMS = ("triggered",)
# On M100 these arms learn from the same refit data under every fault, so they train once per segment. Natural M100 rows come from the event
# chains.
FAMILY_FREE = ("oracle", "oracle_pert")
SMOKE = dict(train_windows=20_000, epochs=1, refit_nodes=4, case_nodes=2)
# One arm on one record for a list of faults, where None stands for the run without a fault.
MonthlyTask = namedtuple("MonthlyTask", "dataset group detector seed record arm families threads smoke")


def case_dir(retrain_setup, record_name, family, arm, smoke):
    return (
        retrain_setup.case_root
        / record_name.removesuffix(".json")
        / (family.replace(":", "k") if family else "natural")
        / (f"monthly_{arm}" + ("_smoke" if smoke else ""))
    )


# All nodes of the fleet or group learn. A smoke run keeps the case nodes plus a few others.
def refit_nodes(retrain_setup, case_nodes, smoke):
    every = master_nodes(retrain_setup.dataset)
    return (
        every
        if not smoke
        else sorted(set(case_nodes) | set([n for n in every if n not in case_nodes][: SMOKE["refit_nodes"] - len(case_nodes)]))
    )


# Frozen detector alarms over the first deployment's refit data, with the week before it seeding the trailing threshold.
def frozen_alarms(retrain_setup, nodes):
    c0, _, c1 = refit_period(retrain_setup.plan.deployments[0], retrain_setup.plan)
    frame, record = score_segment(
        retrain_setup, "frozen", retrain_setup.reference, c0 - minutes(retrain_setup.plan.seed_min), c0, c1, nodes
    )
    return trailing_alarms(frame, [record], retrain_setup.plan)


# Frozen alarms on the recorded telemetry, cached once per detector, seed and deployment pair. A faulty case rescores its placements on top.
def natural_frozen_alarms(retrain_setup, nodes, smoke):
    path = retrain_setup.root / "alarms" / f"frozen_{retrain_setup.plan.deployments[0]}{'_smoke' if smoke else ''}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    alarms = frozen_alarms(retrain_setup, nodes)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.parquet")
    alarms.to_parquet(tmp, index=False)
    os.replace(tmp, path)
    return alarms


# The M100 filtered arm masks the natural event chain's alarms, except that over the previous month the placements use the previous model's
# alarms on faulty data.
def m100_alarms_before(retrain_setup, record, placed):
    natural, (segment, model) = chain_alarms(retrain_setup), chain_segment(retrain_setup, record["previous"])
    frame, rec = score_segment(
        retrain_setup, record["previous"], model, utc(segment["seed_start"]), utc(segment["start"]), utc(segment["end"]), placed
    )
    keep = ~natural.node.isin(placed) | (natural.timestamp.astype("datetime64[ns]") < naive_utc(utc(record["previous"])))
    return pd.concat([natural[keep], trailing_alarms(frame, [rec], retrain_setup.plan)], ignore_index=True)


# Train the models for the record's deployment and the month after. The filtered arm scores its first model on every refit node to mask the
# second refit.
def train_pair(retrain_setup, record, arm, tag, nodes, alarms, smoke, log):
    models, size = [], dict(epochs=SMOKE["epochs"], train_windows=SMOKE["train_windows"]) if smoke else {}
    for i, deployment in enumerate((record["deployment"], record["following"])):
        c0, _, c1 = refit_period(deployment, retrain_setup.plan)
        flagged = padded_minutes(alarms, c0, c1, retrain_setup.plan.step_min, retrain_setup.plan.pad_min) if arm == "filtered" else None
        model = train_one(retrain_setup, arm, deployment, nodes, tag=tag, flagged=flagged, log=log, **size)
        if (model / CARRY).exists():
            raise RuntimeError(f"{model}: refit data below the minimum, not refit")
        models.append((deployment, model))
        if arm == "filtered" and i == 0:
            seed_start, start, end = segment_bounds(deployment, retrain_setup.plan)
            frame, rec = score_segment(retrain_setup, deployment, model, seed_start, start, end, nodes)
            alarms = pd.concat(
                [alarms[alarms.timestamp.astype("datetime64[ns]") < naive_utc(start)], trailing_alarms(frame, [rec], retrain_setup.plan)],
                ignore_index=True,
            )
    return models


# Score the case nodes under each model, with the rescored calibration week kept apart and, under a fault, the paired scores of the
# unmodified windows.
def score_pair(retrain_setup, models, nodes, perturbed):
    live, calib, paired_scores, records = [], [], [], []
    for deployment, model in models:
        seed_start, start, end = segment_bounds(deployment, retrain_setup.plan)
        frame, record = score_segment(retrain_setup, deployment, model, seed_start, start, end, nodes)
        live.append(frame[~frame.calib])
        calib.append(frame[frame.calib])
        records.append(record)
        if perturbed:
            with overlay.suspended():
                unmodified, _ = score_segment(retrain_setup, deployment, model, seed_start, start, end, nodes)
            paired_scores.append(unmodified[~unmodified.calib].rename(columns={"score": "twin_score"})[["node", "timestamp", "twin_score"]])
    return (
        pd.concat(live, ignore_index=True),
        pd.concat(calib, ignore_index=True),
        (pd.concat(paired_scores, ignore_index=True) if paired_scores else None),
        records,
    )


# Write one case folder. The ledger's update number is the index of the model that scored the row.
def write_case(out, led, calib, unmodified, records, models, summary):
    out.mkdir(parents=True, exist_ok=True)
    index = {d: i for i, (d, _) in enumerate(models)}
    led.assign(admitted=False, mutation_id=led.deployment.map(index).astype("int32"), decision_ts=led.timestamp).drop(
        columns="calib"
    ).to_parquet(out / "ledger.parquet", index=False)
    calib.drop(columns="calib").to_parquet(out / "calib.parquet", index=False)
    if unmodified is not None:
        unmodified.to_parquet(out / "twin.parquet", index=False)
    (out / "summary.json").write_text(
        json.dumps(dict(summary, segments=records, models=[str(m) for _, m in models], windows=int(len(led))), indent=1, default=str)
    )


# Natural models are shared by every record with the same deployment pair. M100 arms that ignore the fault share their models across a
# segment's faults.
def model_tag(retrain_setup, record_name, family, arm, smoke):
    stem = record_name.removesuffix(".json")
    if family is None:
        key = f"_natural_{retrain_setup.plan.deployments[0] if retrain_setup.dataset_name == 'cpu-partition' else stem}"
    elif retrain_setup.dataset_name == "m100" and arm in FAMILY_FREE:
        key = f"_{stem}_{arm}"
    else:
        key = f"_{stem}_{family.replace(':', 'k')}"
    return key + ("_smoke" if smoke else "")


def family_parts(family):
    name, k = family.split(":")
    return name, int(k)


# Run one arm on one record for the given faults, where None is the natural run. M100 arms that ignore the fault train once and score every
# fault.
def run_task(task):
    task = MonthlyTask(*task)
    torch.manual_seed(0)
    torch.set_num_threads(task.threads)
    started, lines = time.perf_counter(), []
    dataset = group_dataset(task.dataset, task.group)
    record = load_record(dataset, task.record)
    retrain_setup = make_retrain_setup(task.dataset, task.group, task.detector, task.seed, record)
    todo = [f for f in task.families if not (case_dir(retrain_setup, task.record, f, task.arm, task.smoke) / "summary.json").exists()]
    if not todo:
        return f"{task.record} {task.arm} {task.families}: done before"
    placed = sorted(p["node"] for p in record["placements"])[:SMOKE["case_nodes"] if task.smoke else None]
    nodes = refit_nodes(retrain_setup, placed, task.smoke)
    overlay.clear()
    first = todo[0]
    if first:
        overlay.register(dataset, record, *family_parts(first))
        overlay.label_episodes(task.arm in FAMILY_FREE)
    alarms = None
    if task.arm == "filtered" and task.dataset == "m100":
        alarms = m100_alarms_before(retrain_setup, record, placed)
    elif task.arm == "filtered":
        alarms = natural_frozen_alarms(retrain_setup, nodes, task.smoke)
        if first:
            inside = sorted({p["node"] for p in record["placements"]} & set(nodes))
            alarms = pd.concat([alarms[~alarms.node.isin(inside)], frozen_alarms(retrain_setup, inside)], ignore_index=True)
    models = train_pair(
        retrain_setup,
        record,
        task.arm,
        model_tag(retrain_setup, task.record, first, task.arm, task.smoke),
        nodes,
        alarms,
        task.smoke,
        lines.append,
    )
    summaries = [json.loads((m / "training_summary.json").read_text()) for _, m in models]
    for family in todo:
        if family:
            overlay.register(dataset, record, *family_parts(family))
        led, calib, unmodified, records = score_pair(retrain_setup, models, placed, bool(family))
        summary = dict(
            dataset=task.dataset,
            group=task.group,
            detector=task.detector,
            seed=task.seed,
            record=task.record,
            family=family,
            configuration=f"monthly_{task.arm}",
            arm=task.arm,
            nodes=placed,
            corpus_nodes=len(nodes),
            exposure=[s.get("exposure") for s in summaries],
            alarm_removed=[s.get("alarm_touched_windows_removed") for s in summaries],
            smoke=task.smoke,
            seconds=round(time.perf_counter() - started),
        )
        write_case(case_dir(retrain_setup, task.record, family, task.arm, task.smoke), led, calib, unmodified, records, models, summary)
        lines.append(f"{task.record} {family or 'natural'} {task.arm}: {len(led):,} windows, {summary['seconds']} s")
    overlay.clear()
    return "\n".join(lines[-len(todo):])


# Tasks of the requested arms on one record. M100 has no natural task here because its natural rows are the event chains.
def tasks(args, threads):
    families = [] if args.families == "natural" else args.families.split(",")
    out = []
    for arm in args.arms.split(","):
        natural = [None] if args.dataset == "cpu-partition" and arm != "oracle_pert" else []
        jobs = (
            [[f] for f in natural + families] if not (args.dataset == "m100" and arm in FAMILY_FREE) else ([families] if families else [])
        )
        out += [MonthlyTask(args.dataset, args.group, args.detector, args.seed, args.record, arm, job, threads, args.smoke) for job in jobs]
    return sorted(out, key=lambda t: t.arm != "filtered")


def main():
    parser = argparse.ArgumentParser(description="monthly retraining under injected faults on one placement record")
    parser.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    parser.add_argument("--group", type=int, default=1)
    parser.add_argument("--detector", choices=sorted(DETECTORS), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--record", required=True)
    parser.add_argument("--arms", default=",".join(ARMS))
    parser.add_argument("--families", default=",".join(FAMILIES))
    parser.add_argument("--parallel", type=int, default=4)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help=f"{SMOKE['case_nodes']} case nodes, {SMOKE['refit_nodes']} refit nodes, {SMOKE['train_windows']:,} windows x 1 epoch",
    )
    args = parser.parse_args()
    todo = tasks(args, args.threads)
    print(f"{len(todo)} tasks, {args.parallel} parallel x {args.threads} threads", flush=True)
    with ProcessPoolExecutor(max(1, min(args.parallel, len(todo)))) as ex:
        for line in ex.map(run_task, todo, chunksize=1):
            print(line, flush=True)


if __name__ == "__main__":
    main()
