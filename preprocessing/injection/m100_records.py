import argparse
import json

from preprocessing.injection.placement import development_record, m100_fleet, minutes, node_blocks, node_placement, segment_bounds, utc
from preprocessing.m100.build import DEVELOPMENT_GROUP, GROUPS

# Seven two-month test segments from Aug 2021 to Sep 2022.
SEGMENTS = ("2021-08-01", "2021-10-01", "2021-12-01", "2022-02-01", "2022-04-01", "2022-06-01", "2022-08-01")
GRID_END = "2022-09-28 22:00:00+00:00"
CONTINUOUS_START, TEST_CUT_START = "2020-07-01", "2021-08-01"


def write(fleet, name, record):
    (fleet.prep / "placements" / name).write_text(json.dumps(record, indent=1, default=str))


def development():
    fleet = m100_fleet(DEVELOPMENT_GROUP)
    write(fleet, "m100.json", development_record(fleet))


# Segment k's node in one block, the k-th eligible node, else the first one earlier segments did not use, else the first eligible.
def block_choice(fleet, block, k, used, previous, deployment):
    eligible = []
    for node in block:
        found = node_placement(fleet, node, previous, deployment)
        if found is not None:
            eligible.append(found)
            if len(eligible) == k:
                return found, "k-th eligible"
    fresh = [p for p in eligible if p["node"] not in used]
    if fresh:
        return fresh[0], f"fallback: only {len(eligible)} eligible, first unused"
    return (eligible[0], f"fallback: only {len(eligible)} eligible, reused") if eligible else (None, "no eligible node")


# Placement record of test segment k, which ends with the following month or the grid end.
def segment_record(fleet, deployment, k, used):
    plan = fleet.plan
    i = list(plan.deployments).index(deployment)
    previous, following = plan.deployments[i - 1], plan.deployments[i + 1] if i + 1 < len(plan.deployments) else None
    horizon = min(segment_bounds(following, plan)[2], utc(GRID_END) + minutes(plan.step_min))
    placements, choices = [], []
    for b, block in enumerate(node_blocks(fleet)):
        found, how = block_choice(fleet, block, k, used, previous, deployment)
        choices.append(dict(block=b, node=found["node"] if found else None, rule=how))
        placements += [found] if found else []
    return dict(entity="m100", component=fleet.component, segment=k, previous=previous, deployment=deployment, following=following,
                horizon_end=horizon.isoformat(), episode_min=360, step_min=plan.step_min, placements=placements, choices=choices,
                skipped=[c["block"] for c in choices if c["node"] is None])


# The seven test segment records of one group and the records of the replays without faults over the whole test stream and the test cut.
def test_group(group):
    fleet, used = m100_fleet(group), set()
    for k, deployment in enumerate(SEGMENTS, start=1):
        record = segment_record(fleet, deployment, k, used)
        write(fleet, f"m100_test_seg{k}.json", record)
        used |= {p["node"] for p in record["placements"]}
    for name, start in (("m100_test_continuous.json", CONTINUOUS_START), ("m100_test_testcut.json", TEST_CUT_START)):
        write(fleet, name, dict(entity="m100", component=fleet.component, deployment=start, horizon_end=utc(GRID_END).isoformat(),
                                step_min=fleet.plan.step_min, placements=[]))


def cells(group):
    out = [("m100_dev", "m100.json")] if group == DEVELOPMENT_GROUP else []
    return out + [(f"m100_test_seg{k}", f"m100_test_seg{k}.json") for k in range(1, len(SEGMENTS) + 1)]


def main():
    parser = argparse.ArgumentParser(description="M100 placement records, the development record and the test segments of a group")
    parser.add_argument("--stage", choices=("development", "test"), required=True)
    parser.add_argument("--group", type=int, choices=range(GROUPS), default=DEVELOPMENT_GROUP)
    args = parser.parse_args()
    group = DEVELOPMENT_GROUP if args.stage == "development" else args.group
    (m100_fleet(group).prep / "placements").mkdir(parents=True, exist_ok=True)
    if args.stage == "development":
        development()
    else:
        test_group(group)


if __name__ == "__main__":
    main()
