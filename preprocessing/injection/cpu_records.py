import argparse
import json
from concurrent.futures import ProcessPoolExecutor

from preprocessing.injection.placement import cpu_fleet, development_record, find_stretch, placement_task, utc
from preprocessing.tables import master_nodes

# Rotations 1-7 deal the eligible pool nodes round-robin, and the test records keep each rotation's nodes with onsets for Aug and Sep 2026.
# Exposure records merge rotations so that 12, 54 or 109 nodes carry a fault at once.
ROTATIONS = 7
EXPOSURE = {"development": {12: 1, 54: 4, 109: 8}, "test": {12: 1, 109: 8}}
TEST_DATES = dict(previous="2026-07-01", deployment="2026-08-01", following="2026-09-01", horizon_end="2026-10-01T00:00:00+00:00")
# Late-onset records move each onset to the first eligible stretch of the late window, after three weeks of fault-free updates and two
# scored weeks.
LATE_WINDOWS = {"development": ("2026-05-15", "2026-06-01"), "test": ("2026-08-15", "2026-09-01")}
PREFIX = {"development": "zen4", "test": "zen4_test", "late_development": "zen4_late", "late_test": "zen4_test_late"}
DROPPED = ("placements", "skipped", "tried")


def record_path(fleet, kind, r):
    return fleet.prep / "placements" / (f"{PREFIX[kind]}.json" if r == 0 else f"{PREFIX[kind]}_rot{r}.json")


def write(path, record):
    path.write_text(json.dumps(record, indent=1, default=str))


def read_rotations(fleet, kind):
    return {r: json.loads(record_path(fleet, kind, r).read_text()) for r in range(ROTATIONS + 1)}


def scan(tasks, worker, workers):
    with ProcessPoolExecutor(workers) as ex:
        return dict(ex.map(worker, tasks, chunksize=1))


# Rotation 0 and rotations 1-7 of the development period, drawn from the nodes outside rotation 0.
def development(fleet, workers):
    base = development_record(fleet)
    write(record_path(fleet, "development", 0), base)
    focal = {p["node"] for p in base["placements"]}
    pool = [n for n in master_nodes(fleet) if n not in focal]
    found = scan([(fleet, n, base["previous"], base["deployment"]) for n in pool], placement_task, workers)
    eligible = sorted(n for n, p in found.items() if p is not None)
    skipped = sorted(n for n, p in found.items() if p is None)
    common = {k: v for k, v in base.items() if k not in DROPPED}
    for r in range(1, ROTATIONS + 1):
        write(record_path(fleet, "development", r),
              dict(common, rotation=r, placements=[found[n] for n in eligible[r - 1::ROTATIONS]], skipped=skipped, tried=[base["deployment"]]))


# Test records keep every rotation's nodes under the test deployment and drop the ineligible ones.
def test(fleet, workers):
    records = read_rotations(fleet, "development")
    nodes = [p["node"] for rec in records.values() for p in rec["placements"]]
    found = scan([(fleet, n, TEST_DATES["previous"], TEST_DATES["deployment"]) for n in nodes], placement_task, workers)
    for r, rec in records.items():
        kept = [found[p["node"]] for p in rec["placements"] if found[p["node"]] is not None]
        dropped = sorted(p["node"] for p in rec["placements"] if found[p["node"]] is None)
        out = {k: v for k, v in rec.items() if k not in DROPPED}
        write(record_path(fleet, "test", r), dict(out, **TEST_DATES, placements=kept, dropped_ineligible=dropped,
                                                 development_record=record_path(fleet, "development", r).name))


def late_task(task):
    fleet, node, window = task
    return node, find_stretch(fleet, node, utc(window[0]), utc(window[1]), latest=False)


# Every rotation's placements with the onset moved into the late window. The original onset is kept as first_scheduled.
def late_onset(fleet, workers, period="development"):
    records, window = read_rotations(fleet, period), LATE_WINDOWS[period]
    found = scan([(fleet, p["node"], window) for rec in records.values() for p in rec["placements"]], late_task, workers)
    for r, rec in records.items():
        kept = [dict(p, first=found[p["node"]].isoformat(), first_scheduled=p["first"]) for p in rec["placements"] if found[p["node"]] is not None]
        dropped = sorted(p["node"] for p in rec["placements"] if found[p["node"]] is None)
        out = {k: v for k, v in rec.items() if k not in DROPPED}
        out.update(placements=kept, dropped_ineligible=dropped, source_record=record_path(fleet, period, r).name, onset_window=list(window))
        write(record_path(fleet, f"late_{period}", r), out)


# Exposure records of both periods, the placements of the first rotations merged. Rotation 0's nodes stay the focal ones.
def exposure(fleet):
    for period, levels in EXPOSURE.items():
        for n, rotations in levels.items():
            records = [json.loads(record_path(fleet, period, r).read_text()) for r in range(rotations)]
            common = {k: v for k, v in records[0].items() if k not in DROPPED + ("rotation", "dropped_ineligible")}
            write(fleet.prep / "placements" / f"{PREFIX[period]}_mix{n}.json",
                  dict(common, rotations=list(range(rotations)), focal=sorted(p["node"] for p in records[0]["placements"]),
                       placements=[p for rec in records for p in rec["placements"]]))


def main():
    parser = argparse.ArgumentParser(description="CPU partition placement records, the development and test rotations, exposure and late onset")
    parser.add_argument("--workers", type=int, default=16)
    workers, fleet = parser.parse_args().workers, cpu_fleet()
    (fleet.prep / "placements").mkdir(parents=True, exist_ok=True)
    development(fleet, workers)
    test(fleet, workers)
    exposure(fleet)
    late_onset(fleet, workers, "development")
    late_onset(fleet, workers, "test")


if __name__ == "__main__":
    main()
