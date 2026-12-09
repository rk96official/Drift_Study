import argparse

from preprocessing.cpu_partition.config import COMPUTE_COMPONENTS
from preprocessing.cpu_partition.episodes import build_episodes
from preprocessing.cpu_partition.gate_labels import build_gate_labels
from preprocessing.cpu_partition.jobs import build_job_registry, build_slurm_context
from preprocessing.cpu_partition.masters import build_channel_availability, build_masters, stage_by_node, write_topology
from preprocessing.cpu_partition.node_events import build_node_events
from preprocessing.cpu_partition.reference_mask import build_reference_mask
from preprocessing.cpu_partition.sample_labels import build_sample_labels
from preprocessing.cpu_partition.sensor_catalog import build_catalog, connect

# The stages in run order, from the raw telemetry and Slurm records to the master tables, the labels and the reference mask.
STAGES = {
    "catalog": lambda con, args: [build_catalog(con, c) for c in args.components],
    "jobs": lambda con, args: build_job_registry(con),
    "context": lambda con, args: [build_slurm_context(con, c) for c in args.components],
    "stage": lambda con, args: [stage_by_node(con, c) for c in args.components],
    "master": lambda con, args: [build_masters(con, c, args.nodes) for c in args.components],
    "topology": lambda con, args: write_topology(con),
    "events": lambda con, args: build_node_events(con),
    "episodes": lambda con, args: build_episodes(con),
    "gate_labels": lambda con, args: build_gate_labels(),
    "sample_labels": lambda con, args: build_sample_labels(con),
    "reference": lambda con, args: build_reference_mask(con),
    "channels": lambda con, args: build_channel_availability(con),
}


def main():
    parser = argparse.ArgumentParser(description="CPU partition preprocessing, from the raw telemetry pull to the per-node master tables and labels")
    parser.add_argument("--stages", nargs="+", default=list(STAGES), choices=list(STAGES))
    parser.add_argument("--components", nargs="+", default=COMPUTE_COMPONENTS, choices=COMPUTE_COMPONENTS)
    parser.add_argument("--nodes", nargs="*", help="limit the master stage to these host names")
    args = parser.parse_args()
    con = connect()
    for stage, run in STAGES.items():
        if stage in args.stages:
            print(f"=== {stage} ===", flush=True)
            run(con, args)


if __name__ == "__main__":
    main()
