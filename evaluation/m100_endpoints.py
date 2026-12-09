import argparse
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from anomaly_detectors.configurations.run_replay import FAMILIES
from evaluation.m100_common import FR, OWN, PRIMARY, case_folder, case_root, cell_matched, cell_rows, k2, load_record, minute, out_dir, pair_table, test_cells
from evaluation.m100_rows import MONTHLY, SELECTIVE

# Both M100 endpoints of every configuration against trailing frozen. The change in D comes from the test cells with background alarms matched to 1.5 times
# trailing frozen, the change in event recall from the event read, and the published methods add the share of windows they learned from.
ROWS = ("node_local", "rate_matched", "fleet") + SELECTIVE + MONTHLY
REFERENCE = "chain:frozen @ node_all_q0.99"


# Admitted windows of one published-method case, faulty windows from onset or natural windows from deployment.
def selective_counts(task):
    detector, seed, group, record, inject, method = task
    folder = case_folder(case_root(group, detector, seed), record, inject, method)
    if not (folder / "summary.json").exists():
        return None
    rec = load_record(group, record)
    onsets = {p["node"]: minute(p["first"]) for p in rec["placements"]}
    led = pd.read_parquet(folder / "ledger.parquet", columns=["node", "timestamp", "admitted"], filters=[("node", "in", sorted(onsets))])
    t = led.timestamp.to_numpy().astype("datetime64[m]")
    keep = t >= (led.node.map(onsets).to_numpy().astype("datetime64[m]") if inject else minute(rec["deployment"]))
    return dict(kind="perturbed" if inject else "natural", method=method, admitted=int(led.admitted.to_numpy()[keep].sum()), windows=int(keep.sum()))


# Share of windows each published method learned from on the test cells, faulty windows from onset and natural windows from deployment.
def admitted_shares(detector, seed, workers):
    tasks = [(detector, seed, g, r, i, m) for g, _, r in test_cells() for i in (None, *FAMILIES) for m in SELECTIVE]
    with ProcessPoolExecutor(workers) as ex:
        counts = pd.DataFrame([r for r in ex.map(selective_counts, tasks, chunksize=8) if r])
    shares = counts.groupby(["method", "kind"])[["admitted", "windows"]].sum()
    return (shares.admitted / shares.windows).rename("share").reset_index()


# Node gains of one test cell at the matched alarm level, None when its rows are missing.
def matched_task(task):
    detector, seed, group, cell = task
    inj, nat = k2(cell_rows(detector, seed, group, cell, "injected")), cell_rows(detector, seed, group, cell, "natural")
    return None if inj.empty or nat.empty else cell_matched(inj, nat, PRIMARY, group, cell)


def matched_pairs(detector, seed, workers):
    tasks = [(detector, seed, g, name) for g, name, _ in test_cells()]
    with ProcessPoolExecutor(max(1, min(workers, len(tasks)))) as ex:
        gains = pd.concat([f for f in ex.map(matched_task, tasks, chunksize=1) if f is not None and len(f)])
    pairs = [(f"{m}:own_trailing", OWN) for m in ROWS] + [(FR, OWN)]
    return pair_table(gains, pairs).assign(point=f"matched {PRIMARY}")


# Endpoint rows with the change in D, the change in event recall and the admitted shares.
def endpoints(pairs, events, shares):
    matched = pairs[pairs.b == OWN].set_index("a")
    ev = events[events.b == REFERENCE].set_index("a")
    rows = []
    for m in ROWS:
        row = dict(configuration=m)
        spec, source = f"{m}:own_trailing", (f"chain:{m.removeprefix('monthly_')}" if m in MONTHLY else f"continuous:{m}") + " @ matched"
        if spec in matched.index:
            row.update(pert_mean=matched.loc[spec, "mean"], pert_lo_node=matched.loc[spec, "lo95_node"], pert_hi_node=matched.loc[spec, "hi95_node"])
        if source in ev.index:
            row.update(event_mean=ev.loc[source, "diff"], event_lo=ev.loc[source, "lo95"], event_hi=ev.loc[source, "hi95"])
        if m in set(shares.method):
            row.update({f"admitted_{k}": float(shares.loc[(shares.method == m) & (shares.kind == k), "share"].sum()) for k in ("perturbed", "natural")})
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="M100 endpoints, the change in D and in event recall of every configuration (after the event read)")
    parser.add_argument("--detector", choices=("mlp_ae", "gru"), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    events = pd.read_csv(out_dir(args.detector, args.seed, "events") / "pairs.csv")
    pairs = matched_pairs(args.detector, args.seed, args.workers)
    table = endpoints(pairs, events, admitted_shares(args.detector, args.seed, args.workers))
    table.to_csv(out_dir(args.detector, args.seed, "cover_crossed") / "endpoints.csv", index=False)
    levels = out_dir(args.detector, args.seed, "levels_crossed")
    pairs[pairs.a == FR].to_csv(levels / "pairs.csv", index=False)
    events[events.a.str.startswith("level:frozen")].to_csv(levels / "events.csv", index=False)


if __name__ == "__main__":
    main()
