from collections import deque

import numpy as np

# The trailing threshold is the 0.99 quantile of a node's own scores over the previous 168 hours, recomputed every hour. Until enough scores
# exist it falls back to the fixed reference threshold. Alarms that a filtered retrain masks are padded by 60 minutes on both sides.
TRAIL_HOURS, ALARM_Q, PAD_MIN = 7 * 24, 0.99, 60


# Thresholds for every scored hour from the scores whose entry hour lies in the trailing window ending at that hour.
def trailing_taus(scored_hours, entries, scores, selected, quantiles, trail_hours, min_windows, tau_fixed):
    order = np.argsort(entries[selected], kind="stable")
    entry_sorted, score_sorted = entries[selected][order], scores[selected][order]
    unique_entries, starts = np.unique(entry_sorted, return_index=True)
    ends = np.r_[starts[1:], len(entry_sorted)]
    window, count, taus, next_entry = deque(), 0, {}, 0
    fixed = np.full(len(quantiles), tau_fixed)
    for h in np.unique(scored_hours):
        while next_entry < len(unique_entries) and unique_entries[next_entry] <= h:
            chunk = score_sorted[starts[next_entry]:ends[next_entry]]
            window.append((unique_entries[next_entry], chunk))
            count += len(chunk)
            next_entry += 1
        while window and window[0][0] <= h - trail_hours:
            count -= len(window.popleft()[1])
        taus[h] = np.quantile(np.concatenate([c for _, c in window]), quantiles) if count >= min_windows else fixed
    return taus


# Per-window thresholds of a ledger made of model segments. Column 0 holds the segment's fixed threshold, the rest the trailing quantiles of
# that segment alone.
def ledger_taus(ledger, segments, quantiles, min_windows, trail_hours=TRAIL_HOURS):
    taus = np.empty((len(ledger), len(quantiles) + 1), np.float32)
    hours = ledger.timestamp.to_numpy().astype("datetime64[m]").astype(np.int64) // 60
    fixed = {s["deployment"]: s["tau_fixed"] for s in segments}
    for (deployment, node), idx in ledger.groupby(["deployment", "node"]).indices.items():
        tau_fixed = fixed[deployment]
        per_hour = trailing_taus(
            hours[idx],
            hours[idx] + 1,
            ledger.score.to_numpy()[idx],
            np.ones(len(idx), bool),
            quantiles,
            trail_hours,
            min_windows,
            tau_fixed,
        )
        taus[idx, 0] = tau_fixed
        taus[idx, 1:] = np.stack([per_hour[h] for h in hours[idx]])
    return taus


# Windows of a ledger above their own trailing threshold. Calibration rows count only when asked, since a refit scores its calibration week
# after the fact.
def ledger_alarms(ledger, segments, min_windows, live_calib, trail_hours=TRAIL_HOURS):
    ledger = ledger.assign(timestamp=ledger.timestamp.astype("datetime64[ns]"))
    tau = ledger_taus(ledger, segments, (ALARM_Q,), min_windows, trail_hours)[:, 1]
    live = np.ones(len(ledger), bool) if live_calib else ~ledger.calib.to_numpy(bool)
    high = (ledger.score.to_numpy() > tau) & live
    return ledger.loc[high, ["node", "timestamp"]]


# Grid minutes per node covered by the alarms inside [start, end), each alarm widened by pad_min on both sides.
def padded_minutes(alarms, start, end, step_min, pad_min=PAD_MIN):
    lo = start.tz_convert("UTC").tz_localize(None).to_datetime64() - np.timedelta64(pad_min, "m")
    hi = end.tz_convert("UTC").tz_localize(None).to_datetime64() + np.timedelta64(pad_min, "m")
    inside = alarms[(alarms.timestamp >= lo) & (alarms.timestamp < hi)]
    offsets = np.arange(-pad_min, pad_min + 1, step_min).astype("timedelta64[m]")
    return {node: np.unique((group.timestamp.to_numpy()[:, None] + offsets[None, :]).ravel()) for node, group in inside.groupby("node")}
