import warnings

import numpy as np
import pandas as pd

# The level model sees nine statistics per channel and hour, all taken from earlier hours and scaled by the node's anchor month. Seven
# describe the last week of hourly medians and widths, two the week before. A channel with less than half a week of data is left out.
CHANNEL_FEATURES = ("b_q10", "b_q50", "b_q90", "b_max", "p_q50", "p_q90", "b_width", "b_zero", "b_fill")
TRAIL_H, MIN_FILL = 168, 0.5


# Hours since the epoch in UTC.
def hours_of(stamps):
    return stamps.astype("datetime64[m]").astype(np.int64) // 60


def hour_of(day):
    return int(pd.Timestamp(day).timestamp() // 3600)


# Column quantiles that skip missing values, using numpy's linear rule from one sort.
def column_quantiles(part, qs):
    ordered, count = np.sort(part, axis=0), np.isfinite(part).sum(axis=0)
    columns, last = np.arange(part.shape[1]), np.maximum(count - 1, 0)
    out = []
    for q in qs:
        position = last * q
        low = np.floor(position).astype(int)
        high = np.minimum(low + 1, last)
        out.append(np.where(count > 0, ordered[low, columns] + (ordered[high, columns] - ordered[low, columns]) * (position - low), np.nan))
    return out


# Hourly median and interquartile width of every channel.
def hourly(stamps, values):
    frame = pd.DataFrame(values).groupby(hours_of(stamps))
    quartiles = frame.quantile([0.25, 0.75])
    width = quartiles.xs(0.75, level=1).to_numpy(float) - quartiles.xs(0.25, level=1).to_numpy(float)
    medians = frame.median()
    return medians.index.to_numpy(), medians.to_numpy(float), width


# Median and spread of each channel's hourly medians over the anchor month, and its median hourly width.
def anchor_stats(uniq, M, W, anchor):
    a, b = np.searchsorted(uniq, [hour_of(anchor[0]), hour_of(anchor[1])])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        med, q01, q25, q75, q99 = np.nanquantile(M[a:b], [0.5, 0.01, 0.25, 0.75, 0.99], axis=0)
        width = np.nanmedian(W[a:b], axis=0)
    scale = np.where(q75 - q25 > 0, q75 - q25, np.where(q99 - q01 > 0, q99 - q01, np.maximum(0.01 * np.abs(med), 1e-3)))
    return med, scale, width


# Features of every channel at each wanted hour, using only the hours before it.
def channel_features(uniq, M, W, stats, wanted):
    med, scale, width = stats
    out = np.full((len(wanted), M.shape[1], len(CHANNEL_FEATURES)), np.nan, np.float32)
    eps = 0.01 * scale
    with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
        warnings.simplefilter("ignore")
        for i, t in enumerate(wanted):
            p0, b0, end = np.searchsorted(uniq, [t - 2 * TRAIL_H, t - TRAIL_H, t])
            B, P, WB = M[b0:end], M[p0:b0], W[b0:end]
            fill = np.isfinite(B).sum(axis=0) / TRAIL_H
            if not len(B):
                continue
            q10, q50, q90, q100 = column_quantiles(B, [0.1, 0.5, 0.9, 1.0])
            pq50, pq90 = column_quantiles(P, [0.5, 0.9]) if len(P) else (np.full(M.shape[1], np.nan),) * 2
            wb = column_quantiles(WB, [0.5])[0]
            known = np.isfinite(WB)
            zero = np.where(known.sum(axis=0) > 0, (WB == 0).sum(axis=0) / np.maximum(known.sum(axis=0), 1), np.nan)
            feats = [
                (q10 - med) / scale,
                (q50 - med) / scale,
                (q90 - med) / scale,
                (q100 - med) / scale,
                (pq50 - med) / scale,
                (pq90 - med) / scale,
                np.log((wb + eps) / (width + eps)),
                zero,
                fill,
            ]
            block = np.stack(feats, axis=1)
            block[fill < MIN_FILL] = np.nan
            block[:, -1] = fill
            out[i] = block
    return out


# One row per wanted hour with the features of all channels side by side.
def hour_rows(stamps, values, wanted, anchor):
    uniq, M, W = hourly(stamps, values)
    X = channel_features(uniq, M, W, anchor_stats(uniq, M, W, anchor), np.asarray(wanted))
    return X.transpose(0, 2, 1).reshape(len(wanted), -1)


def hour_columns(n_channels):
    return [f"{f}_{p}" for f in CHANNEL_FEATURES for p in range(n_channels)]
