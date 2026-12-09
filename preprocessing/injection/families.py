import re

import numpy as np

# General fault families and their strengths k in reference standard deviations. Stuck and correlation break take no k. Heat ramps raise
# temperatures by k degrees C over their own length at unchanged power, never above the fleet ceiling.
FAMILIES = ("offset", "ramp", "variance", "stuck", "corr_break")
AGGREGATES = ("avg", "min", "max", "std")
HEAT = re.compile(r"heat(\d+)([hd])")
UNIT_MIN = {"h": 60, "d": 1440}


def heat_length(family):
    match = HEAT.fullmatch(family)
    return int(match.group(1)) * UNIT_MIN[match.group(2)] if match else None


def is_heat(family):
    return heat_length(family) is not None


# True for a temperature sensor of either fleet, the channels the heat faults move.
def temperature_metric(name):
    return name.startswith("temperaturereading__") or "_temp" in name


# Raise readings by a shift without pushing them past the ceiling. A reading already above it stays as recorded.
def raised(values, shift, ceiling):
    out = values + shift
    return np.where(out > ceiling, np.maximum(values, ceiling), out)


# Ramp factor of every row, rising from 0 to 1 over the ramp length and then held. An offset is 1 throughout.
def ramp_factor(minutes, episode_min, family):
    length = episode_min if family == "ramp" else heat_length(family)
    return np.ones(len(minutes)) if length is None else np.minimum(1.0, (minutes + 1.0) / length)


# Value of a column one episode length earlier, or the row's own value when that earlier row is missing.
def lagged(stamps, column, rows, episode_min):
    target = stamps[rows] - np.timedelta64(int(episode_min), "m")
    pos = np.searchsorted(stamps, target)
    hit = (pos < len(stamps)) & (stamps[np.minimum(pos, len(stamps) - 1)] == target)
    out = column[rows].copy()
    out[hit] = column[pos[hit]]
    return out


# Faulty copies of a node's group columns over rows [first, last). Offsets move avg, min and max together, variance widens deviations by 1 +
# k, stuck holds the last value before onset, and heat adds k degrees C up to the ceiling.
def inject(stamps, frame, metrics, first, last, family, k, sigma, episode_min, corr, ceiling=None):
    rows = np.arange(first, last)
    minutes = (stamps[rows] - stamps[first]) / np.timedelta64(1, "m")
    out = {m[a]: frame[m[a]][rows].astype(np.float64).copy() for m in metrics for a in AGGREGATES if m.get(a)}
    if family not in FAMILIES and not is_heat(family):
        raise SystemExit(f"unknown family {family}")
    for m in metrics:
        avg, low, high, std = (m.get(a) for a in AGGREGATES)
        levels = [c for c in (avg, low, high) if c]
        if is_heat(family):
            if temperature_metric(m["name"]):
                for c in levels:
                    out[c] = raised(out[c], ramp_factor(minutes, episode_min, family) * k, ceiling.get(c, np.inf))
        elif family in ("offset", "ramp"):
            for c in levels:
                out[c] += ramp_factor(minutes, episode_min, family) * k * sigma[avg]
        elif family == "variance" and std:
            out[std] *= 1 + k
            if low:
                out[low] = out[avg] - (out[avg] - out[low]) * (1 + k)
            if high:
                out[high] = out[avg] + (out[high] - out[avg]) * (1 + k)
        elif family == "variance":
            block = (minutes // episode_min).astype(int)
            for b in np.unique(block):
                sel = block == b
                centre = np.nanmean(out[avg][sel]) if np.isfinite(out[avg][sel]).any() else 0.0
                out[avg][sel] = centre + (out[avg][sel] - centre) * (1 + k)
        elif family == "stuck":
            finite = np.flatnonzero(np.isfinite(frame[avg][:first]))
            level = frame[avg][finite[-1]] if len(finite) else np.nan
            for c in levels:
                out[c][:] = level
            if std:
                out[std][:] = 0.0
        elif family == "corr_break" and m["name"] == corr:
            for c in levels + ([std] if std else []):
                out[c] = lagged(stamps, frame[c], rows, episode_min)
    return {c: v.astype(np.float32) for c, v in out.items()}
