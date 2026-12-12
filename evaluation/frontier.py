import numpy as np
import pandas as pd

from anomaly_detectors.configurations.thresholds import trailing_taus

# A spec alarms when its log score exceeds its log base plus a margin b. D is the alarm share of the fault windows minus that of the
# unmodified windows, and gain and burden are relative to trailing frozen.
GRID = np.round(np.arange(-1.5, 3.0001, 0.05), 2)
BOOT, TRAIL_H, Q = 4000, 168, 0.99
REFERENCE = "frozen:own_trailing"
# Score given to windows the sensor check flagged. It sits above every base and margin, stays out of trailing thresholds and is exact in
# float32.
SCREENED_SCORE = float(2 ** 40)


# Trailing q0.99 threshold of every window, the fixed tau while fewer than min_windows scores fall in the 168 h before its hour.
def trailing(scores, hours, tau, min_windows):
    per_hour = trailing_taus(hours, hours + 1, scores, scores < SCREENED_SCORE, (Q,), TRAIL_H, min_windows, tau)
    lookup = {h: float(v[0]) for h, v in per_hour.items()}
    return np.array([lookup[h] for h in hours])


def hours_of(stamps):
    return stamps.astype("datetime64[m]").astype(np.int64) // 60


# Share of the margins d above every grid value.
def above(d):
    d = np.sort(np.where(np.isfinite(d), d, -np.inf))
    return 1.0 - np.searchsorted(d, GRID, side="right") / max(len(d), 1) if len(d) else np.full(len(GRID), np.nan)


# Linear interpolation of y at x along a curve, NaN outside its range.
def interp(x, xs, ys):
    order = np.argsort(xs)
    xs, ys = np.asarray(xs, float)[order], np.asarray(ys, float)[order]
    ok = np.isfinite(xs) & np.isfinite(ys)
    return float(np.interp(x, xs[ok], ys[ok], left=np.nan, right=np.nan)) if ok.sum() >= 2 else np.nan


# Mean gain, D and detected share per spec and margin over the fault families, with the background burden relative to trailing frozen at b =
# 0.
def frontier(inj, nat):
    rows = inj.assign(attr=inj.detected - inj.twin)
    fam = rows.groupby(["family", "spec", "b"])[["attr", "detected"]].mean().reset_index()
    admit = fam[(fam.spec == REFERENCE) & np.isclose(fam.b, 0.0)][["family", "attr"]].rename(columns={"attr": "admit_attr"})
    fam = fam.merge(admit, on="family", how="left")
    fam["gain"] = fam.attr - fam.admit_attr
    natural = nat.groupby(["spec", "b"]).natural.mean().reset_index()
    admit_natural = float(natural[(natural.spec == REFERENCE) & np.isclose(natural.b, 0.0)].natural.iloc[0])
    overall = fam.groupby(["spec", "b"])[["gain", "attr", "detected"]].mean().reset_index().merge(natural, on=["spec", "b"], how="left")
    overall["burden"] = overall.natural / admit_natural
    return overall


# Margin of every spec where its burden reaches the target.
def matched_b(overall, target):
    return {spec: interp(target, g.burden, g.b) for spec, g in overall.groupby("spec")}


# Gain of every node and spec at the spec's margin, averaged over the families.
def node_gains(inj, margins):
    rows = inj.assign(attr=inj.detected - inj.twin)
    admit = rows[(rows.spec == REFERENCE) & np.isclose(rows.b, 0.0)].set_index(["family", "node"]).attr
    out = [dict(spec=spec, family=family, node=node, gain=interp(margins[spec], g.b, g.attr) - admit[family, node])
           for (spec, family, node), g in rows.groupby(["spec", "family", "node"]) if np.isfinite(margins.get(spec, np.nan))]
    return pd.DataFrame(out).groupby(["spec", "node"]).gain.mean().unstack("spec")


# Paired node bootstrap of mean(a - b).
def paired_nodes(gains, a, b, rng):
    d = (gains[a] - gains[b]).dropna().to_numpy()
    boot = rng.choice(d, (BOOT, len(d))).mean(axis=1)
    return dict(nodes=len(d), mean=float(d.mean()), lo95=float(np.percentile(boot, 2.5)), hi95=float(np.percentile(boot, 97.5)),
                share_a_better=float((d > 0).mean()))


# Two-stage bootstrap of mean(a - b) that resamples rotations, then nodes within each drawn rotation.
def two_stage(gains, a, b, rng):
    d = (gains[a] - gains[b]).rename("d").to_frame().assign(rotation=gains.rotation).dropna()
    groups = [g.d.to_numpy() for _, g in d.groupby("rotation")]
    draws = [
        np.concatenate([rng.choice(groups[i], len(groups[i])) for i in rng.integers(0, len(groups), len(groups))]).mean()
        for _ in range(BOOT)
    ]
    return dict(lo95_2stage=float(np.percentile(draws, 2.5)), hi95_2stage=float(np.percentile(draws, 97.5)))


# A statistic of the placements with its 95 % bootstrap interval, drawing rotations and then placements within each drawn rotation.
def record_interval(frame, value, statistic, rng, draws=2000):
    groups = [g[value].to_numpy(float) for _, g in frame.groupby("record")]
    boot = np.empty(draws)
    for k in range(draws):
        boot[k] = statistic(np.concatenate([rng.choice(groups[i], len(groups[i])) for i in rng.integers(0, len(groups), len(groups))]))
    return float(statistic(frame[value].to_numpy(float))), float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))
