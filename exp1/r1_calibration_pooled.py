#!/usr/bin/env python3
"""Revision: the calibrated probability that Run 4 of Experiment 2 shows to the language models.

r1_calibration.py fits an isotonic regression of the 30-day failure label on the score, on the 2024
validation rows. Its top step is 1.0 (every validation row scored 0.995 or more failed), which a year
later is wrong: 45% of the 2025 rows in that range failed. A probability of 100% would be the opposite of
what a calibrated value is for, so the map shown to the models pools the steps of that fit, from the top
down, until every step rests on at least MIN_POS positive validation rows. Nothing but 2024 data is used
to build it. The 2025 and 2026 rows are used only to report how well it holds.

Writes results/exp1_r1_calibration_pooled.json: the step map (a score at or above `score_from` gets
`probability`), its quality on every drive and Monday of 2025 and of January to August 2026, and the mean
value on the alerts beside their measured precision.

Usage: python r1_calibration_pooled.py --features ~/idea609/data/features --out ../results
"""
import argparse
import bisect
import json
import os

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from common import HORIZON, LATE_END, LATE_START, NEG_WEIGHT, TEST_END, TEST_START
from r1_calibration import quality
from r1_common import load_scores, paths
from s4_analyze import alerts_for

MIN_POS = 50


def pooled_map(score, y, weight, min_pos=MIN_POS):
    """Steps of the isotonic fit, pooled from the top down. Returns (score_from, probability, positives)."""
    fit = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(score, y, sample_weight=weight)
    order = np.argsort(score, kind="stable")
    s, yy, w, f = score[order], y[order], weight[order], fit.predict(score[order])
    starts = np.r_[0, np.flatnonzero(np.diff(f) != 0) + 1]
    blocks = [[float(s[a]), float((yy[a:b] * w[a:b]).sum()), float(w[a:b].sum())]
              for a, b in zip(starts, np.r_[starts[1:], len(s)])]          # lowest score, positives, weight
    out = []
    for lo, pos, wt in reversed(blocks):                                     # from the highest scores down
        if out and out[-1][1] < min_pos:
            out[-1] = [lo, out[-1][1] + pos, out[-1][2] + wt]
        else:
            out.append([lo, pos, wt])
    if len(out) > 1 and out[-1][1] < min_pos:                                # the lowest step, if too small
        lo, pos, wt = out.pop()
        out[-1] = [lo, out[-1][1] + pos, out[-1][2] + wt]
    out.reverse()
    out[0][0] = 0.0
    return [b[0] for b in out], [b[1] / b[2] for b in out], [b[1] for b in out]


def apply_map(score_from, probability, s):
    idx = np.searchsorted(np.asarray(score_from, dtype="float64"), np.asarray(s, dtype="float64"), "right") - 1
    return np.asarray(probability)[np.clip(idx, 0, None)]


def lookup(score_from, probability, s):
    """The same in plain Python, for exp2/r1_prompts.py."""
    return probability[max(bisect.bisect_right(score_from, float(s)) - 1, 0)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    feat, sdir, _ = paths(a.features)
    out = os.path.expanduser(a.out)
    thr = json.load(open(os.path.join(out, "exp1_r1_fleet.json")))["models"]["hgb"]["threshold"]
    val = pd.read_parquet(os.path.join(sdir, "val_scores.parquet"))
    yv = val["y"].to_numpy().astype("float64")
    wv = np.where(yv == 1, 1.0, float(NEG_WEIGHT))
    edges, prob, pos = pooled_map(val["s_hgb"].to_numpy().astype("float64"), yv, wv)
    assert all(b >= a for a, b in zip(prob, prob[1:])), "the pooled map is not monotone"
    res = dict(predictor="hgb", fitted_on="2024 validation rows of the pool, negative rows weighted by 50",
               min_positive_validation_rows_per_step=MIN_POS, steps=len(edges),
               map=dict(score_from=edges, probability=prob, positive_validation_rows=pos))
    every = load_scores(sdir, ["drive_id", "date", "dtf", "s_hgb"], TEST_START, LATE_END)
    s = every["s_hgb"].to_numpy()
    hit = s >= thr
    al = alerts_for(every.loc[hit, ["drive_id", "date", "dtf"]].assign(score=s[hit]), thr)
    for window, start, end in (("2025", TEST_START, TEST_END), ("2026_Jan_Aug", LATE_START, LATE_END)):
        m = ((every["date"] >= start) & (every["date"] <= end)).to_numpy()
        y = ((every["dtf"] >= 1) & (every["dtf"] <= HORIZON)).to_numpy()[m].astype("float64")
        p = apply_map(edges, prob, s[m])
        w = al[(al["date"] >= start) & (al["date"] <= end)]
        pa = apply_map(edges, prob, w["score"].to_numpy())
        res[window] = dict(rows=int(m.sum()), **quality(p, y),
                           alerts=dict(alerts=int(len(w)), precision_30_days=float(w["true"].mean()),
                                       mean_probability=float(pa.mean()), lowest=float(pa.min()),
                                       highest=float(pa.max()),
                                       share_of_alerts_by_probability={f"{v:.3f}": float((pa == v).mean())
                                                                       for v in sorted(set(pa))}))
        top = s[m] >= edges[-1]
        res[window]["top_step"] = dict(rows=int(top.sum()), probability=prob[-1],
                                       observed_30_day_failure_rate=float(y[top].mean()))
    assert lookup(edges, prob, 0.95) == float(apply_map(edges, prob, [0.95])[0])
    json.dump(res, open(os.path.join(out, "exp1_r1_calibration_pooled.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "map"}, indent=1))
    print(pd.DataFrame(res["map"]).round(4).to_string())


if __name__ == "__main__":
    main()
