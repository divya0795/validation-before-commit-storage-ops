#!/usr/bin/env python3
"""Revision, Experiment 1: are the scores probabilities?

The predictors are trained on every positive row and 2% of the negative rows, so their scores are far above
the true 30-day failure probability, and Experiment 2 showed those scores to the language models as they
were. This script measures the gap on a representative set (every drive on every Monday of 2025, and of
January to August 2026) and builds two corrections from 2024 data only:

  prior      undo the sampling: divide the odds by 50 (each sampled negative row stands for 50 rows)
  isotonic   isotonic regression of the label on the score, fitted on the 2024 validation rows with the
             negative rows weighted by 50

Reported for the raw score and both corrections: Brier score, log loss, expected calibration error, and
the mean predicted probability beside the observed failure rate in bands of the raw score. At the alert
level it sets the mean score of the 2025 alerts beside their measured precision.

Writes results/exp1_r1_calibration.json (with the isotonic map, so a score can be converted without the
model) and results/exp1_r1_reliability.csv.

Usage: python r1_calibration.py --features ~/idea609/data/features --out ../results
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from common import HORIZON, LATE_END, LATE_START, NEG_WEIGHT, TEST_END, TEST_START
from r1_common import load_scores, paths
from s4_analyze import alerts_for

EDGES = [0, 0.001, 0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.92, 0.95, 0.97, 0.98, 0.99,
         0.995, 1.0000001]
KEYS = ("hgb", "hgb_model", "rf", "lr", "lr64")


def prior_corrected(s):
    s = np.asarray(s, dtype="float64")
    return s / (s + (1 - s) * NEG_WEIGHT)


def quality(p, y):
    p = np.clip(np.asarray(p, dtype="float64"), 1e-12, 1 - 1e-12)
    bins = np.minimum((p * 1000).astype(int), 999)                   # 1,000 equal-width bins
    n = np.bincount(bins, minlength=1000)
    gap = np.abs(np.bincount(bins, weights=p, minlength=1000) - np.bincount(bins, weights=y, minlength=1000))
    return dict(brier=float(np.mean((p - y) ** 2)),
                log_loss=float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
                expected_calibration_error=float(gap.sum() / n.sum()),
                mean_predicted=float(p.mean()), observed_rate=float(y.mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    feat, sdir, _ = paths(a.features)
    out = os.path.expanduser(a.out)
    info = json.load(open(os.path.join(out, "exp1_r1_fleet.json")))["models"]
    val = pd.read_parquet(os.path.join(sdir, "val_scores.parquet"))
    yv = val["y"].to_numpy()
    wv = np.where(yv == 1, 1.0, NEG_WEIGHT)
    res = {"fitted_on": "2024 validation rows of the pool, negative rows weighted by 50",
           "validation_rows": int(len(val)), "validation_positive_rows": int(yv.sum()), "predictors": {}}
    rel_rows = []
    every = load_scores(sdir, ["drive_id", "date", "dtf"] + [f"s_{k}" for k in KEYS], TEST_START, LATE_END)
    alerts = {}
    for key in KEYS:                                 # alerts over the whole period, then cut into windows
        s = every[f"s_{key}"].to_numpy()
        hit = s >= info[key]["threshold"]            # a missing score compares as False
        alerts[key] = alerts_for(every.loc[hit, ["drive_id", "date", "dtf"]].assign(score=s[hit]),
                                 info[key]["threshold"])
    for window, start, end in (("2025", TEST_START, TEST_END), ("2026_Jan_Aug", LATE_START, LATE_END)):
        rows = every[(every["date"] >= start) & (every["date"] <= end)]
        y = ((rows["dtf"] >= 1) & (rows["dtf"] <= HORIZON)).to_numpy().astype("float64")
        for key in KEYS:
            s = rows[f"s_{key}"].to_numpy()
            if np.isnan(s).all():
                continue
            ok = ~np.isnan(s)
            iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(
                val[f"s_{key}"].to_numpy(), yv, sample_weight=wv)
            pred = dict(raw=s[ok].astype("float64"), prior=prior_corrected(s[ok]), isotonic=iso.predict(s[ok]))
            entry = res["predictors"].setdefault(key, {"threshold": info[key]["threshold"],
                                                       "validation_precision_at_threshold":
                                                       info[key]["val_precision"]})
            entry[window] = dict(rows=int(ok.sum()), positive_rows=int(y[ok].sum()),
                                 **{name: quality(p, y[ok]) for name, p in pred.items()})
            thr = info[key]["threshold"]
            above = s[ok] >= thr
            entry[window]["rows_at_or_above_threshold"] = dict(
                rows=int(above.sum()), observed_30_day_failure_rate=float(y[ok][above].mean()),
                **{f"mean_{name}": float(p[above].mean()) for name, p in pred.items()})
            al = alerts[key]
            al = al[(al["date"] >= start) & (al["date"] <= end)]
            entry[window]["alerts"] = dict(
                alerts=int(len(al)), precision_30_days=float(al["true"].mean()),
                precision_90_days=float((al["true"] | al["early"]).mean()),
                mean_raw_score=float(al["score"].mean()),
                mean_prior_corrected=float(prior_corrected(al["score"]).mean()),
                mean_isotonic=float(iso.predict(al["score"].to_numpy()).mean()))
            if key == "hgb":
                band = np.digitize(s[ok], EDGES) - 1
                for b in range(len(EDGES) - 1):
                    m = band == b
                    if m.any():
                        rel_rows.append(dict(window=window, score_from=EDGES[b], score_below=min(EDGES[b + 1], 1.0),
                                             rows=int(m.sum()), failed_within_30_days=int(y[ok][m].sum()),
                                             observed_rate=float(y[ok][m].mean()),
                                             **{f"mean_{name}": float(p[m].mean()) for name, p in pred.items()}))
                if window == "2025":
                    entry["isotonic_map"] = dict(score=[float(v) for v in iso.X_thresholds_],
                                                 probability=[float(v) for v in iso.y_thresholds_])
                    entry["prior_correction"] = "p = s / (s + 50 (1 - s))"
            print(window, key, json.dumps({k: round(v["expected_calibration_error"], 5) for k, v in
                                           entry[window].items() if isinstance(v, dict) and "brier" in v}),
                  json.dumps(entry[window]["alerts"]), flush=True)
    pd.DataFrame(rel_rows).to_csv(os.path.join(out, "exp1_r1_reliability.csv"), index=False)
    json.dump(res, open(os.path.join(out, "exp1_r1_calibration.json"), "w"), indent=1)
    pd.set_option("display.width", 220)
    print(pd.DataFrame(rel_rows).round(5).to_string(index=False))


if __name__ == "__main__":
    main()
