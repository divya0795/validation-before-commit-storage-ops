#!/usr/bin/env python3
"""Revision, Experiment 1: the complete precision-recall curve of each predictor on 2025.

Figure 3 of the submitted manuscript was drawn from the highest-scoring 2% of rows per quarter, so it
covers thresholds from each predictor's lowest kept score upward: an operating region, not the whole
curve. With every score kept (r1_fleet.py) the curve can be followed to a recall of 1.

For each predictor the thresholds are 41 quantiles of the scores of its positive rows (so recall is
covered evenly from 1 to 0), plus its validation threshold. Each threshold is read two ways:

  row level     precision and recall over rows (a drive on a Monday), no alert accounting
  alert level   the operator's view: alerts with the 28-day quiet period, precision over alerts, recall
                over failures (s4_analyze.alerts_for and window_stats)

Writes results/exp1_r1_pr_curve_full.csv.

Usage: python r1_pr_curve.py --features ~/idea609/data/features --out ../results
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from common import HORIZON, TEST_END, TEST_START
from r1_common import load_scores, paths
from s4_analyze import alerts_for, window_stats

KEYS = ("hgb", "rf", "lr", "lr64")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    feat, sdir, old = paths(a.features)
    out = os.path.expanduser(a.out)
    drives = pd.read_parquet(os.path.join(feat, "drives.parquet"))
    fleet = pd.read_parquet(os.path.join(old, "fleet_by_date.parquet"))
    info = json.load(open(os.path.join(out, "exp1_r1_fleet.json")))["models"]
    rows = load_scores(sdir, ["drive_id", "date", "dtf"] + [f"s_{k}" for k in KEYS], TEST_START, TEST_END)
    rows = rows.sort_values(["drive_id", "date"]).reset_index(drop=True)
    y = ((rows["dtf"] >= 1) & (rows["dtf"] <= HORIZON)).to_numpy()
    base = rows[["drive_id", "date", "dtf"]]
    result = []
    for key in KEYS:
        s = rows[f"s_{key}"].to_numpy()
        all_sorted, pos_sorted = np.sort(s), np.sort(s[y])
        qs = np.linspace(0, 1, 41)
        cuts = {float(c): float(q) for q, c in zip(qs, np.quantile(pos_sorted, qs, method="lower"))}
        cuts[float(info[key]["threshold"])] = None           # the operating threshold
        for t in sorted(cuts):
            t32 = np.float32(t)                # the comparison s >= t below is made in single precision
            n = len(all_sorted) - np.searchsorted(all_sorted, t32, "left")
            tp = len(pos_sorted) - np.searchsorted(pos_sorted, t32, "left")
            hit = s >= t
            w = window_stats(alerts_for(base[hit].assign(score=s[hit]), t), drives, fleet, TEST_START, TEST_END,
                             boot=False)
            result.append(dict(model=key, threshold=t, quantile_of_positive_row_scores=cuts[t],
                               operating_threshold=cuts[t] is None, rows_at_or_above=int(n),
                               share_of_rows_at_or_above=n / len(s), row_precision=tp / n, row_recall=tp / len(pos_sorted),
                               alerts=w["alerts"], false_alarms=w["false_alarms"], alert_precision=w["precision"],
                               alert_recall=w["recall"],
                               alerts_per_week_per_10k_drives=1e4 * w["alerts_per_week"] / w["mean_fleet"]))
            print(json.dumps(result[-1]), flush=True)
        pd.DataFrame(result).to_csv(os.path.join(out, "exp1_r1_pr_curve_full.csv"), index=False)


if __name__ == "__main__":
    main()
