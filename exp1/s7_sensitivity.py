#!/usr/bin/env python3
"""Experiment 1, three checks on the alert accounting, from the saved score tables.

1. Quiet period. The main analysis lets a drive alert again 28 days after its last alert. Here the 2025
   figures are recomputed with a quiet period of 7 and of 91 days, and with one alert per drive at most.

2. Where the rise in false alarms comes from. A drive that stays above the threshold and does not fail
   raises a false alarm every 28 days, so repeats accumulate with time in service. Each false alarm of the
   2024 predictor is marked as the drive's first alert since scoring began or as a repeat, and the two
   rates are given quarter by quarter.

3. Whether the rate depends on how long the predictor has run. The 2026 figures are recomputed with the
   accounting restarted on the first scored Monday of 2026 (no drive in a quiet period, no earlier alerts).

Writes results/exp1_sensitivity.json.

Usage: python s7_sensitivity.py --features ~/backblaze-drive-stats/features --out ../results
"""
import argparse
import json
import os

import pandas as pd

import s4_analyze
from common import LATE_END, LATE_START, TEST_END, TEST_START
from s4_analyze import alerts_for, window_stats

QUIET = (7, 28, 91, None)          # days; None is one alert per drive
KEEP = ("alerts", "true_alerts", "false_alarms", "precision", "recall", "drives_alerted",
        "first_alert_precision", "never_failed_drives_alerted", "false_alarms_per_1000_drive_years",
        "mean_fleet", "weeks")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    feat = os.path.expanduser(a.features)
    sdir = os.path.join(os.path.dirname(feat.rstrip("/")), "scores")
    out = os.path.expanduser(a.out)
    drives = pd.read_parquet(os.path.join(feat, "drives.parquet"))
    fleet = pd.read_parquet(os.path.join(sdir, "fleet_by_date.parquet"))
    thr = json.load(open(os.path.join(out, "exp1_thresholds.json")))["hgb"]["threshold"]
    hits = pd.read_parquet(os.path.join(sdir, "hits_hgb.parquet"))
    res = {"quiet_period_2025": {}, "false_alarms_by_quarter": []}

    main_gap = s4_analyze.GAP
    for q in QUIET:
        s4_analyze.GAP = 10 ** 6 if q is None else q
        w = window_stats(alerts_for(hits, thr), drives, fleet, TEST_START, TEST_END, boot=False)
        d = {k: w[k] for k in KEEP}
        k = 1e4 / w["mean_fleet"] * 52 / w["weeks"]
        d["alerts_per_year_10k_fleet"] = w["alerts"] * k
        d["false_alarms_per_year_10k_fleet"] = w["false_alarms"] * k
        res["quiet_period_2025"]["once_per_drive" if q is None else str(q)] = d
    s4_analyze.GAP = main_gap

    al = alerts_for(hits, thr).sort_values(["drive_id", "date"])
    al["repeat"] = al.groupby("drive_id").cumcount() > 0
    quarters = pd.read_csv(os.path.join(out, "exp1_quarterly.csv"))
    for _, r in quarters[quarters["model"] == "hgb"].iterrows():
        s, e = pd.Timestamp(r["start"]), pd.Timestamp(r["end"])
        w = al[(al["date"] >= s) & (al["date"] <= e) & ~al["true"]]
        k = 1e4 / r["mean_fleet"] / r["weeks"]
        assert len(w) == r["false_alarms"]
        res["false_alarms_by_quarter"].append(dict(
            quarter=r["quarter"], false_alarms=len(w), first=int((~w["repeat"]).sum()),
            repeat=int(w["repeat"].sum()), per_10k_drives_per_week=len(w) * k,
            first_per_10k_drives_per_week=float((~w["repeat"]).sum() * k),
            repeat_per_10k_drives_per_week=float(w["repeat"].sum() * k)))
    # 3. the same predictor with its accounting restarted in January 2026, against the one that has run
    #    since January 2025: if the rate depended on how long a predictor has been running, they would differ
    kept = ("alerts", "false_alarms", "precision", "recall", "false_alarms_per_1000_drive_years")
    run = window_stats(alerts_for(hits, thr), drives, fleet, LATE_START, LATE_END, boot=False)
    fresh = window_stats(alerts_for(hits[hits["date"] >= LATE_START], thr), drives, fleet, LATE_START, LATE_END,
                         boot=False)
    res["accounting_restarted_2026"] = {"running_since_2025": {k: run[k] for k in kept},
                                        "restarted_january_2026": {k: fresh[k] for k in kept}}
    json.dump(res, open(os.path.join(out, "exp1_sensitivity.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
