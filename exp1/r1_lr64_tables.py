#!/usr/bin/env python3
"""Revision, Experiment 1: the deployment figures of the logistic regression fitted in double precision.

The logistic regression of the submitted manuscript ('lr') is fitted in single precision and does not give
the same numbers on two machines (common.make_model). The revised tables use 'lr64', the same model fitted
in double precision. This script produces for lr64 what s4_analyze.py produced for lr: the 2025 test year
and January to August 2026 with bootstrap intervals, and the figures scaled to a 10,000-drive fleet. For
comparison it also reads the single-precision model on this machine and the submitted figures.

Writes results/exp1_r1_deployment_lr64.json.

Usage: python r1_lr64_tables.py --features ~/idea609/data/features --out ../results
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from common import HORIZON, LATE_END, LATE_START, TEST_END, TEST_START
from r1_common import load_scores, paths
from s4_analyze import SEED, alerts_for, window_stats


def fleet_10k(w):
    """The block of s4_analyze.py that scales one predictor's 2025 figures to 10,000 drives."""
    k = 1e4 / w["mean_fleet"] * 52 / w["weeks"]
    d = dict(alerts_per_year=w["alerts"] * k, alerts_per_week=w["alerts"] * k / 52,
             true_alerts_per_year=w["true_alerts"] * k, false_alarms_per_year=w["false_alarms"] * k,
             false_alarms_per_week=w["false_alarms"] * k / 52,
             false_alarms_on_never_failed_drives_per_year=w["false_alarms_on_drives_that_never_failed"] * k,
             drives_alerted_per_year=w["drives_alerted"] * k,
             never_failed_drives_alerted_per_year=w["never_failed_drives_alerted"] * k,
             failures_per_year=w["failures"] * 1e4 / w["mean_fleet"] * 365 /
             ((TEST_END - TEST_START).days + 7 - HORIZON + 1),
             recall=w["recall"], precision=w["precision"])
    d["missed_per_year"] = d["failures_per_year"] * (1 - w["recall"])
    return d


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
    rows = load_scores(sdir, ["drive_id", "date", "dtf", "s_lr64", "s_lr"], TEST_START)
    rng = np.random.default_rng(SEED)
    res = {}
    for key in ("lr64", "lr"):
        thr = info[key]["threshold"]
        s = rows[f"s_{key}"].to_numpy()
        hit = s >= thr                                   # a missing score compares as False
        al = alerts_for(rows.loc[hit, ["drive_id", "date", "dtf"]].assign(score=s[hit]), thr)
        res[key] = dict(threshold=thr, validation={k: info[key][k] for k in ("val_precision", "val_recall", "val_f1")},
                        test_2025=window_stats(al, drives, fleet, TEST_START, TEST_END, rng=rng))
        if key == "lr64":
            res[key]["late_2026"] = window_stats(al, drives, fleet, LATE_START, LATE_END, rng=rng)
            res[key]["fleet_10k"] = fleet_10k(res[key]["test_2025"])
    sub = json.load(open(os.path.join(out, "exp1_deployment.json")))["lr"]
    show = ("alerts", "true_alerts", "false_alarms", "failures", "caught", "precision", "recall",
            "precision_ci95", "recall_ci95", "false_alarms_per_1000_drive_years", "first_alert_precision")
    res["comparison_2025"] = {
        "lr_submitted_single_precision_first_machine": {k: sub["test_2025"][k] for k in show},
        "lr_single_precision_this_machine": {k: res["lr"]["test_2025"][k] for k in show},
        "lr64_double_precision": {k: res["lr64"]["test_2025"][k] for k in show}}
    res["comparison_2026"] = {
        "lr_submitted_single_precision_first_machine": {k: sub["late_2026"][k] for k in show},
        "lr64_double_precision": {k: res["lr64"]["late_2026"][k] for k in show}}
    res["lr_single_precision_this_machine"] = res.pop("lr")
    json.dump(res, open(os.path.join(out, "exp1_r1_deployment_lr64.json"), "w"), indent=1)
    print(json.dumps(res["comparison_2025"], indent=1))
    print(json.dumps(res["comparison_2026"], indent=1))


if __name__ == "__main__":
    main()
