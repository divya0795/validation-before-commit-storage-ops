#!/usr/bin/env python3
"""Revision, Experiment 1: how much do the operator's figures move with the training seed and with the
sample of negative rows?

The deployment figures of the submitted manuscript (alert precision, recall, false alarms per 1,000 drive
years in 2025) come from one predictor of each kind: seed 0, one 2% sample of negative rows. This script
repeats the 2025 full-fleet run for every negative sample of r1_pools.py and several seeds: train on the
chronological training part, choose the threshold on validation, score every drive every Monday of 2025,
count alerts with the same accounting (s4_analyze.alerts_for and window_stats).

Sample 0 with seed 0 is the submitted configuration and must give the submitted figures.

One file per (sample, seed) is written to the work folder, so a stopped run resumes.

Writes results/exp1_r1_deployment_runs.csv and results/exp1_r1_deployment_spread.json.

Usage: python r1_deploy_var.py --features ~/idea609/data/features --work ~/idea609/work/r1_deploy
                               --out ../results [--samples 5] [--seeds 5]
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd

from common import (FEATURES, NEG_WEIGHT, TEST_END, TEST_START, TRAIN_END, VAL_END, VAL_START,
                    best_f1_threshold, feat_files, make_model)
from s4_analyze import alerts_for, window_stats

MODELS = ("hgb", "rf", "lr", "lr64")       # lr64: see common.make_model
KEEP = ("alerts", "true_alerts", "false_alarms", "failures", "caught", "precision", "recall",
        "precision_90_days", "first_alert_precision", "false_alarms_per_1000_drive_years", "drives_alerted",
        "never_failed_drives_alerted", "false_alarms_on_drives_that_never_failed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args()
    feat, work, out = (os.path.expanduser(p) for p in (a.features, a.work, a.out))
    os.makedirs(work, exist_ok=True)
    drives = pd.read_parquet(os.path.join(feat, "drives.parquet"))
    fleet = pd.read_parquet(os.path.join(os.path.dirname(feat.rstrip("/")), "scores", "fleet_by_date.parquet"))
    todo = [(k, s) for k in range(a.samples) for s in range(a.seeds)
            if not os.path.exists(os.path.join(work, f"cell_neg{k}_seed{s}.csv"))]
    if todo:
        parts = []
        for path in feat_files(feat, TEST_START, TEST_END):
            f = pd.read_parquet(path, columns=["drive_id", "date", "dtf"] + FEATURES)
            parts.append(f[(f["date"] >= TEST_START) & (f["date"] <= TEST_END)])
        year = pd.concat(parts, ignore_index=True)
        del parts
        Xy = year[FEATURES].to_numpy(dtype="float32")
        year = year[["drive_id", "date", "dtf"]]
        print(f"2025 fleet: {len(year)} rows", flush=True)
    pool, pool_k = None, None
    for k, seed in todo:
        if pool_k != k:
            pool, pool_k = pd.read_parquet(os.path.join(feat, f"pool_neg{k}.parquet")), k
            X, y, date = pool[FEATURES].to_numpy(dtype="float32"), pool["y"].to_numpy(), pool["date"]
            tr = (date <= TRAIN_END).to_numpy()
            va = ((date >= VAL_START) & (date <= VAL_END)).to_numpy()
        rows = []
        for name in MODELS:
            t0 = time.time()
            m = make_model(name, seed).fit(X[tr], y[tr])
            thr = best_f1_threshold(y[va], m.predict_proba(X[va])[:, 1], NEG_WEIGHT)
            s = m.predict_proba(Xy)[:, 1].astype("float32")
            hit = s >= thr
            hits = year[hit].assign(score=s[hit])
            w = window_stats(alerts_for(hits, thr), drives, fleet, TEST_START, TEST_END, boot=False)
            rows.append(dict(sample=k, seed=seed, model=name, threshold=thr, **{c: w[c] for c in KEEP},
                             seconds=round(time.time() - t0, 1)))
            print(json.dumps(rows[-1]), flush=True)
        path = os.path.join(work, f"cell_neg{k}_seed{seed}.csv")
        pd.DataFrame(rows).to_csv(path + ".tmp", index=False)
        os.replace(path + ".tmp", path)
    df = pd.concat([pd.read_csv(os.path.join(work, f"cell_neg{k}_seed{s}.csv"))
                    for k in range(a.samples) for s in range(a.seeds)], ignore_index=True)
    df.to_csv(os.path.join(out, "exp1_r1_deployment_runs.csv"), index=False)
    old = json.load(open(os.path.join(out, "exp1_deployment.json")))
    spread = {}
    for name, g in df.groupby("model"):
        sub = old.get("lr" if name == "lr64" else name)["test_2025"]      # lr64 is set beside the submitted lr
        first = g[(g["sample"] == 0) & (g["seed"] == 0)].iloc[0]
        per_sample = g.groupby("sample")
        spread[name] = dict(
            runs=len(g), samples=int(g["sample"].nunique()), seeds=int(g["seed"].nunique()),
            submitted_configuration_reproduced={c: dict(submitted=sub[c], now=float(first[c]))
                                                for c in ("alerts", "true_alerts", "failures", "caught",
                                                          "precision", "recall")},
            **{c: dict(mean=float(g[c].mean()), sd=float(g[c].std()), min=float(g[c].min()),
                       max=float(g[c].max()),
                       sd_seeds_within_sample=float(per_sample[c].std().mean()),
                       sd_between_sample_means=float(per_sample[c].mean().std()))
               for c in ("precision", "recall", "alerts", "false_alarms", "precision_90_days",
                         "first_alert_precision", "false_alarms_per_1000_drive_years", "threshold")})
    json.dump(spread, open(os.path.join(out, "exp1_r1_deployment_spread.json"), "w"), indent=1)
    print(json.dumps({m: {c: v for c, v in d.items() if c in ("precision", "recall",
                                                             "submitted_configuration_reproduced")}
                      for m, d in spread.items()}, indent=1))


if __name__ == "__main__":
    main()
