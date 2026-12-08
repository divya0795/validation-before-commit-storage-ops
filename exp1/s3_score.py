#!/usr/bin/env python3
"""Experiment 1, deployment run: train on 2024, then score every drive every Monday of 2025 and 2026.

Trains the three predictors on the chronological training part of the pool, picks each one's decision
threshold on the validation part, and scores the full fleet (not a sample) for every weekly snapshot from
2025-01-06 to 2026-09-28. A second gradient-boosting predictor retrained on data to September 2025 is
scored on 2026 only.

Only the highest-scoring 2% of rows per quarter are kept (enough for every threshold the analysis uses),
together with the SMART counters that Experiment 2 shows to the language models.

Writes (outside the repository, next to the features):
  scores/hits_<model>.parquet   drive_id, date, score, dtf, counters
  scores/rule_hits.parquet      rows where a rule baseline fires
  scores/fleet_by_date.parquet  drives scored per snapshot date
and, in the results folder, exp1_thresholds.json.

Usage: python s3_score.py --features ~/backblaze-drive-stats/features --out ../results
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd

from common import (FEATURES, NEG_WEIGHT, RETRAIN_END, REVAL_END, REVAL_START, TEST_START, TRAIN_END,
                    VAL_END, VAL_START, LATE_START, best_f1_threshold, feat_files, make_model, prf,
                    rule_scores, weighted_counts)

KEEP_SHARE = 0.02
SHOW = ["smart_5_raw", "smart_187_raw", "smart_188_raw", "smart_197_raw", "smart_198_raw", "smart_199_raw",
        "smart_9_raw", "smart_194_raw", "d7_5", "d7_187", "d7_188", "d7_197", "d7_198", "d7_199"]
SEED = 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    feat = os.path.expanduser(a.features)
    sdir = os.path.join(os.path.dirname(feat.rstrip("/")), "scores")
    os.makedirs(sdir, exist_ok=True)
    pool = pd.read_parquet(os.path.join(feat, "pool.parquet"))
    X, y, date = pool[FEATURES].to_numpy(dtype="float32"), pool["y"].to_numpy(), pool["date"]

    plans = {  # name: (model kind, train mask, validation mask, first date to score)
        "hgb": ("hgb", date <= TRAIN_END, (date >= VAL_START) & (date <= VAL_END), TEST_START),
        "rf": ("rf", date <= TRAIN_END, (date >= VAL_START) & (date <= VAL_END), TEST_START),
        "lr": ("lr", date <= TRAIN_END, (date >= VAL_START) & (date <= VAL_END), TEST_START),
        "hgb_retrained": ("hgb", date <= RETRAIN_END, (date >= REVAL_START) & (date <= REVAL_END), LATE_START),
    }
    models, thresholds = {}, {}
    for name, (kind, tr, va, start) in plans.items():
        t0 = time.time()
        m = make_model(kind, SEED).fit(X[tr.to_numpy()], y[tr.to_numpy()])
        s_va = m.predict_proba(X[va.to_numpy()])[:, 1]
        thr = best_f1_threshold(y[va.to_numpy()], s_va, NEG_WEIGHT)
        p, r, f1 = prf(*weighted_counts(y[va.to_numpy()], s_va, thr, NEG_WEIGHT))
        models[name] = (m, start)
        thresholds[name] = dict(threshold=thr, val_precision=p, val_recall=r, val_f1=f1,
                                n_train=int(tr.sum()), n_train_pos=int((tr.to_numpy() & (y == 1)).sum()),
                                train_seconds=round(time.time() - t0, 1))
        print(name, json.dumps(thresholds[name]), flush=True)

    hits = {n: [] for n in models}
    rule_hits, fleet = [], []
    cut_used = {n: [] for n in models}
    for path in feat_files(feat, TEST_START, pd.Timestamp("2026-12-31")):
        f = pd.read_parquet(path)
        f = f[f["date"] >= TEST_START]
        if not len(f):
            continue
        Xf = f[FEATURES].to_numpy(dtype="float32")
        fleet.append(f.groupby("date").size().rename("drives").reset_index())
        nonzero, rising = rule_scores(f)
        keep = (nonzero > 0) | (rising > 0)
        rule_hits.append(f.loc[keep, ["drive_id", "date", "dtf"]].assign(nonzero=nonzero[keep],
                                                                        rising=rising[keep]))
        for name, (m, start) in models.items():
            sel = (f["date"] >= start).to_numpy()
            if not sel.any():
                continue
            t0 = time.time()
            s = m.predict_proba(Xf[sel])[:, 1].astype("float32")
            cut = float(np.quantile(s, 1 - KEEP_SHARE))
            k = s >= cut
            part = f.loc[sel, ["drive_id", "date", "dtf"] + SHOW][k].assign(score=s[k])
            hits[name].append(part)
            cut_used[name].append(cut)
            print(os.path.basename(path), name, len(part), f"cut {cut:.4f}", f"{time.time() - t0:.0f}s",
                  flush=True)
    for name in models:
        pd.concat(hits[name], ignore_index=True).to_parquet(os.path.join(sdir, f"hits_{name}.parquet"),
                                                           index=False)
        thresholds[name]["lowest_score_kept_max"] = max(cut_used[name])
    pd.concat(rule_hits, ignore_index=True).to_parquet(os.path.join(sdir, "rule_hits.parquet"), index=False)
    pd.concat(fleet, ignore_index=True).to_parquet(os.path.join(sdir, "fleet_by_date.parquet"), index=False)
    out = os.path.expanduser(a.out)
    os.makedirs(out, exist_ok=True)
    json.dump(thresholds, open(os.path.join(out, "exp1_thresholds.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
