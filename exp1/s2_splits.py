#!/usr/bin/env python3
"""Experiment 1, question (b): how much does the test design change the reported score?

Same rows (pool.parquet, 2024-2025), same features, same three models, three designs with matched sizes:
  random    rows assigned to train / validation / test at random
  grouped   drives assigned at random, so no drive is on both sides
  chrono    train on the earliest part, validate on the next, test on 2025, with 30-day gaps so that
            no training label depends on the future

The decision threshold is the one that maximises F1 on the design's own validation part. Test metrics
are reported at the true class ratio (sampled negatives weighted back), and precision is also reported
as it would look on a balanced 1:1 test set.

Usage: python s2_splits.py --features ~/backblaze-drive-stats/features --out ../results [--seeds 5]
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd

from common import (FEATURES, NEG_WEIGHT, TEST_END, TEST_SHARE, TEST_START, TRAIN_END, TRAIN_SHARE,
                    VAL_END, VAL_SHARE, VAL_START, average_precision_row_order, average_precision_weighted,
                    best_f1_threshold, make_model, prf, weighted_counts)

MODELS = ("hgb", "rf", "lr")


def split_masks(design, date, drive, rng):
    n = len(date)
    if design == "random":
        u = rng.random(n)
    elif design == "grouped":
        ids, inv = np.unique(drive, return_inverse=True)
        u = rng.random(len(ids))[inv]
    else:
        return (date <= TRAIN_END, (date >= VAL_START) & (date <= VAL_END),
                (date >= TEST_START) & (date <= TEST_END))
    return (u < TRAIN_SHARE, (u >= TRAIN_SHARE) & (u < TRAIN_SHARE + VAL_SHARE), u >= 1 - TEST_SHARE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args()
    pool = pd.read_parquet(os.path.join(os.path.expanduser(a.features), "pool.parquet"))
    X = pool[FEATURES].to_numpy(dtype="float32")
    y = pool["y"].to_numpy()
    date = pool["date"].to_numpy()
    drive = pool["drive_id"].to_numpy()
    rows = []
    for seed in range(a.seeds):
        for design in ("random", "grouped", "chrono"):
            rng = np.random.default_rng(1000 * seed + {"random": 1, "grouped": 2, "chrono": 3}[design])
            tr, va, te = split_masks(design, date, drive, rng)
            pos_train_drives = set(drive[tr & (y == 1)])
            te_pos = te & (y == 1)
            leak = float(np.mean([d in pos_train_drives for d in drive[te_pos]]))
            for name in MODELS:
                t0 = time.time()
                m = make_model(name, seed).fit(X[tr], y[tr])
                s_va = m.predict_proba(X[va])[:, 1]
                s_te = m.predict_proba(X[te])[:, 1]
                thr = best_f1_threshold(y[va], s_va, NEG_WEIGHT)
                tp, fp, fn = weighted_counts(y[te], s_te, thr, NEG_WEIGHT)
                p, r, f1 = prf(tp, fp, fn)
                fpr = float(np.mean(s_te[y[te] == 0] >= thr))
                p_bal = r / (r + fpr) if r + fpr else float("nan")
                # the same model and threshold on the 2025 rows of the test part only, so that all three
                # designs are compared on one test period (for the chronological design nothing changes)
                in25 = (date[te] >= TEST_START) & (date[te] <= TEST_END)
                y25, s25 = y[te][in25], s_te[in25]
                tp5, fp5, fn5 = weighted_counts(y25, s25, thr, NEG_WEIGHT)
                p5, r5, _ = prf(tp5, fp5, fn5)
                rows.append(dict(seed=seed, design=design, model=name, threshold=thr,
                                 precision=p, recall=r, f1=f1,
                                 ap=average_precision_weighted(y[te], s_te, NEG_WEIGHT),
                                 # the submitted manuscript's version, which depended on the order of
                                 # tied rows; written beside the corrected value so the change is on record
                                 ap_submitted=average_precision_row_order(y[te], s_te, NEG_WEIGHT),
                                 ap_2025_submitted=average_precision_row_order(y25, s25, NEG_WEIGHT),
                                 precision_balanced=p_bal, fpr=fpr,
                                 precision_2025=p5, recall_2025=r5,
                                 ap_2025=average_precision_weighted(y25, s25, NEG_WEIGHT),
                                 test_pos_share_true_2025=float(
                                     (y25 == 1).sum() / ((y25 == 1).sum() + NEG_WEIGHT * (y25 == 0).sum())),
                                 n_train=int(tr.sum()), n_train_pos=int((tr & (y == 1)).sum()),
                                 n_test=int(te.sum()), n_test_pos=int(te_pos.sum()),
                                 test_pos_share_true=float(te_pos.sum() /
                                                           (te_pos.sum() + NEG_WEIGHT * (te & (y == 0)).sum())),
                                 test_pos_rows_with_drive_in_train=leak,
                                 seconds=round(time.time() - t0, 1)))
                print(json.dumps(rows[-1]), flush=True)
    df = pd.DataFrame(rows)
    out = os.path.expanduser(a.out)
    os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, "exp1_split_designs_runs.csv"), index=False)
    cols = ["precision", "recall", "f1", "ap", "precision_balanced", "test_pos_rows_with_drive_in_train",
            "precision_2025", "recall_2025", "ap_2025", "test_pos_share_true", "test_pos_share_true_2025",
            "n_train", "n_test", "ap_submitted", "ap_2025_submitted"]
    summ = df.groupby(["model", "design"])[cols].agg(["mean", "std"]).round(6)
    summ.columns = ["_".join(c) for c in summ.columns]
    summ.reset_index().to_csv(os.path.join(out, "exp1_split_designs_summary.csv"), index=False)
    print(summ.to_string())


if __name__ == "__main__":
    main()
