#!/usr/bin/env python3
"""Revision, Experiment 1: score every drive on every Monday and keep every score.

s3_score.py kept only the highest-scoring 2% of rows per quarter, which is enough for the alert counts of
the submitted manuscript and not enough for what the reviewers asked next: calibration on a representative
set (every row), the complete precision-recall curve, thresholds per drive model, and a breakdown of the
false-alarm rise by drive model and drive age. This script trains the same predictors on the same rows
with the same seed and writes one compact table per quarter with a score for every row.

Predictors (all trained on the chronological training part of pool.parquet, seed 0):
  hgb, rf, lr   exactly as in s3_score.py; their validation thresholds must equal exp1_thresholds.json
  lr64          the logistic regression fitted in double precision (see common.make_model)
  hgb_model     gradient boosting with the same settings and one more feature: the drive model, as a
                categorical feature. Models that have no training row are passed as missing.

Writes, outside the repository (next to the features):
  scores_r1/all_<quarter>.parquet   drive_id, date, dtf, smart_9_raw, s_hgb, s_hgb_model, s_lr64 for every row
                                    from 2025-01-06 on, and s_rf, s_lr for 2025
  scores_r1/val_scores.parquet      the validation rows of the pool with the four scores
and in the results folder exp1_r1_fleet.json: thresholds, the model codes, and the comparison with the
thresholds and kept scores of the submitted run.

Usage: python r1_fleet.py --features ~/idea609/data/features --out ../results
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from common import (FEATURES, NEG_WEIGHT, TEST_END, TEST_START, TRAIN_END, VAL_END, VAL_START,
                    best_f1_threshold, feat_files, make_model, prf, weighted_counts)

SEED = 0
KEYS = ("hgb", "rf", "lr", "lr64", "hgb_model")


def hgb_with_model(seed):
    """make_model('hgb') plus one categorical feature in the last column."""
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, max_leaf_nodes=31,
                                          l2_regularization=1.0, early_stopping=False, random_state=seed,
                                          categorical_features=[len(FEATURES)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    feat, out = os.path.expanduser(a.features), os.path.expanduser(a.out)
    base = os.path.dirname(feat.rstrip("/"))
    sdir = os.path.join(base, "scores_r1")
    os.makedirs(sdir, exist_ok=True)
    drives = pd.read_parquet(os.path.join(feat, "drives.parquet"))
    model_of = drives.set_index("drive_id")["model"]
    pool = pd.read_parquet(os.path.join(feat, "pool.parquet"))
    date, y = pool["date"], pool["y"].to_numpy()
    tr = (date <= TRAIN_END).to_numpy()
    va = ((date >= VAL_START) & (date <= VAL_END)).to_numpy()
    # drive models with a training row get a code; every other model is missing to the predictor
    train_models = sorted(pool.loc[tr, "drive_id"].map(model_of).unique())
    code_of = {m: i for i, m in enumerate(train_models)}
    drive_code = model_of.map(code_of).astype("float32")           # indexed by drive_id, NaN when unseen

    def matrix(frame, with_model):
        X = frame[FEATURES].to_numpy(dtype="float32")
        if not with_model:
            return X
        return np.column_stack([X, frame["drive_id"].map(drive_code).to_numpy(dtype="float32")])

    X, Xm = matrix(pool, False), matrix(pool, True)
    models, info = {}, {}
    for key in KEYS:
        t0 = time.time()
        m = hgb_with_model(SEED) if key == "hgb_model" else make_model(key, SEED)
        data = Xm if key == "hgb_model" else X
        m.fit(data[tr], y[tr])
        s_va = m.predict_proba(data[va])[:, 1]
        thr = best_f1_threshold(y[va], s_va, NEG_WEIGHT)
        p, r, f1 = prf(*weighted_counts(y[va], s_va, thr, NEG_WEIGHT))
        models[key] = m
        info[key] = dict(threshold=thr, val_precision=p, val_recall=r, val_f1=f1,
                         train_seconds=round(time.time() - t0, 1))
        pool.loc[va, f"s_{key}"] = s_va
        print(key, json.dumps(info[key]), flush=True)
    pool.loc[va, ["drive_id", "date", "dtf", "y"] + [f"s_{k}" for k in KEYS]].to_parquet(
        os.path.join(sdir, "val_scores.parquet"), index=False)

    for path in feat_files(feat, TEST_START, pd.Timestamp("2026-12-31")):
        name = os.path.basename(path).replace("feat_", "all_")
        target = os.path.join(sdir, name)
        if os.path.exists(target):
            print(name, "exists", flush=True)
            continue
        f = pd.read_parquet(path)
        f = f[f["date"] >= TEST_START].reset_index(drop=True)
        if not len(f):
            continue
        t0 = time.time()
        Xf = matrix(f, False)
        keep = f[["drive_id", "date", "dtf", "smart_9_raw"]].copy()
        keep["s_hgb"] = models["hgb"].predict_proba(Xf)[:, 1].astype("float32")
        keep["s_hgb_model"] = models["hgb_model"].predict_proba(matrix(f, True))[:, 1].astype("float32")
        # lr64 replaces lr in the revised tables, so it is scored for the whole period like hgb
        keep["s_lr64"] = models["lr64"].predict_proba(Xf)[:, 1].astype("float32")
        in25 = (f["date"] <= TEST_END).to_numpy()
        for key in ("rf", "lr"):
            s = np.full(len(f), np.nan, dtype="float32")
            if in25.any():
                s[in25] = models[key].predict_proba(Xf[in25])[:, 1]
            keep[f"s_{key}"] = s
        keep.to_parquet(target + ".tmp", index=False)
        os.replace(target + ".tmp", target)
        print(name, len(keep), f"{time.time() - t0:.0f}s", flush=True)

    # ---- the same numbers as the submitted run? -------------------------------------------------------
    old = json.load(open(os.path.join(out, "exp1_thresholds.json")))
    check = {k: dict(threshold_submitted=old[k]["threshold"], threshold_now=info[k]["threshold"],
                     difference=info[k]["threshold"] - old[k]["threshold"]) for k in ("hgb", "rf", "lr")}
    hits_dir = os.path.join(base, "scores")
    for key in ("hgb", "rf", "lr"):
        hp = os.path.join(hits_dir, f"hits_{key}.parquet")
        if not os.path.exists(hp):
            continue
        h = pd.read_parquet(hp, columns=["drive_id", "date", "score"])
        h = h[h["date"] <= TEST_END] if key != "hgb" else h
        now = pd.concat(pd.read_parquet(os.path.join(sdir, n), columns=["drive_id", "date", f"s_{key}"])
                        for n in sorted(os.listdir(sdir)) if n.startswith("all_"))
        j = h.merge(now, on=["drive_id", "date"], how="left")
        d = (j["score"].astype("float64") - j[f"s_{key}"].astype("float64")).abs()
        check[key].update(kept_rows_submitted=int(len(h)), rows_found=int(j[f"s_{key}"].notna().sum()),
                          rows_with_identical_score=int((d == 0).sum()), largest_difference=float(d.max()))
    res = dict(seed=SEED, omp_threads=os.environ.get("OMP_NUM_THREADS"), models=info,
               drive_models_with_a_training_row=train_models, comparison_with_submitted_run=check)
    json.dump(res, open(os.path.join(out, "exp1_r1_fleet.json"), "w"), indent=1)
    print(json.dumps(check, indent=1))


if __name__ == "__main__":
    main()
