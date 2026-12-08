"""Shared pieces of Experiment 1: dates, models, and sample-level metrics."""
import glob
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from build_features import DELTA_COLS, FEATURES, HORIZON, NEG_SHARE, NORM_COLS, RAW_COLS  # noqa: F401

NEG_WEIGHT = 1.0 / NEG_SHARE          # each sampled negative row stands for this many real rows
FIVE = [5, 187, 188, 197, 198]        # the SMART attributes Backblaze reports watching

# Chronological design. Training labels are resolved before validation starts, and validation labels
# before the test year starts (a 30-day label needs 30 days of future to be known).
TRAIN_END = pd.Timestamp("2024-09-09")     # last training snapshot; labels known by 2024-10-09
VAL_START = pd.Timestamp("2024-10-14")
VAL_END = pd.Timestamp("2024-12-02")       # labels known by 2025-01-01
TEST_START = pd.Timestamp("2025-01-06")
TEST_END = pd.Timestamp("2025-12-29")
# Later window, to see how the 2024 predictor ages. The data ends 2026-09-30, so the last snapshot
# whose 30-day label is fully known is 2026-08-31.
LATE_START = pd.Timestamp("2026-01-05")
LATE_END = pd.Timestamp("2026-08-31")
# Retrained predictor for the later window.
RETRAIN_END = pd.Timestamp("2025-09-08")
REVAL_START = pd.Timestamp("2025-10-13")
REVAL_END = pd.Timestamp("2025-12-01")

# Shares of the 2024-2025 pool used by the random designs, matched to the chronological design.
TRAIN_SHARE, VAL_SHARE, TEST_SHARE = 0.36, 0.08, 0.50


def signed_log1p(x):
    return np.sign(x) * np.log1p(np.abs(x))


def make_model(name, seed):
    """The three learned predictors. Settings are fixed here and were not tuned on test data."""
    if name == "hgb":
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, max_leaf_nodes=31,
                                              l2_regularization=1.0, early_stopping=False,
                                              random_state=seed)
    if name == "rf":
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=5, max_features="sqrt",
                                      n_jobs=-1, random_state=seed)
    if name == "lr":
        return make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                             FunctionTransformer(signed_log1p), StandardScaler(),
                             LogisticRegression(C=1.0, max_iter=2000))
    raise ValueError(name)


def rule_scores(df):
    """Two rule baselines on the five attributes: how many are non-zero, and how many rose in 7 days."""
    nonzero = sum((df[f"smart_{i}_raw"].fillna(0) > 0).astype("int8") for i in FIVE)
    rising = sum((df[f"d7_{i}"].fillna(0) > 0).astype("int8") for i in FIVE)
    return nonzero.to_numpy(), rising.to_numpy()


def weighted_counts(y, score, thr, w_neg):
    pred = score >= thr
    tp = float(np.sum(pred & (y == 1)))
    fp = float(np.sum(pred & (y == 0))) * w_neg
    fn = float(np.sum(~pred & (y == 1)))
    return tp, fp, fn


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / (tp + fn) if tp + fn else float("nan")
    f = 2 * p * r / (p + r) if p and r and p + r else 0.0
    return p, r, f


def best_f1_threshold(y, score, w_neg):
    """Threshold that maximises F1 on a validation set whose negatives are weighted back to full size."""
    order = np.argsort(-score)
    ys = y[order]
    tp = np.cumsum(ys == 1).astype(float)
    fp = np.cumsum(ys == 0).astype(float) * w_neg
    pos = tp[-1]
    f1 = 2 * tp / (2 * tp + fp + (pos - tp))
    # only cut between distinct score values
    s = score[order]
    valid = np.r_[s[1:] != s[:-1], True]
    k = int(np.argmax(np.where(valid, f1, -1)))
    return float(s[k])


def average_precision_weighted(y, score, w_neg):
    order = np.argsort(-score, kind="mergesort")
    ys = y[order]
    tp = np.cumsum(ys == 1).astype(float)
    fp = np.cumsum(ys == 0).astype(float) * w_neg
    prec = tp / (tp + fp)
    return float(np.sum(prec[ys == 1]) / max(tp[-1], 1))


def feat_files(feat_dir, start, end):
    """Feature files (one per quarter) that overlap [start, end]."""
    out = []
    for p in sorted(glob.glob(os.path.join(feat_dir, "feat_*.parquet"))):
        q = os.path.basename(p)[5:12]                       # Q1_2024
        year, qn = int(q[3:]), int(q[1])
        q_start = pd.Timestamp(year=year, month=3 * qn - 2, day=1)
        q_end = q_start + pd.offsets.QuarterEnd(0)
        if q_end >= start and q_start <= end:
            out.append(p)
    return sorted(out, key=lambda p: (int(os.path.basename(p)[8:12]), int(os.path.basename(p)[6])))
