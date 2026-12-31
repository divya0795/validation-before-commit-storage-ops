"""Shared pieces of the revision analyses that read the every-row score tables of r1_fleet.py."""
import glob
import os

import numpy as np
import pandas as pd

from s4_analyze import alerts_for, window_stats


def paths(features):
    feat = os.path.expanduser(features)
    base = os.path.dirname(feat.rstrip("/"))
    return feat, os.path.join(base, "scores_r1"), os.path.join(base, "scores")


def load_scores(sdir, columns, start=None, end=None):
    """Rows of the all_<quarter>.parquet tables between two dates, in date order."""
    parts = []
    for p in sorted(glob.glob(os.path.join(sdir, "all_*.parquet")),
                    key=lambda p: (int(os.path.basename(p)[7:11]), int(os.path.basename(p)[5]))):
        f = pd.read_parquet(p, columns=columns)
        if start is not None:
            f = f[f["date"] >= start]
        if end is not None:
            f = f[f["date"] <= end]
        if len(f):
            parts.append(f)
    return pd.concat(parts, ignore_index=True)


def recall_matched(hits, col, target, drives, fleet, start, end):
    """The cut on `col` whose recall in the window is closest to `target` from above, by bisection."""
    s = np.sort(hits[col].unique())
    a, b = 0, len(s) - 1
    rec = lambda i: window_stats(alerts_for(hits, float(s[i]), col=col), drives, fleet, start, end,
                                 boot=False)["recall"]
    if rec(a) < target:
        return float(s[a])                       # even the lowest kept cut does not reach the target
    while b - a > 1:
        m = (a + b) // 2
        a, b = (m, b) if rec(m) >= target else (a, m)
    return float(s[a])
