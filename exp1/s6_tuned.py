#!/usr/bin/env python3
"""Experiment 1, tuned baselines: does tuning change the operator's figures?

The main run fixes every setting in advance. This script tunes two baselines on the 2024 validation part
only and then runs them through the same full-fleet alert accounting for 2025:

  hgb_tuned    gradient boosting, settings chosen from GRID by weighted average precision on validation
  rule_tuned   a rule on the five watched counters: alert when any counter, or any 7-day rise, is at or
               above its cutoff. The ten cutoffs are chosen by coordinate ascent on validation F1,
               starting from "any counter above zero".

Each is also read at the threshold where its 2025 recall matches the untuned gradient boosting model, so
that precision is compared at equal recall.

Writes results/exp1_tuned.json.

Usage: python s6_tuned.py --features ~/backblaze-drive-stats/features --out ../results
"""
import argparse
import itertools
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from common import (FEATURES, FIVE, NEG_WEIGHT, TEST_END, TEST_START, TRAIN_END, VAL_END, VAL_START,
                    average_precision_weighted, best_f1_threshold, feat_files, make_model, prf,
                    weighted_counts)
from s4_analyze import alerts_for, window_stats

SEED = 0
KEEP_SHARE = 0.03
GRID = dict(learning_rate=(0.03, 0.1), max_leaf_nodes=(15, 31, 63), max_iter=(300, 600),
            min_samples_leaf=(20, 100), l2_regularization=(1.0,))
CUTS = (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, np.inf)
KEEP = ("alerts", "true_alerts", "false_alarms", "failures", "caught", "precision", "recall",
        "precision_ci95", "recall_ci95", "precision_90_days", "false_alarms_per_1000_drive_years",
        "false_alarms_on_drives_that_never_failed", "never_failed_drives_alerted", "first_alert_precision")


def rule_fires(df, cuts):
    """cuts: ten cutoffs, five on the raw counters and five on their 7-day rise."""
    fire = np.zeros(len(df), dtype=bool)
    for j, i in enumerate(FIVE):
        fire |= df[f"smart_{i}_raw"].fillna(0).to_numpy() >= cuts[j]
        fire |= df[f"d7_{i}"].fillna(0).to_numpy() >= cuts[5 + j]
    return fire


def f1_of(fire, y):
    return prf(*weighted_counts(y, fire.astype(float), 0.5, NEG_WEIGHT))[2]


def tune_rule(val):
    y = val["y"].to_numpy()
    cuts = [1.0] * 5 + [np.inf] * 5                      # "any counter above zero"
    best = f1_of(rule_fires(val, cuts), y)
    start, changed, passes = best, True, 0
    while changed and passes < 10:
        changed, passes = False, passes + 1
        for j in range(10):
            for c in CUTS:
                trial = cuts[:j] + [float(c)] + cuts[j + 1:]
                f = f1_of(rule_fires(val, trial), y)
                if f > best + 1e-12:
                    best, cuts, changed = f, trial, True
    return cuts, start, best, passes


def at_recall(hits, drives, fleet, target, lo):
    """The threshold whose 2025 recall is closest to `target`, by bisection over the kept scores."""
    s = np.sort(hits.loc[hits["score"] >= lo, "score"].unique())
    a, b = 0, len(s) - 1
    while b - a > 1:
        m = (a + b) // 2
        r = window_stats(alerts_for(hits, float(s[m])), drives, fleet, TEST_START, TEST_END, boot=False)["recall"]
        a, b = (m, b) if r >= target else (a, m)
    return float(s[a])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    feat = os.path.expanduser(a.features)
    sdir = os.path.join(os.path.dirname(feat.rstrip("/")), "scores")
    out = os.path.expanduser(a.out)
    pool = pd.read_parquet(os.path.join(feat, "pool.parquet"))
    drives = pd.read_parquet(os.path.join(feat, "drives.parquet"))
    fleet = pd.read_parquet(os.path.join(sdir, "fleet_by_date.parquet"))
    X, y, date = pool[FEATURES].to_numpy(dtype="float32"), pool["y"].to_numpy(), pool["date"]
    tr = (date <= TRAIN_END).to_numpy()
    va = ((date >= VAL_START) & (date <= VAL_END)).to_numpy()
    te = ((date >= TEST_START) & (date <= TEST_END)).to_numpy()
    res = {"grid": [], "rule": {}, "deployment_2025": {}}

    # ---- tune gradient boosting on validation average precision ----------------------------------------
    base = make_model("hgb", SEED).fit(X[tr], y[tr])
    s_base = base.predict_proba(X[va])[:, 1]
    res["untuned"] = dict(val_ap=average_precision_weighted(y[va], s_base, NEG_WEIGHT),
                          ap_2025_rows=average_precision_weighted(y[te], base.predict_proba(X[te])[:, 1],
                                                                  NEG_WEIGHT))
    best = None
    for vals in itertools.product(*GRID.values()):
        kw = dict(zip(GRID, vals))
        t0 = time.time()
        m = HistGradientBoostingClassifier(early_stopping=False, random_state=SEED, **kw).fit(X[tr], y[tr])
        ap_v = average_precision_weighted(y[va], m.predict_proba(X[va])[:, 1], NEG_WEIGHT)
        res["grid"].append(dict(kw, val_ap=ap_v, seconds=round(time.time() - t0, 1)))
        print(json.dumps(res["grid"][-1]), flush=True)
        if best is None or ap_v > best[0]:
            best = (ap_v, kw, m)
    ap_v, kw, tuned = best
    s_va = tuned.predict_proba(X[va])[:, 1]
    thr_t = best_f1_threshold(y[va], s_va, NEG_WEIGHT)
    res["tuned"] = dict(settings=kw, val_ap=ap_v, threshold=thr_t, configurations_tried=len(res["grid"]),
                        ap_2025_rows=average_precision_weighted(y[te], tuned.predict_proba(X[te])[:, 1],
                                                                NEG_WEIGHT))

    # ---- tune the rule on validation F1 ------------------------------------------------------------------
    cuts, f_start, f_best, passes = tune_rule(pool[va])
    res["rule"] = dict(counters=FIVE, raw_cutoffs=[None if np.isinf(c) else c for c in cuts[:5]],
                       rise_cutoffs=[None if np.isinf(c) else c for c in cuts[5:]],
                       val_f1_any_nonzero=f_start, val_f1_tuned=f_best, passes=passes)
    print(json.dumps(res["tuned"]), json.dumps(res["rule"]), flush=True)

    # ---- score the whole fleet for 2025 ------------------------------------------------------------------
    hits_t, hits_r = [], []
    for path in feat_files(feat, TEST_START, TEST_END):
        f = pd.read_parquet(path)
        f = f[(f["date"] >= TEST_START) & (f["date"] <= TEST_END)]
        if not len(f):
            continue
        s = tuned.predict_proba(f[FEATURES].to_numpy(dtype="float32"))[:, 1].astype("float32")
        k = s >= float(np.quantile(s, 1 - KEEP_SHARE))
        hits_t.append(f.loc[k, ["drive_id", "date", "dtf"]].assign(score=s[k]))
        fire = rule_fires(f, cuts)
        hits_r.append(f.loc[fire, ["drive_id", "date", "dtf"]].assign(score=1.0))
        print(os.path.basename(path), int(k.sum()), int(fire.sum()), flush=True)
    hits_t, hits_r = pd.concat(hits_t, ignore_index=True), pd.concat(hits_r, ignore_index=True)
    lo_t = float(hits_t.groupby(hits_t["date"].dt.to_period("Q"))["score"].min().max())
    assert thr_t >= lo_t, "the tuned threshold is below the scores that were kept"

    thr0 = json.load(open(os.path.join(out, "exp1_thresholds.json")))["hgb"]
    hits0 = pd.read_parquet(os.path.join(sdir, "hits_hgb.parquet"))
    rng = np.random.default_rng(609)
    stat = lambda h, t: window_stats(alerts_for(h, t), drives, fleet, TEST_START, TEST_END, rng=rng)
    dep = {"hgb_untuned": stat(hits0, thr0["threshold"]), "hgb_tuned": stat(hits_t, thr_t),
           "rule_tuned": stat(hits_r, 1.0)}
    for target, tag in ((dep["hgb_untuned"]["recall"], "at_untuned_recall"),
                        (dep["rule_tuned"]["recall"], "at_tuned_rule_recall")):
        for name, h, lo in (("hgb_untuned", hits0, thr0["lowest_score_kept_max"]), ("hgb_tuned", hits_t, lo_t)):
            if name == "hgb_untuned" and tag == "at_untuned_recall":
                continue
            t = at_recall(h, drives, fleet, target, lo)
            dep[f"{name}_{tag}"] = dict(stat(h, t), threshold=t, target_recall=target)
    for d in dep.values():
        p = d["precision"]
        d["break_even_cost_ratio"] = p / (1 - p)
    res["deployment_2025"] = {k: {x: v[x] for x in KEEP + ("break_even_cost_ratio",) if x in v} | (
        {x: v[x] for x in ("threshold", "target_recall") if x in v}) for k, v in dep.items()}
    json.dump(res, open(os.path.join(out, "exp1_tuned.json"), "w"), indent=1)
    print(json.dumps(res["deployment_2025"], indent=1))


if __name__ == "__main__":
    main()
