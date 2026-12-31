#!/usr/bin/env python3
"""Revision, Experiment 1: the split-design comparison with a fourth design, matched training sizes,
and independent negative samples.

s2_splits.py compared three designs on one negative sample with five seeds. Reviewers asked for three
things it cannot answer:

  1. a design that is chronological AND keeps the test drives out of training (the three designs do not
     separate the two kinds of leakage);
  2. the same number of training rows in every design (the designs differ in training size);
  3. more seeds and independent samples of the negative rows.

Designs
  random          rows assigned to train / validation / test at random
  grouped         drives assigned at random, so no drive is on both sides
  chrono          train on the earliest part, validate on the next, test on 2025
  chrono_grouped  drives are split at random into two halves. Train and validate on the first half with
                  the chronological dates; test on the 2025 rows of the second half. No test drive has a
                  row in training or validation. The same model is also scored on the 2025 rows of the
                  first half (columns *_seen), which differ from the test rows only in that their drives
                  were in training.

Variants
  as_designed     each design's own training rows
  matched         every design's training rows are subsampled at random to the number of training rows
                  of chrono_grouped for that seed (the smallest), so training size cannot explain a
                  difference

Models: the three of the submitted manuscript and lr64, the logistic regression fitted in double precision
(common.make_model), because the submitted one does not reproduce exactly across machines.

Negative samples 0..K-1 come from r1_pools.py (sample 0 is the pool of the submitted manuscript). Sample
0 with seeds 0-4, as designed, repeats the submitted run and must give its numbers.

One file per (sample, seed) is written to the work folder, so a stopped run resumes.

Writes results/exp1_r1_split_designs_runs.csv and results/exp1_r1_split_designs_summary.csv.

Usage: python r1_splits.py --features ~/idea609/data/features --work ~/idea609/work/r1_splits
                           --out ../results [--samples 5] [--seeds 5]
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

from common import (FEATURES, NEG_WEIGHT, TEST_END, TEST_SHARE, TEST_START, TRAIN_END, TRAIN_SHARE,
                    VAL_END, VAL_SHARE, VAL_START, average_precision_weighted, best_f1_threshold, make_model,
                    prf, weighted_counts)

MODELS = ("hgb", "rf", "lr", "lr64")       # lr64: see common.make_model
DESIGNS = {"random": 1, "grouped": 2, "chrono": 3, "chrono_grouped": 4}
HELD_OUT_SHARE = 0.5


def split_masks(design, date, drive, rng):
    """Train, validation and test masks, and for chrono_grouped the 2025 rows of the training drives."""
    n = len(date)
    in_train = date <= TRAIN_END
    in_val = (date >= VAL_START) & (date <= VAL_END)
    in_test = (date >= TEST_START) & (date <= TEST_END)
    if design == "chrono":
        return in_train, in_val, in_test, None
    if design == "chrono_grouped":
        ids, inv = np.unique(drive, return_inverse=True)
        held = (rng.random(len(ids)) >= 1 - HELD_OUT_SHARE)[inv]
        return in_train & ~held, in_val & ~held, in_test & held, in_test & ~held
    if design == "random":
        u = rng.random(n)
    else:
        ids, inv = np.unique(drive, return_inverse=True)
        u = rng.random(len(ids))[inv]
    return (u < TRAIN_SHARE, (u >= TRAIN_SHARE) & (u < TRAIN_SHARE + VAL_SHARE), u >= 1 - TEST_SHARE, None)


def metrics(y, s, thr, tag=""):
    tp, fp, fn = weighted_counts(y, s, thr, NEG_WEIGHT)
    p, r, f1 = prf(tp, fp, fn)
    return {f"precision{tag}": p, f"recall{tag}": r, f"f1{tag}": f1,
            f"ap{tag}": average_precision_weighted(y, s, NEG_WEIGHT)}


def run_cell(pool, sample, seed):
    X = pool[FEATURES].to_numpy(dtype="float32")
    y, date, drive = pool["y"].to_numpy(), pool["date"].to_numpy(), pool["drive_id"].to_numpy()
    masks = {d: split_masks(d, date, drive, np.random.default_rng(1000 * seed + code))
             for d, code in DESIGNS.items()}
    n_match = int(masks["chrono_grouped"][0].sum())
    rows = []
    for design, code in DESIGNS.items():
        tr_full, va, te, seen = masks[design]
        for variant in ("as_designed", "matched"):
            tr = tr_full
            if variant == "matched" and design != "chrono_grouped":
                idx = np.flatnonzero(tr_full)
                pick = np.random.default_rng(1000 * seed + 10 + code).choice(idx, size=n_match, replace=False)
                tr = np.zeros(len(y), dtype=bool)
                tr[pick] = True
            if variant == "matched" and design == "chrono_grouped":
                # its training set is the size every other design is matched to: same rows, no refit
                rows += [dict(r, variant="matched") for r in rows
                         if r["design"] == design and r["variant"] == "as_designed"]
                continue
            train_drives = set(drive[tr])
            pos_train_drives = set(drive[tr & (y == 1)])
            te_pos = te & (y == 1)
            leak_pos = float(np.mean([d in pos_train_drives for d in drive[te_pos]]))
            leak_any = float(np.mean([d in train_drives for d in drive[te]]))
            if design in ("grouped", "chrono_grouped"):
                assert leak_any == 0.0, "a test drive has a training row in a drive-disjoint design"
            for name in MODELS:
                t0 = time.time()
                m = make_model(name, seed).fit(X[tr], y[tr])
                s_va, s_te = m.predict_proba(X[va])[:, 1], m.predict_proba(X[te])[:, 1]
                thr = best_f1_threshold(y[va], s_va, NEG_WEIGHT)
                row = dict(sample=sample, seed=seed, design=design, variant=variant, model=name, threshold=thr)
                row.update(metrics(y[te], s_te, thr))
                fpr = float(np.mean(s_te[y[te] == 0] >= thr))
                row["precision_balanced"] = row["recall"] / (row["recall"] + fpr) if row["recall"] + fpr else np.nan
                in25 = (date[te] >= TEST_START) & (date[te] <= TEST_END)      # one test period for all designs
                row.update(metrics(y[te][in25], s_te[in25], thr, "_2025"))
                if seen is not None:                                           # same model, training drives
                    row.update(metrics(y[seen], m.predict_proba(X[seen])[:, 1], thr, "_seen"))
                    row["n_seen"], row["n_seen_pos"] = int(seen.sum()), int((seen & (y == 1)).sum())
                row.update(n_train=int(tr.sum()), n_train_pos=int((tr & (y == 1)).sum()),
                           n_val_pos=int((va & (y == 1)).sum()), n_test=int(te.sum()), n_test_pos=int(te_pos.sum()),
                           n_test_2025=int(in25.sum()),
                           test_pos_rows_with_drive_in_train=leak_pos, test_rows_with_drive_in_train=leak_any,
                           seconds=round(time.time() - t0, 1))
                rows.append(row)
                print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()
                       if k in ("sample", "seed", "design", "variant", "model", "precision", "recall", "ap",
                                "precision_2025", "n_train", "seconds")}, flush=True)
    return pd.DataFrame(rows)


def summarise(df):
    cols = ["precision", "recall", "f1", "ap", "precision_balanced", "precision_2025", "recall_2025",
            "ap_2025", "precision_seen", "recall_seen", "ap_seen", "n_train", "n_train_pos", "n_test_pos",
            "test_pos_rows_with_drive_in_train", "test_rows_with_drive_in_train"]
    out = []
    for (design, variant, model), g in df.groupby(["design", "variant", "model"], sort=False):
        row = dict(design=design, variant=variant, model=model, runs=len(g), samples=g["sample"].nunique(),
                   seeds=g["seed"].nunique())
        per_sample = g.groupby("sample")
        for c in cols:
            row[f"{c}_mean"], row[f"{c}_sd"] = g[c].mean(), g[c].std()
            row[f"{c}_min"], row[f"{c}_max"] = g[c].min(), g[c].max()
            # spread from the training seed alone, and from the negative sample alone
            row[f"{c}_sd_seeds_within_sample"] = per_sample[c].std().mean()
            row[f"{c}_sd_between_sample_means"] = per_sample[c].mean().std()
        out.append(row)
    return pd.DataFrame(out).round(6)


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
    parts = []
    for sample in range(a.samples):
        pool = None
        for seed in range(a.seeds):
            path = os.path.join(work, f"cell_neg{sample}_seed{seed}.csv")
            if not os.path.exists(path):
                if pool is None:
                    pool = pd.read_parquet(os.path.join(feat, f"pool_neg{sample}.parquet"))
                run_cell(pool, sample, seed).to_csv(path + ".tmp", index=False)
                os.replace(path + ".tmp", path)
            parts.append(pd.read_csv(path))
    df = pd.concat(parts, ignore_index=True)
    df.to_csv(os.path.join(out, "exp1_r1_split_designs_runs.csv"), index=False)
    summ = summarise(df)
    summ.to_csv(os.path.join(out, "exp1_r1_split_designs_summary.csv"), index=False)
    pd.set_option("display.width", 250)
    show = ["design", "variant", "model", "runs", "precision_mean", "precision_sd", "recall_mean", "ap_mean",
            "precision_2025_mean", "ap_2025_mean", "precision_seen_mean", "n_train_mean"]
    print(summ[show].to_string(index=False))


if __name__ == "__main__":
    main()
