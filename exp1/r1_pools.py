#!/usr/bin/env python3
"""Revision, Experiment 1: independent samples of the negative rows.

build_features.py keeps every positive row of 2024-2025 and a 2% random sample of the negative rows
(seed 609) in pool.parquet. Every model of the submitted manuscript was trained on that one sample. This
script draws further samples by the same rule from the same feature tables, one per seed:

  pool_neg<k>.parquet   every positive row plus a 2% sample of negative rows drawn with seed 609 + k

Sample 0 is drawn with the original seed and must equal pool.parquet row for row; the script checks that
before it writes anything else, so the procedure is known to be the one that built the original pool.

Usage: python r1_pools.py --features ~/idea609/data/features --samples 5
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

from build_features import NEG_SHARE, POOL_SEED, quarter_key


def draw(feat, seed):
    rng = np.random.default_rng(seed)
    parts = []
    for path in sorted(glob.glob(os.path.join(feat, "feat_*.parquet")), key=quarter_key):
        q = pd.read_parquet(path)
        if q["date"].max() < pd.Timestamp("2026-01-01"):
            parts.append(q[(q["y"] == 1) | (rng.random(len(q)) < NEG_SHARE)])
    return pd.concat(parts, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--samples", type=int, default=5)
    a = ap.parse_args()
    feat = os.path.expanduser(a.features)
    original = pd.read_parquet(os.path.join(feat, "pool.parquet"))
    for k in range(a.samples):
        out = os.path.join(feat, f"pool_neg{k}.parquet")
        if os.path.exists(out):
            print(f"sample {k}: exists", flush=True)
            continue
        pool = draw(feat, POOL_SEED + k)
        if k == 0:
            pd.testing.assert_frame_equal(pool, original, check_exact=True)
            print("sample 0 equals pool.parquet row for row", flush=True)
        else:
            both = pool[pool["y"] == 0].merge(original.loc[original["y"] == 0, ["drive_id", "date"]],
                                              on=["drive_id", "date"])
            print(f"sample {k}: {len(pool)} rows, {int(pool['y'].sum())} positive, "
                  f"{len(both)} negative rows shared with the original sample "
                  f"({100 * len(both) / int((pool['y'] == 0).sum()):.2f}%)", flush=True)
        pool.to_parquet(out + ".tmp", index=False)
        os.replace(out + ".tmp", out)


if __name__ == "__main__":
    main()
