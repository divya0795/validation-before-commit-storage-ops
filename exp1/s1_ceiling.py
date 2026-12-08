#!/usr/bin/env python3
"""Experiment 1, question (a): how many failed drives show any SMART warning first?

For every hard-disk data drive that failed in the data, look at three records: the last weekly snapshot
before the failure (1 to 7 days ahead), the snapshot about four weeks ahead (22 to 28 days), and the
record on the failure day itself. Report the share with a non-zero raw value on any of the five SMART
attributes Backblaze reports watching (5, 187, 188, 197, 198). For comparison, the same share among
drives that did not fail, on one snapshot date per year.

Usage: python s1_ceiling.py --extract ~/backblaze-drive-stats/extract \
           --features ~/backblaze-drive-stats/features --out ../results
"""
import argparse
import glob
import json
import os

import pandas as pd

from common import FIVE

MAKERS = {0: "Seagate", 1: "Toshiba", 2: "HGST/WDC", 3: "other"}
COLS = [f"smart_{i}_raw" for i in FIVE]


def any_nonzero(df):
    return (df[COLS].fillna(0) > 0).any(axis=1)


def share(mask):
    return {"n": int(len(mask)), "any_of_five_pct": round(100 * float(mask.mean()), 2) if len(mask) else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ext, feat = os.path.expanduser(a.extract), os.path.expanduser(a.features)
    drives = pd.read_parquet(os.path.join(feat, "drives.parquet"))
    maker = drives.set_index("drive_id")["maker"]

    need = ["drive_id", "date", "dtf", "maker"] + COLS
    last, month, healthy = [], [], []
    ref_dates = {pd.Timestamp("2024-07-01"), pd.Timestamp("2025-07-07"), pd.Timestamp("2026-07-06")}
    for p in sorted(glob.glob(os.path.join(feat, "feat_*.parquet"))):
        f = pd.read_parquet(p, columns=need)
        last.append(f[(f["dtf"] >= 1) & (f["dtf"] <= 7)])
        month.append(f[(f["dtf"] >= 22) & (f["dtf"] <= 28)])
        healthy.append(f[f["date"].isin(ref_dates) & f["dtf"].isna()])
    last, month, healthy = pd.concat(last), pd.concat(month), pd.concat(healthy)

    fday = pd.concat(pd.read_parquet(p) for p in glob.glob(os.path.join(ext, "failures_*.parquet")))
    fday = fday.merge(drives[["serial_number", "drive_id", "maker"]], on="serial_number")
    fday = fday.sort_values("date").drop_duplicates("drive_id")

    out = {"attributes": FIVE, "failed_drives_in_scope": int(drives["fail_date"].notna().sum())}
    for label, df in (("last_snapshot_1_to_7_days_before", last), ("snapshot_22_to_28_days_before", month),
                      ("failure_day_record", fday), ("drives_that_did_not_fail_reference_dates", healthy)):
        m = any_nonzero(df)
        block = {"all": share(m)}
        for code, name in MAKERS.items():
            sel = df["maker"] == code
            if sel.sum() >= 50:
                block[name] = share(m[sel])
        block["by_year"] = {str(y): share(m[df["date"].dt.year == y])
                            for y in sorted(df["date"].dt.year.unique())}
        out[label] = block
    # each attribute alone, on the last snapshot before failure
    out["last_snapshot_each_attribute_pct"] = {
        str(i): round(100 * float((last[f"smart_{i}_raw"].fillna(0) > 0).mean()), 2) for i in FIVE}
    out["last_snapshot_attribute_reported_pct"] = {
        str(i): round(100 * float(last[f"smart_{i}_raw"].notna().mean()), 2) for i in FIVE}
    os.makedirs(os.path.expanduser(a.out), exist_ok=True)
    json.dump(out, open(os.path.join(os.path.expanduser(a.out), "exp1_signal_ceiling.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
