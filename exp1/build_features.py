#!/usr/bin/env python3
"""Step 2 of Experiment 1: turn the weekly snapshots into labelled feature tables.

Reads the output of extract.py and writes:
  drives.parquet        one row per hard-disk data drive: integer id, model, maker, capacity, first and
                        last day seen, failure date (if it failed in the data)
  feat_<Q>.parquet      one row per drive per Monday: features, days to failure, 30-day label
  pool.parquet          every positive row plus a fixed random share of negative rows, 2024-2025
                        (used by the split-design comparison, which needs one table in memory)
  build_report.json     what was kept and dropped

Scope filter (recorded in build_report.json): hard-disk data drives only. A model is kept when its median
capacity is at least 4 TB and its name does not mark it as an SSD or a boot device.

Label: a row is positive when the drive's failure date is 1 to 30 days after the snapshot date.
Rows dated on or after the failure date are dropped.

Usage:
  python build_features.py --extract ~/backblaze-drive-stats/extract --out ~/backblaze-drive-stats/features
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

RAW = [1, 3, 4, 5, 7, 9, 10, 12, 187, 188, 190, 192, 193, 194, 197, 198, 199, 240, 241, 242]
NORM = [1, 3, 5, 7, 187, 194]
COUNTERS = [5, 187, 188, 197, 198, 199]          # error counters that get 7- and 28-day changes
RAW_COLS = [f"smart_{i}_raw" for i in RAW]
NORM_COLS = [f"smart_{i}_normalized" for i in NORM]
DELTA_COLS = [f"d7_{i}" for i in COUNTERS] + [f"d28_{i}" for i in COUNTERS]
FEATURES = RAW_COLS + NORM_COLS + DELTA_COLS + ["capacity_tb", "maker"]
HORIZON = 30
NEG_SHARE = 0.02                                  # share of negative rows kept in pool.parquet
POOL_SEED = 609


def maker_of(model):
    m = model.upper()
    if m.startswith("ST") or "SEAGATE" in m:
        return 0
    if m.startswith("TOSHIBA"):
        return 1
    if m.startswith("HGST") or m.startswith("WDC") or m.startswith("WUH") or m.startswith("WD"):
        return 2
    return 3


def quarter_key(path):
    q = os.path.basename(path).split("_", 1)[1].replace(".parquet", "")   # Q1_2024
    return (int(q[3:]), int(q[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ext, out = os.path.expanduser(a.extract), os.path.expanduser(a.out)
    os.makedirs(out, exist_ok=True)
    report = {}

    # ---- drive table -------------------------------------------------------------------------------
    seen = pd.concat(pd.read_parquet(p) for p in glob.glob(os.path.join(ext, "seen_*.parquet")))
    seen = seen.groupby("serial_number").agg(model=("model", "first"), first=("first", "min"),
                                             last=("last", "max")).reset_index()
    daily = pd.concat(pd.read_parquet(p) for p in glob.glob(os.path.join(ext, "daily_*.parquet")))
    cap = daily.groupby("model")["capacity_bytes"].median()
    is_hdd_data = (cap >= 4e12) & ~cap.index.str.upper().str.contains("SSD|DELLBOSS|SA510|IRONWOLF ZA")
    keep_models = set(cap.index[is_hdd_data])
    fails = pd.concat(pd.read_parquet(p, columns=["serial_number", "date"])
                      for p in glob.glob(os.path.join(ext, "failures_*.parquet")))
    fail_date = fails.groupby("serial_number")["date"].min()

    report["serials_all"] = int(len(seen))
    report["failures_all"] = int(len(fail_date))
    drives = seen[seen["model"].isin(keep_models)].copy()
    drives["fail_date"] = drives["serial_number"].map(fail_date)
    drives["maker"] = drives["model"].map(maker_of).astype("int8")
    drives["capacity_tb"] = (drives["model"].map(cap) / 1e12).round(1).astype("float32")
    drives = drives.sort_values("serial_number").reset_index(drop=True)
    drives["drive_id"] = np.arange(len(drives), dtype="int32")
    drives.to_parquet(os.path.join(out, "drives.parquet"), index=False)
    report["drives_kept"] = int(len(drives))
    report["failures_kept"] = int(drives["fail_date"].notna().sum())
    report["models_kept"] = sorted(keep_models)
    report["models_dropped"] = sorted(set(cap.index) - keep_models)

    # drive-days and failures per calendar year, kept models only (for the failure-rate check)
    dk = daily[daily["model"].isin(keep_models)].assign(year=lambda d: d["date"].dt.year)
    by_year = dk.groupby("year").agg(drive_days=("drives", "sum"), failures=("failures", "sum"))
    by_year["afr_pct"] = 100 * by_year["failures"] / (by_year["drive_days"] / 365)
    report["by_year"] = {int(y): {k: float(v) for k, v in r.items()} for y, r in by_year.iterrows()}

    id_of = drives.set_index("serial_number")["drive_id"]
    static = drives.set_index("drive_id")[["maker", "capacity_tb", "fail_date"]]

    # ---- weekly features, streamed in date order -----------------------------------------------------
    history = {}                                   # date -> counters frame indexed by drive_id
    pool_parts, rows_total, pos_total = [], 0, 0
    rng = np.random.default_rng(POOL_SEED)
    for path in sorted(glob.glob(os.path.join(ext, "weekly_*.parquet")), key=quarter_key):
        wk = pd.read_parquet(path)
        wk = wk[wk["model"].isin(keep_models)]
        wk["drive_id"] = wk["serial_number"].map(id_of).astype("int32")
        out_parts = []
        for day, df in wk.groupby("date", sort=True):
            df = df.drop_duplicates("drive_id").set_index("drive_id")
            cur = df[[f"smart_{i}_raw" for i in COUNTERS]]
            for lag, tag in ((7, "d7"), (28, "d28")):
                prev = history.get(day - pd.Timedelta(days=lag))
                for i in COUNTERS:
                    col = f"smart_{i}_raw"
                    df[f"{tag}_{i}"] = cur[col] - prev[col].reindex(df.index) if prev is not None else np.nan
            history[day] = cur
            for old in [d for d in history if d < day - pd.Timedelta(days=28)]:
                del history[old]
            df = df.join(static)
            dtf = (df["fail_date"] - day).dt.days.astype("float32")
            df = df[~(dtf <= 0)]                   # drop the failure-day row and anything after it
            dtf = dtf.reindex(df.index)
            f = df[RAW_COLS + NORM_COLS + DELTA_COLS + ["capacity_tb", "maker"]].astype("float32")
            f.insert(0, "date", day)
            f["dtf"] = dtf
            f["y"] = ((dtf >= 1) & (dtf <= HORIZON)).astype("int8")
            out_parts.append(f.reset_index())
        q = pd.concat(out_parts, ignore_index=True)
        name = os.path.basename(path).replace("weekly_", "feat_")
        q.to_parquet(os.path.join(out, name), index=False)
        rows_total += len(q)
        pos_total += int(q["y"].sum())
        if q["date"].max() < pd.Timestamp("2026-01-01"):
            keep = (q["y"] == 1) | (rng.random(len(q)) < NEG_SHARE)
            pool_parts.append(q[keep])
        print(name, len(q), int(q["y"].sum()), flush=True)
    pool = pd.concat(pool_parts, ignore_index=True)
    pool.to_parquet(os.path.join(out, "pool.parquet"), index=False)
    report.update(rows=rows_total, positives=pos_total, pool_rows=int(len(pool)),
                  pool_positives=int(pool["y"].sum()), neg_share=NEG_SHARE, horizon_days=HORIZON,
                  features=FEATURES)
    json.dump(report, open(os.path.join(out, "build_report.json"), "w"), indent=1, default=str)
    print(json.dumps({k: v for k, v in report.items() if k not in ("models_kept", "models_dropped",
                                                                   "features")}, indent=1, default=str))


if __name__ == "__main__":
    main()
