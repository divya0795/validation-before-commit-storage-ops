#!/usr/bin/env python3
"""Step 1 of Experiment 1: reduce the Backblaze Drive Stats archives to what the study needs.

Reads every daily CSV inside the quarterly zip files and writes, per quarter:
  weekly_<Q>.parquet    every drive's record on each Monday (the weekly scoring snapshot)
  failures_<Q>.parquet  every record with failure == 1 (the drive's last day)
  daily_<Q>.parquet     drive count per day and model (for drive-days and failure rates)
  seen_<Q>.parquet      first and last date each serial number appears in the quarter

Usage:
  python extract.py --zips ~/backblaze-drive-stats/zips --out ~/backblaze-drive-stats/extract [--workers 6]

Nothing here samples or filters drives; filtering happens in build_features.py so that it is recorded.
"""
import argparse
import os
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

# SMART attributes kept. Raw values for all; normalized values for a few that vendors encode in raw.
RAW = [1, 3, 4, 5, 7, 9, 10, 12, 187, 188, 190, 192, 193, 194, 197, 198, 199, 240, 241, 242]
NORM = [1, 3, 5, 7, 187, 194]
ID_COLS = ["date", "serial_number", "model", "capacity_bytes", "failure"]
SMART_COLS = [f"smart_{i}_raw" for i in RAW] + [f"smart_{i}_normalized" for i in NORM]
WANTED = set(ID_COLS + SMART_COLS)


def read_day(zf, name):
    with zf.open(name) as fh:
        df = pd.read_csv(fh, usecols=lambda c: c in WANTED, low_memory=False)
    for c in SMART_COLS:
        if c not in df.columns:
            df[c] = float("nan")
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
    df["date"] = pd.to_datetime(df["date"])
    df["failure"] = df["failure"].astype("int8")
    df["capacity_bytes"] = pd.to_numeric(df["capacity_bytes"], errors="coerce").astype("float64")
    return df[ID_COLS + SMART_COLS]


def do_quarter(args):
    zip_path, out_dir = args
    q = os.path.basename(zip_path).replace("data_", "").replace(".zip", "")
    done = os.path.join(out_dir, f"seen_{q}.parquet")
    if os.path.exists(done):
        return q, "already done"
    zf = zipfile.ZipFile(zip_path)
    names = sorted(n for n in zf.namelist() if n.endswith(".csv") and "__MACOSX" not in n)
    weekly, failures, daily = [], [], []
    seen = None
    for name in names:
        df = read_day(zf, name)
        day = df["date"].iloc[0]
        if day.weekday() == 0:  # Monday
            weekly.append(df)
        f = df[df["failure"] == 1]
        if len(f):
            failures.append(f)
        daily.append(df.groupby("model", sort=False).agg(drives=("serial_number", "size"),
                                                         failures=("failure", "sum"),
                                                         capacity_bytes=("capacity_bytes", "median")
                                                         ).reset_index().assign(date=day))
        s = df[["serial_number", "model"]].drop_duplicates("serial_number").assign(first=day, last=day)
        if seen is None:
            seen = s
        else:
            seen = pd.concat([seen, s]).groupby("serial_number", sort=False).agg(
                model=("model", "first"), first=("first", "min"), last=("last", "max")).reset_index()
    pd.concat(weekly).to_parquet(os.path.join(out_dir, f"weekly_{q}.parquet"), index=False)
    (pd.concat(failures) if failures else df.iloc[0:0]).to_parquet(
        os.path.join(out_dir, f"failures_{q}.parquet"), index=False)
    pd.concat(daily).to_parquet(os.path.join(out_dir, f"daily_{q}.parquet"), index=False)
    seen.to_parquet(done, index=False)
    return q, f"{len(names)} days"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zips", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    zips = os.path.expanduser(a.zips)
    out = os.path.expanduser(a.out)
    os.makedirs(out, exist_ok=True)
    jobs = [(os.path.join(zips, z), out) for z in sorted(os.listdir(zips)) if z.endswith(".zip")]
    if not jobs:
        sys.exit("no zip files found")
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for q, msg in ex.map(do_quarter, jobs):
            print(q, msg, flush=True)


if __name__ == "__main__":
    main()
