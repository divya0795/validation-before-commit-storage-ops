#!/usr/bin/env python3
"""Experiment 1, two checks on the "never failed" figures, from the saved score tables.

1. Fixed follow-up. "Never failed" in the main analysis means "no failure record before the data ends", so
   an alert from January has had more time to be proved right than one from December. Here every 2025
   alert is followed for the same number of days F and put in one of four groups: the drive failed within
   30 days (a true alert); it failed 31 to F days after the alert; it was still reporting F days later; or
   it left the data before F days without a failure record. The data ends 2026-09-30, so every 2025 alert
   has at least 270 days.

2. Start-up cohort. The alert accounting starts on the first scored Monday with no drive in a quiet period,
   so every drive already above the threshold has its first alert that day. The first-alert figures are
   recomputed without the drives whose first alert falls in the first four scored weeks.

Writes results/exp1_followup.json.

Usage: python s5_followup.py --features ~/backblaze-drive-stats/features --out ../results
"""
import argparse
import json
import os

import pandas as pd

from common import HORIZON, TEST_END, TEST_START
from s4_analyze import alerts_for

FOLLOW = (90, 180, 270)
STARTUP_WEEKS = 4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    feat = os.path.expanduser(a.features)
    sdir = os.path.join(os.path.dirname(feat.rstrip("/")), "scores")
    out = os.path.expanduser(a.out)
    drives = pd.read_parquet(os.path.join(feat, "drives.parquet")).set_index("drive_id")
    fleet = pd.read_parquet(os.path.join(sdir, "fleet_by_date.parquet"))
    thr = json.load(open(os.path.join(out, "exp1_thresholds.json")))["hgb"]["threshold"]
    al = alerts_for(pd.read_parquet(os.path.join(sdir, "hits_hgb.parquet")), thr)
    al = al[(al["date"] >= TEST_START) & (al["date"] <= TEST_END)].copy()
    data_end = drives["last"].max()
    al["last"] = al["drive_id"].map(drives["last"])
    fl = fleet[(fleet["date"] >= TEST_START) & (fleet["date"] <= TEST_END)]
    weeks, mean_fleet = fl["date"].nunique(), float(fl["drives"].mean())
    per_10k_year = 1e4 / mean_fleet * 52 / weeks
    res = {"alerts_2025": len(al), "data_end": str(data_end.date()), "mean_fleet": mean_fleet, "weeks": weeks,
           "fixed_follow_up": {}, "without_start_up_cohort": {}}

    def groups(t, days):
        """Split alerts (or first alerts) by what happened in the `days` days after the alert."""
        seen = (t["last"] - t["date"]).dt.days
        true = (t["dtf"] >= 1) & (t["dtf"] <= HORIZON)
        later = (t["dtf"] > HORIZON) & (t["dtf"] <= days)
        still = ~true & ~later & (seen >= days)
        left = ~true & ~later & ~still
        return true, later, still, left

    first = al.sort_values("date").groupby("drive_id", as_index=False).first()
    for days in FOLLOW:
        assert (al["date"] + pd.Timedelta(days=days) <= data_end).all()
        d = {}
        for name, t in (("alerts", al), ("drives_at_first_alert", first)):
            true, later, still, left = groups(t, days)
            n = len(t)
            d[name] = dict(n=n, failed_within_30_days=int(true.sum()),
                           failed_31_to_F_days=int(later.sum()),
                           still_reporting_after_F_days=int(still.sum()),
                           left_the_data_before_F_days_without_failure_record=int(left.sum()),
                           share_failed_within_30_days=float(true.mean()),
                           share_failed_within_F_days=float((true | later).mean()),
                           share_still_reporting_after_F_days=float(still.mean()),
                           share_left_without_failure_record=float(left.mean()),
                           no_failure_within_F_days_per_year_10k_fleet=float((still | left).sum() * per_10k_year),
                           still_reporting_after_F_days_per_year_10k_fleet=float(still.sum() * per_10k_year))
        res["fixed_follow_up"][str(days)] = d

    # the main analysis's definition, for comparison
    res["no_failure_record_before_data_end"] = dict(
        alerts=int(al["on_healthy"].sum()), share_of_alerts=float(al["on_healthy"].mean()),
        drives=int(al.loc[al["on_healthy"], "drive_id"].nunique()),
        alerts_per_year_10k_fleet=float(al["on_healthy"].sum() * per_10k_year),
        drives_per_year_10k_fleet=float(al.loc[al["on_healthy"], "drive_id"].nunique() * per_10k_year))

    # without the drives whose first alert falls in the first scored weeks
    cut = TEST_START + pd.Timedelta(days=7 * STARTUP_WEEKS)
    start_up = first[first["date"] < cut]
    steady = first[first["date"] >= cut]
    steady_weeks = fl.loc[fl["date"] >= cut, "date"].nunique()
    k = 1e4 / float(fl.loc[fl["date"] >= cut, "drives"].mean()) * 52 / steady_weeks
    res["without_start_up_cohort"] = dict(
        start_up_weeks=STARTUP_WEEKS, first_alert_on_first_scored_monday=int((first["date"] == TEST_START).sum()),
        drives_first_alerting_in_start_up_weeks=len(start_up),
        start_up_first_alert_precision=float(start_up["true"].mean()),
        start_up_never_failed_drives=int(start_up["on_healthy"].sum()),
        drives_first_alerting_later=len(steady), later_weeks=int(steady_weeks),
        later_first_alerts_true=int(steady["true"].sum()),
        later_first_alert_precision=float(steady["true"].mean()),
        later_never_failed_drives=int(steady["on_healthy"].sum()),
        later_share_never_failed=float(steady["on_healthy"].mean()),
        later_drives_alerted_per_year_10k_fleet=float(len(steady) * k),
        later_never_failed_drives_per_year_10k_fleet=float(steady["on_healthy"].sum() * k),
        all_first_alert_precision=float(first["true"].mean()),
        all_never_failed_drives=int(first["on_healthy"].sum()))
    json.dump(res, open(os.path.join(out, "exp1_followup.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
