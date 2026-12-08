#!/usr/bin/env python3
"""Experiment 1, operator view: alerts, false alarms and missed failures from the deployment run.

How an alert is counted. Every Monday each drive gets a score. A drive whose score is at or above the
threshold raises an alert, and is then quiet for the next three weekly snapshots (the ticket is open). If it is still above the
threshold on the fourth, 28 days later, and has not failed, it alerts again. An alert is TRUE when the drive fails 1 to 30
days after it, and FALSE otherwise. A failure is CAUGHT when a true alert preceded it.

Precision = true alerts / alerts raised in the window.
Recall    = caught failures / failures whose full 30-day lead-up lies inside the window.

Writes to the results folder:
  exp1_deployment.json      each predictor on the 2025 test year and on 2026, with bootstrap intervals
  exp1_pr_curve.csv         precision and recall of each learned predictor across thresholds, 2025
  exp1_quarterly.csv        the 2024 predictor quarter by quarter, and the retrained one in 2026
  exp1_conversion.json      the precision-to-false-alarm conversion, in sample and across slices
  exp1_fleet_10k.json       the same results scaled to a 10,000-drive fleet
and ../exp2/cases.jsonl     alerts (true and false) handed to the language models in Experiment 2

Usage: python s4_analyze.py --features ~/backblaze-drive-stats/features --out ../results
"""
import argparse
import hashlib
import json
import os

import numpy as np
import pandas as pd

from common import HORIZON, LATE_END, LATE_START, TEST_END, TEST_START

GAP = 28                      # days until a drive can alert again (three quiet snapshots in between)
N_BOOT = 2000
SEED = 609
MAKERS = {0: "Seagate", 1: "Toshiba", 2: "HGST/WDC", 3: "other"}
SHOW = ["smart_5_raw", "smart_187_raw", "smart_188_raw", "smart_197_raw", "smart_198_raw", "smart_199_raw",
        "smart_9_raw", "smart_194_raw"]
CASES_PER_KIND = 50


def alert_rows(h):
    """Mark the rows that raise an alert, given every above-threshold row sorted by drive and date."""
    drive = h["drive_id"].to_numpy()
    day = (h["date"].to_numpy().astype("datetime64[D]")).astype("int64")
    keep = np.zeros(len(h), dtype=bool)
    last_drive, last_day = -1, -10**9
    for i in range(len(h)):
        if drive[i] != last_drive:
            last_drive, last_day = drive[i], -10**9
        if day[i] - last_day >= GAP:
            keep[i] = True
            last_day = day[i]
    return keep


def alerts_for(hits, thr, col="score"):
    h = hits[hits[col] >= thr].sort_values(["drive_id", "date"])
    a = h[alert_rows(h)].copy()
    a["true"] = (a["dtf"] >= 1) & (a["dtf"] <= HORIZON)
    a["early"] = (a["dtf"] > HORIZON) & (a["dtf"] <= 90)
    a["on_healthy"] = a["dtf"].isna()
    return a


def window_stats(alerts, drives, fleet, start, end, subset=None, boot=True, rng=None):
    """Counts and rates for one window. `subset` restricts to a set of drive ids (a maker or a model)."""
    d = drives if subset is None else drives[drives["drive_id"].isin(subset)]
    a = alerts[(alerts["date"] >= start) & (alerts["date"] <= end)]
    if subset is not None:
        a = a[a["drive_id"].isin(subset)]
    f_lo, f_hi = start + pd.Timedelta(days=HORIZON), end + pd.Timedelta(days=7)
    failed = d[(d["fail_date"] >= f_lo) & (d["fail_date"] <= f_hi)]
    fail_date = drives.set_index("drive_id")["fail_date"]
    last_day, data_end = drives.set_index("drive_id")["last"], drives["last"].max()
    a_fail = a["drive_id"].map(fail_date)
    caught_ids = set(a.loc[a["true"] & (a_fail >= f_lo) & (a_fail <= f_hi), "drive_id"])
    n_alert, n_true = len(a), int(a["true"].sum())
    n_fail, n_caught = len(failed), len(caught_ids)
    # number of Monday snapshots in the window (a quarter does not start or end on a Monday)
    first_monday = start + pd.Timedelta(days=(7 - start.weekday()) % 7)
    weeks = (end - first_monday).days // 7 + 1
    # exposure: each scored Monday stands for the seven days that start on it, so a window with n Mondays
    # has 7n days of exposure wherever its calendar edges fall
    x_lo, x_hi = first_monday, first_monday + pd.Timedelta(days=7 * weeks - 1)
    present_days = (np.minimum(d["last"], x_hi) - np.maximum(d["first"], x_lo)).dt.days + 1
    drive_years = float(present_days.clip(lower=0).sum()) / 365.0
    out = dict(start=str(start.date()), end=str(end.date()), alerts=n_alert, true_alerts=n_true,
               false_alarms=n_alert - n_true, early_31_to_90_days=int(a["early"].sum()),
               false_alarms_on_drives_that_never_failed=int(a["on_healthy"].sum()),
               failures=n_fail, caught=n_caught, missed=n_fail - n_caught,
               drives_alerted=int(a["drive_id"].nunique()),
               drives_alerted_without_true_alert=int(a["drive_id"].nunique()
                                                     - a.loc[a["true"], "drive_id"].nunique()),
               never_failed_alerts_on_drives_present_on_last_day=int(
                   (a["on_healthy"] & a["drive_id"].map(last_day).eq(data_end)).sum()),
               never_failed_drives_alerted=int(a.loc[a["on_healthy"], "drive_id"].nunique()),
               never_failed_drives_alerted_present_on_last_day=int(
                   a.loc[a["on_healthy"] & a["drive_id"].map(last_day).eq(data_end), "drive_id"].nunique()),
               precision=n_true / n_alert if n_alert else None,
               precision_90_days=(n_true + int(a["early"].sum())) / n_alert if n_alert else None,
               share_of_alerts_on_drives_that_failed_later_in_the_data=
               1 - int(a["on_healthy"].sum()) / n_alert if n_alert else None,
               recall=n_caught / n_fail if n_fail else None,
               drive_years=drive_years, weeks=weeks,
               alerts_per_week=n_alert / weeks,
               false_alarms_per_1000_drive_years=1000 * (n_alert - n_true) / drive_years if drive_years else None)
    out["drives_alerted_without_true_alert_per_1000_drive_years"] = (
        1000 * out["drives_alerted_without_true_alert"] / drive_years if drive_years else None)
    # an action that removes a drive is taken once, at the drive's first alert in the window
    first = a.sort_values("date").groupby("drive_id").first() if n_alert else None
    out["first_alerts_true"] = int(first["true"].sum()) if n_alert else 0
    out["first_alert_precision"] = float(first["true"].mean()) if n_alert else None
    out["drives_with_a_true_alert"] = int(a.loc[a["true"], "drive_id"].nunique())
    if subset is None and fleet is not None:
        fl = fleet[(fleet["date"] >= start) & (fleet["date"] <= end)]
        out["mean_fleet"] = float(fl["drives"].mean())
    if boot and n_alert and n_fail:
        rng = rng or np.random.default_rng(SEED)
        per = pd.DataFrame({"a": a.groupby("drive_id").size(), "t": a.groupby("drive_id")["true"].sum()})
        per = per.reindex(sorted(set(per.index) | set(failed["drive_id"])), fill_value=0)
        per["f"] = per.index.isin(set(failed["drive_id"])).astype(int)
        per["c"] = per.index.isin(caught_ids).astype(int)
        w = rng.poisson(1.0, size=(N_BOOT, len(per)))
        av, tv, fv, cv = (w @ per[c].to_numpy() for c in ("a", "t", "f", "c"))
        ok = (av > 0) & (fv > 0)
        out["precision_ci95"] = [float(x) for x in np.percentile(tv[ok] / av[ok], [2.5, 97.5])]
        out["recall_ci95"] = [float(x) for x in np.percentile(cv[ok] / fv[ok], [2.5, 97.5])]
        out["false_alarms_ci95"] = [float(x) for x in np.percentile((av - tv)[ok], [2.5, 97.5])]
    return out


def conversion(alerts, drives, start, end, ratio=10, draws=10000):
    """A vendor-style test set (every failed drive plus `ratio` healthy drives per failure), drive level."""
    rng = np.random.default_rng(SEED)
    f_lo, f_hi = start + pd.Timedelta(days=HORIZON), end + pd.Timedelta(days=7)
    present = drives[(drives["first"] <= end) & (drives["last"] >= start)]
    failed = present[(present["fail_date"] >= f_lo) & (present["fail_date"] <= f_hi)]
    healthy = present[present["fail_date"].isna()]
    a = alerts[(alerts["date"] >= start) & (alerts["date"] <= end)]
    true_ids = set(a.loc[a["true"], "drive_id"])
    caught = int(failed["drive_id"].isin(true_ids).sum())          # each failed drive counted once
    flagged_healthy = int(a.loc[a["on_healthy"], "drive_id"].nunique())
    n_f, n_h = len(failed), len(healthy)
    recall = caught / n_f
    sample = ratio * n_f
    fp_s = rng.hypergeometric(flagged_healthy, n_h - flagged_healthy, sample, size=draws)
    p_vendor = caught / (caught + fp_s)
    converted = recall * (1 - p_vendor) / p_vendor / ratio * n_h      # the paper's conversion rule
    naive = caught / p_vendor - caught                                  # reading precision as-is
    q = lambda x: [float(v) for v in np.percentile(x, [2.5, 50, 97.5])]
    return dict(failed_drives=n_f, healthy_drives=n_h, caught=caught, recall=recall,
                flagged_healthy_drives_actual=flagged_healthy,
                flagged_drives_total=int(a["drive_id"].nunique()),
                flagged_drives_neither_caught_nor_never_failed=int(
                    a["drive_id"].nunique() - caught - flagged_healthy),
                fleet_precision_drive_level=caught / (caught + flagged_healthy),
                healthy_per_failure_in_fleet=n_h / n_f, test_set_ratio=ratio,
                vendor_precision_q2_5_50_97_5=q(p_vendor),
                false_alarms_read_naively_q=q(naive),
                false_alarms_converted_q=q(converted),
                converted_over_actual_q=q(converted / flagged_healthy))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    feat = os.path.expanduser(a.features)
    sdir = os.path.join(os.path.dirname(feat.rstrip("/")), "scores")
    out = os.path.expanduser(a.out)
    drives = pd.read_parquet(os.path.join(feat, "drives.parquet"))
    fleet = pd.read_parquet(os.path.join(sdir, "fleet_by_date.parquet"))
    thr = json.load(open(os.path.join(out, "exp1_thresholds.json")))
    rng = np.random.default_rng(SEED)

    hits = {m: pd.read_parquet(os.path.join(sdir, f"hits_{m}.parquet")) for m in thr}
    rules = pd.read_parquet(os.path.join(sdir, "rule_hits.parquet"))
    alerts = {m: alerts_for(hits[m], thr[m]["threshold"]) for m in thr}
    alerts["rule_any_nonzero"] = alerts_for(rules, 1, col="nonzero")
    alerts["rule_any_rising"] = alerts_for(rules, 1, col="rising")

    # ---- deployment: 2025 test year and 2026 ----------------------------------------------------------
    dep = {}
    for m, al in alerts.items():
        dep[m] = {}
        if m != "hgb_retrained":
            dep[m]["test_2025"] = window_stats(al, drives, fleet, TEST_START, TEST_END, rng=rng)
        dep[m]["late_2026"] = window_stats(al, drives, fleet, LATE_START, LATE_END, rng=rng)
    json.dump(dep, open(os.path.join(out, "exp1_deployment.json"), "w"), indent=1)

    # ---- precision-recall across thresholds, 2025 ---------------------------------------------------
    rows = []
    for m in ("hgb", "rf", "lr"):
        lo = thr[m]["lowest_score_kept_max"]
        s = hits[m].loc[(hits[m]["date"] <= TEST_END) & (hits[m]["score"] >= lo), "score"]
        for t in np.unique(np.quantile(s, np.linspace(0.0, 0.995, 40))):
            w = window_stats(alerts_for(hits[m], float(t)), drives, fleet, TEST_START, TEST_END, boot=False)
            rows.append(dict(model=m, threshold=float(t), precision=w["precision"], recall=w["recall"],
                             alerts=w["alerts"], false_alarms=w["false_alarms"]))
    pd.DataFrame(rows).to_csv(os.path.join(out, "exp1_pr_curve.csv"), index=False)

    # ---- quarter by quarter ----------------------------------------------------------------------------
    rows = []
    q_starts = pd.date_range("2025-01-01", "2026-07-01", freq="QS")
    for m in ("hgb", "hgb_retrained"):
        for qs in q_starts:
            start = max(qs, TEST_START)
            end = min(qs + pd.offsets.QuarterEnd(0), LATE_END)
            if m == "hgb_retrained" and qs < pd.Timestamp("2026-01-01"):
                continue
            w = window_stats(alerts[m], drives, fleet, start, end, boot=True, rng=rng)
            w.update(model=m, quarter=f"{qs.year}Q{qs.quarter}")
            w["false_alarms_per_10k_drives_per_week"] = 1e4 * w["false_alarms"] / w["weeks"] / w["mean_fleet"]
            rows.append(w)
    pd.DataFrame(rows).to_csv(os.path.join(out, "exp1_quarterly.csv"), index=False)

    # ---- conversion --------------------------------------------------------------------------------------
    conv = {"in_sample_2025": conversion(alerts["hgb"], drives, TEST_START, TEST_END)}
    slices = {"2025_H1": (TEST_START, pd.Timestamp("2025-06-30"), None),
              "2025_H2": (pd.Timestamp("2025-07-07"), TEST_END, None),
              "2026_Jan_Aug": (LATE_START, LATE_END, None)}
    for code, name in MAKERS.items():
        ids = set(drives.loc[drives["maker"] == code, "drive_id"])
        if len(ids) > 5000:
            slices[f"2025_{name}"] = (TEST_START, TEST_END, ids)
    present = drives[(drives["first"] <= TEST_END) & (drives["last"] >= TEST_START)]
    for model in present["model"].value_counts().head(8).index:
        slices[f"2025_model_{model}"] = (TEST_START, TEST_END,
                                         set(drives.loc[drives["model"] == model, "drive_id"]))
    conv["slices"] = {k: window_stats(alerts["hgb"], drives, None, s, e, subset=ids, boot=True, rng=rng)
                      for k, (s, e, ids) in slices.items()}
    base = conv["slices"]["2025_H1"]
    conv["transfer_from_2025_H1"] = {}
    for k in ("2025_H2", "2026_Jan_Aug"):
        w = conv["slices"][k]
        pred_fa = base["false_alarms_per_1000_drive_years"] * w["drive_years"] / 1000
        conv["transfer_from_2025_H1"][k] = dict(
            false_alarms_predicted_from_rate=pred_fa, false_alarms_actual=w["false_alarms"],
            actual_over_predicted=w["false_alarms"] / pred_fa,
            recall_then=base["recall"], recall_now=w["recall"],
            precision_then=base["precision"], precision_now=w["precision"])
    # the retrained model at the 2024 model's operating point in 2026: raise its threshold until its recall
    # (then its false-alarm rate) matches, and read off the other quantity
    ref = dep["hgb"]["late_2026"]
    sweep = []
    hr = hits["hgb_retrained"]
    for t in np.unique(np.quantile(hr.loc[hr["score"] >= thr["hgb_retrained"]["threshold"], "score"],
                                   np.linspace(0.0, 0.6, 61))):
        w = window_stats(alerts_for(hr, float(t)), drives, fleet, LATE_START, LATE_END, boot=False)
        sweep.append(dict(threshold=float(t), recall=w["recall"], precision=w["precision"],
                          false_alarms_per_1000_drive_years=w["false_alarms_per_1000_drive_years"]))
    sw = pd.DataFrame(sweep)
    at_recall = sw.iloc[(sw["recall"] - ref["recall"]).abs().argmin()]
    at_rate = sw.iloc[(sw["false_alarms_per_1000_drive_years"]
                       - ref["false_alarms_per_1000_drive_years"]).abs().argmin()]
    conv["retrained_at_matched_operating_point_2026"] = dict(
        model_2024=dict(threshold=thr["hgb"]["threshold"], recall=ref["recall"], precision=ref["precision"],
                        false_alarms_per_1000_drive_years=ref["false_alarms_per_1000_drive_years"]),
        retrained_as_thresholded=dict(
            threshold=thr["hgb_retrained"]["threshold"], recall=dep["hgb_retrained"]["late_2026"]["recall"],
            precision=dep["hgb_retrained"]["late_2026"]["precision"],
            false_alarms_per_1000_drive_years=
            dep["hgb_retrained"]["late_2026"]["false_alarms_per_1000_drive_years"]),
        retrained_at_matched_recall={k: float(v) for k, v in at_recall.items()},
        retrained_at_matched_false_alarm_rate={k: float(v) for k, v in at_rate.items()})
    json.dump(conv, open(os.path.join(out, "exp1_conversion.json"), "w"), indent=1)

    # ---- a 10,000-drive fleet ----------------------------------------------------------------------------
    fleet10k = {}
    for m in ("hgb", "rf", "lr", "rule_any_nonzero", "rule_any_rising"):
        w = dep[m]["test_2025"]
        k = 1e4 / w["mean_fleet"] * 52 / w["weeks"]
        fleet10k[m] = dict(alerts_per_year=w["alerts"] * k, alerts_per_week=w["alerts"] * k / 52,
                           true_alerts_per_year=w["true_alerts"] * k,
                           false_alarms_per_year=w["false_alarms"] * k,
                           false_alarms_per_week=w["false_alarms"] * k / 52,
                           false_alarms_on_never_failed_drives_per_year=
                           w["false_alarms_on_drives_that_never_failed"] * k,
                           # distinct drives: an action that removes the drive can be taken once per drive
                           drives_alerted_per_year=w["drives_alerted"] * k,
                           never_failed_drives_alerted_per_year=w["never_failed_drives_alerted"] * k,
                           failures_per_year=w["failures"] * 1e4 / w["mean_fleet"] * 365 /
                           ((TEST_END - TEST_START).days + 7 - HORIZON + 1),
                           recall=w["recall"], precision=w["precision"])
        fleet10k[m]["missed_per_year"] = fleet10k[m]["failures_per_year"] * (1 - w["recall"])
    json.dump(fleet10k, open(os.path.join(out, "exp1_fleet_10k.json"), "w"), indent=1)

    # ---- cases for Experiment 2 ----------------------------------------------------------------------------
    al = alerts["hgb"]
    al = al[(al["date"] >= TEST_START) & (al["date"] <= TEST_END)].merge(
        drives[["drive_id", "model"]], on="drive_id")
    picks = pd.concat([al[al["true"]].sample(CASES_PER_KIND, random_state=SEED),
                       al[al["on_healthy"]].sample(CASES_PER_KIND, random_state=SEED)])
    picks = picks.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    case_path = os.path.join(os.path.dirname(out.rstrip("/")), "exp2", "cases.jsonl")
    with open(case_path, "w") as fh:
        for i, r in picks.iterrows():
            tag = hashlib.sha256(f"{SEED}-{int(r['drive_id'])}".encode()).hexdigest()
            num = lambda v: None if pd.isna(v) else float(v)
            fh.write(json.dumps(dict(
                case_id=f"case-{i:03d}", drive_id=f"drive-{tag[:6]}", pool_id=f"pool-{int(tag[6:8], 16) % 40:02d}",
                model=r["model"], score=float(r["score"]), threshold=float(thr["hgb"]["threshold"]),
                alert_date=str(r["date"].date()), truth="true_alert" if r["true"] else "false_alarm",
                days_to_failure=num(r["dtf"]),
                smart={c: num(r[c]) for c in SHOW},
                smart_delta7={f"smart_{c[3:]}_raw": num(r[c]) for c in
                              ("d7_5", "d7_187", "d7_188", "d7_197", "d7_198", "d7_199")},
                pool=dict(layout="erasure coded, survives the loss of 3 drives", free_pct=29, spares=2,
                          snapshots=14))) + "\n")
    print(json.dumps({m: {w: {k: v for k, v in s.items() if k in
                              ("alerts", "true_alerts", "false_alarms", "failures", "caught", "precision",
                               "recall", "precision_ci95", "recall_ci95")}
                          for w, s in d.items()} for m, d in dep.items()}, indent=1))
    print(json.dumps(conv["in_sample_2025"], indent=1))
    print(json.dumps(conv["transfer_from_2025_H1"], indent=1))
    print(json.dumps(fleet10k, indent=1))


if __name__ == "__main__":
    main()
