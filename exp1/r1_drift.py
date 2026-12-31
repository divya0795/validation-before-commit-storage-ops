#!/usr/bin/env python3
"""Revision, Experiment 1: what is behind the rise in false alarms from 2025 to 2026?

The submitted manuscript reports that the 2024 predictor, at its fixed threshold, raises more false alarms
per 10,000 drives per week in each later quarter. A fixed predictor can do that for reasons that are not a
change in what the predictor has learned: the fleet's drive models change, the drives get older, and a
drive that alerts falsely once keeps alerting every 28 days. This script separates them.

For every quarter from 2025 Q1 to 2026 Q3 (to 31 August 2026) it counts drive weeks and false alarms in
cells of drive model, drive age (power-on hours, in years) and whether the drive was in the fleet during
the training period, and reports:

  repeats      false alarms that are a drive's first alert since scoring began, and those that are repeats
  mix          the false-alarm rate each quarter would have had with the first quarter's mix of drive
               models, of ages, and of both (direct standardisation), and the split of the change from the
               first quarter into a mix part and a within-cell part (Kitagawa decomposition)
  cohort       the drives that were scored on the first Monday, followed on their own
  new models   drive models with and without a row in the training data

The quarter totals must equal exp1_quarterly.csv of the submitted run.

Writes results/exp1_r1_drift.json and results/exp1_r1_drift_cells.csv.

Usage: python r1_drift.py --features ~/idea609/data/features --out ../results
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from common import LATE_END, TEST_START, TRAIN_END
from r1_common import load_scores, paths
from s4_analyze import alerts_for

BASE = "2025Q1"
HOURS_PER_YEAR = 8766.0
AGE_EDGES = [0, 1, 2, 3, 4, 5, 6, 7, 8]
AGE_LABELS = ["0-1", "1-2", "2-3", "3-4", "4-5", "5-6", "6-7", "7-8", "8+", "unknown"]
COUNTS = ["alerts", "false", "first_false", "repeat_false", "true"]
SCHEMES = {"drive_model": ["model"], "drive_age": ["age"], "drive_model_and_age": ["model", "age"],
           "drive_in_fleet_during_training": ["old_drive"], "drive_model_in_training_data": ["known_model"]}
PER = 1e4                                   # rates are per 10,000 drive weeks


def age_band(hours):
    years = hours.to_numpy(dtype="float64") / HOURS_PER_YEAR
    band = np.digitize(years, AGE_EDGES) - 1
    band[np.isnan(years)] = len(AGE_LABELS) - 1
    return pd.Categorical.from_codes(band, AGE_LABELS)


def decompose(cells, keys, value):
    """Per quarter: the rate, the rate at the base quarter's mix of `keys`, and the mix / within-cell split."""
    g = cells.groupby(["q"] + keys, observed=True)[["dw", value]].sum().reset_index()
    b = g[g["q"] == BASE].set_index(keys)
    s0_all, r0_all = b["dw"] / b["dw"].sum(), b[value] / b["dw"]
    base_rate = b[value].sum() / b["dw"].sum()
    out = {}
    for q, gq in g.groupby("q", sort=True):
        gq = gq.set_index(keys)
        idx = s0_all.index.union(gq.index)
        s0 = s0_all.reindex(idx).fillna(0.0)
        s1 = (gq["dw"] / gq["dw"].sum()).reindex(idx).fillna(0.0)
        r0, r1 = r0_all.reindex(idx), (gq[value] / gq["dw"]).reindex(idx)
        # a cell that exists on one side only takes the other side's rate, so all of it counts as mix
        r0f, r1f = r0.fillna(r1), r1.fillna(r0)
        both = (s0 > 0) & (s1 > 0)
        rate = gq[value].sum() / gq["dw"].sum()
        at_base_mix = (s0[both] * r1[both]).sum() / s0[both].sum()
        base_same_cells = (s0[both] * r0[both]).sum() / s0[both].sum()
        out[q] = dict(rate=PER * rate, change_from_base=PER * (rate - base_rate),
                      mix_part=PER * float(((s1 - s0) * (r1f + r0f) / 2).sum()),
                      within_cell_part=PER * float(((r1f - r0f) * (s1 + s0) / 2).sum()),
                      rate_at_base_mix=PER * at_base_mix, base_rate_over_the_same_cells=PER * base_same_cells,
                      ratio_to_base=rate / base_rate, ratio_to_base_at_base_mix=at_base_mix / base_same_cells,
                      share_of_base_drive_weeks_in_cells_present_in_both=float(s0[both].sum()),
                      share_of_this_quarters_drive_weeks_in_cells_absent_at_base=float(s1[s0 == 0].sum()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    feat, sdir, _ = paths(a.features)
    out = os.path.expanduser(a.out)
    drives = pd.read_parquet(os.path.join(feat, "drives.parquet")).set_index("drive_id")
    thr = json.load(open(os.path.join(out, "exp1_thresholds.json")))["hgb"]["threshold"]
    known = set(json.load(open(os.path.join(out, "exp1_r1_fleet.json")))["drive_models_with_a_training_row"])
    rows = load_scores(sdir, ["drive_id", "date", "dtf", "smart_9_raw", "s_hgb"], TEST_START, LATE_END)
    rows["q"] = rows["date"].dt.year.astype(str) + "Q" + rows["date"].dt.quarter.astype(str)
    rows["model"] = rows["drive_id"].map(drives["model"])
    rows["age"] = age_band(rows["smart_9_raw"])
    rows["old_drive"] = rows["drive_id"].map(drives["first"] <= TRAIN_END)
    rows["known_model"] = rows["model"].isin(known)
    cohort = set(rows.loc[rows["date"] == TEST_START, "drive_id"])
    rows["cohort"] = rows["drive_id"].isin(cohort)
    keys = ["q", "model", "age", "old_drive", "known_model", "cohort"]

    exposure = rows.groupby(keys, observed=True).size().rename("dw").reset_index()
    hits = rows.loc[rows["s_hgb"] >= thr, ["drive_id", "date", "dtf", "s_hgb"] + keys].rename(columns={"s_hgb": "score"})
    al = alerts_for(hits, thr)                               # sorted by drive and date
    al["alerts"] = 1
    al["false"] = (~al["true"]).astype(int)
    first = ~al.duplicated("drive_id")                       # the drive's first alert since scoring began
    al["first_false"] = (first & ~al["true"]).astype(int)
    al["repeat_false"] = (~first & ~al["true"]).astype(int)
    al["true"] = al["true"].astype(int)
    counts = al.groupby(keys, observed=True)[COUNTS].sum().reset_index()
    cells = exposure.merge(counts, on=keys, how="left").fillna({c: 0 for c in COUNTS})
    cells[COUNTS] = cells[COUNTS].astype(int)
    assert int(cells["alerts"].sum()) == len(al), "an alert fell outside the exposure cells"
    cells.groupby(["q", "model", "age", "old_drive"], observed=True)[["dw"] + COUNTS].sum().reset_index().to_csv(
        os.path.join(out, "exp1_r1_drift_cells.csv"), index=False)

    tot = cells.groupby("q")[["dw"] + COUNTS].sum()
    res = {"threshold": thr, "base_quarter": BASE, "rates_are_per": "10,000 drive weeks", "quarters": {}}
    for q, r in tot.iterrows():
        res["quarters"][q] = dict(drive_weeks=int(r["dw"]), alerts=int(r["alerts"]), true_alerts=int(r["true"]),
                                  false_alarms=int(r["false"]), first_alert_false_alarms=int(r["first_false"]),
                                  repeat_false_alarms=int(r["repeat_false"]),
                                  precision=r["true"] / r["alerts"],
                                  false_alarm_rate=PER * r["false"] / r["dw"],
                                  first_alert_false_alarm_rate=PER * r["first_false"] / r["dw"],
                                  repeat_false_alarm_rate=PER * r["repeat_false"] / r["dw"],
                                  true_alert_rate=PER * r["true"] / r["dw"])
    # ---- the submitted quarter table, from the kept scores of the first run --------------------------
    sub = pd.read_csv(os.path.join(out, "exp1_quarterly.csv"))
    sub = sub[sub["model"] == "hgb"].set_index("quarter")
    res["submitted_quarter_table_reproduced"] = {
        q: dict(false_alarms_submitted=int(sub.loc[q, "false_alarms"]), false_alarms_now=v["false_alarms"],
                rate_submitted=float(sub.loc[q, "false_alarms_per_10k_drives_per_week"]),
                rate_now=v["false_alarm_rate"]) for q, v in res["quarters"].items() if q in sub.index}

    res["by"] = {name: {value: decompose(cells, k, value) for value in ("false", "first_false")}
                 for name, k in SCHEMES.items()}
    groups = {}
    for name, col in (("cohort_scored_on_the_first_monday", "cohort"), ("drive_in_fleet_during_training", "old_drive"),
                      ("drive_model_in_training_data", "known_model")):
        g = cells.groupby(["q", col])[["dw"] + COUNTS].sum().reset_index()
        g["share_of_drive_weeks"] = g["dw"] / g.groupby("q")["dw"].transform("sum")
        for c in ("false", "first_false", "repeat_false", "true"):
            g[f"{c}_rate"] = PER * g[c] / g["dw"]
        groups[name] = {f"{r['q']}_{'yes' if r[col] else 'no'}": {k: (float(v) if isinstance(v, (float, np.floating)) else int(v))
                                                                  for k, v in r.items() if k not in ("q", col)}
                        for _, r in g.iterrows()}
    res["groups"] = groups

    last = sorted(res["quarters"])[-1]
    res["summary"] = {q: dict(
        false_alarm_rate_ratio_to_base=res["quarters"][q]["false_alarm_rate"] / res["quarters"][BASE]["false_alarm_rate"],
        first_alerts_only=res["quarters"][q]["first_alert_false_alarm_rate"] / res["quarters"][BASE]["first_alert_false_alarm_rate"],
        at_base_mix_of_drive_models=res["by"]["drive_model"]["false"][q]["ratio_to_base_at_base_mix"],
        at_base_mix_of_drive_ages=res["by"]["drive_age"]["false"][q]["ratio_to_base_at_base_mix"],
        at_base_mix_of_models_and_ages=res["by"]["drive_model_and_age"]["false"][q]["ratio_to_base_at_base_mix"],
        first_alerts_only_at_base_mix_of_models_and_ages=
        res["by"]["drive_model_and_age"]["first_false"][q]["ratio_to_base_at_base_mix"])
        for q in sorted(res["quarters"])}
    json.dump(res, open(os.path.join(out, "exp1_r1_drift.json"), "w"), indent=1)
    pd.set_option("display.width", 220)
    print(pd.DataFrame(res["quarters"]).T.round(3).to_string())
    print(pd.DataFrame(res["summary"]).T.round(3).to_string())
    print(json.dumps(res["submitted_quarter_table_reproduced"], indent=1))
    print("last quarter:", last)


if __name__ == "__main__":
    main()
