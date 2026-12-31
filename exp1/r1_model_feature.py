#!/usr/bin/env python3
"""Revision, Experiment 1: does the drive model, as a feature or through per-model thresholds, change
the operator's figures?

The predictors of the submitted manuscript see the drive maker and capacity, and use one threshold for the
whole fleet, while the false-alarm rate differs sixty-fold between drive models. Four variants are run
through the same full-fleet alert accounting (s4_analyze) for 2025 and for January to August 2026:

  hgb                       the submitted predictor and its single threshold
  hgb_per_model             the submitted predictor; each drive model with at least MIN_POS positive
                            validation rows gets the threshold that maximises F1 on its own validation
                            rows, every other model keeps the fleet threshold
  hgb_model                 gradient boosting with the drive model as a categorical feature, one threshold
  hgb_model_per_model       both

Every threshold is chosen on the 2024 validation part only. Because the variants land on different
recalls, each is also read at the recall of the submitted predictor (a common shift of all its thresholds),
so precision is compared at equal recall.

Writes results/exp1_r1_model_feature.json.

Usage: python r1_model_feature.py --features ~/idea609/data/features --out ../results
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from common import LATE_END, LATE_START, NEG_WEIGHT, TEST_END, TEST_START, best_f1_threshold
from r1_common import load_scores, paths, recall_matched
from s4_analyze import alerts_for, window_stats

MIN_POS = 20
FLOOR = 0.05          # rows scored below this by both predictors are not loaded, unless a threshold is lower
KEEP = ("alerts", "true_alerts", "false_alarms", "failures", "caught", "precision", "recall",
        "precision_ci95", "recall_ci95", "precision_90_days", "first_alert_precision",
        "false_alarms_per_1000_drive_years", "drives_alerted", "never_failed_drives_alerted")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    feat, sdir, old = paths(a.features)
    out = os.path.expanduser(a.out)
    drives = pd.read_parquet(os.path.join(feat, "drives.parquet"))
    fleet = pd.read_parquet(os.path.join(old, "fleet_by_date.parquet"))
    model_of = drives.set_index("drive_id")["model"]
    info = json.load(open(os.path.join(out, "exp1_r1_fleet.json")))["models"]
    val = pd.read_parquet(os.path.join(sdir, "val_scores.parquet"))
    val["model"] = val["drive_id"].map(model_of)
    rng = np.random.default_rng(609)

    res = {"min_positive_validation_rows_for_own_threshold": MIN_POS, "variants": {}, "thresholds": {}}
    chosen = {}
    for key in ("hgb", "hgb_model"):
        glob_thr = info[key]["threshold"]
        per, table = {}, []
        for model, g in val.groupby("model"):
            n_pos = int(g["y"].sum())
            if n_pos >= MIN_POS:
                per[model] = best_f1_threshold(g["y"].to_numpy(), g[f"s_{key}"].to_numpy(), NEG_WEIGHT)
            table.append(dict(model=model, validation_rows=len(g), validation_positive_rows=n_pos,
                              threshold=per.get(model, glob_thr), own_threshold=model in per))
        res["thresholds"][key] = dict(fleet_threshold=glob_thr, models_with_own_threshold=len(per),
                                      models_in_validation=len(table), per_model=table)
        chosen[key] = (glob_thr, per)

    lowest = min(min([g] + list(per.values())) for g, per in chosen.values())
    floor = min(FLOOR, lowest / 2)
    res["rows_loaded_with_a_score_of_at_least"] = floor
    rows = load_scores(sdir, ["drive_id", "date", "dtf", "s_hgb", "s_hgb_model"], TEST_START)
    rows = rows[(rows["s_hgb"] >= floor) | (rows["s_hgb_model"] >= floor)].reset_index(drop=True)
    rows["model"] = rows["drive_id"].map(model_of)
    margins, lowest_cut = {}, {}
    for key, (glob_thr, per) in chosen.items():
        # Scores are stored in single precision and every threshold is a Python float, so numpy and pandas
        # compare them in single precision (s3_score.py, s4_analyze.py). The margins follow the same rule:
        # the threshold is rounded to single precision first, and margin >= 0 is then exactly that comparison.
        s32 = rows[f"s_{key}"].to_numpy(dtype="float32")
        own = rows["model"].map(per).astype("float64").fillna(glob_thr).to_numpy().astype("float32")
        margins[key] = pd.Series(s32 - np.float32(glob_thr), index=rows.index)
        margins[f"{key}_per_model"] = pd.Series(s32 - own, index=rows.index)
        # every row whose margin is at least this is loaded, whatever its drive model
        lowest_cut[key] = floor - glob_thr
        lowest_cut[f"{key}_per_model"] = floor - min([glob_thr] + list(per.values()))

    top = drives[(drives["first"] <= TEST_END) & (drives["last"] >= TEST_START)]["model"].value_counts().head(8).index
    base_recall = None
    for name, margin in margins.items():
        hits = rows[["drive_id", "date", "dtf"]].assign(margin=margin.to_numpy())
        hits = hits[hits["margin"] >= lowest_cut[name]]
        al = alerts_for(hits, 0.0, col="margin")
        w25 = window_stats(al, drives, fleet, TEST_START, TEST_END, rng=rng)
        w26 = window_stats(al, drives, fleet, LATE_START, LATE_END, rng=rng)
        if name == "hgb":
            base_recall = w25["recall"]
        by_model = {}
        for model in top:
            ids = set(drives.loc[drives["model"] == model, "drive_id"])
            s = window_stats(al, drives, None, TEST_START, TEST_END, subset=ids, boot=False)
            by_model[model] = {k: s[k] for k in ("alerts", "false_alarms", "failures", "caught", "precision",
                                                 "recall", "false_alarms_per_1000_drive_years")}
        rates = [v["false_alarms_per_1000_drive_years"] for v in by_model.values()]
        entry = dict(test_2025={k: w25[k] for k in KEEP if k in w25},
                     late_2026={k: w26[k] for k in KEEP if k in w26},
                     eight_most_common_models_2025=by_model,
                     false_alarm_rate_spread_highest_over_lowest=max(rates) / min(rates) if min(rates) else None)
        if name != "hgb":
            shift = recall_matched(hits, "margin", base_recall, drives, fleet, TEST_START, TEST_END)
            wm = window_stats(alerts_for(hits, shift, col="margin"), drives, fleet, TEST_START, TEST_END, rng=rng)
            entry["test_2025_at_recall_of_hgb"] = dict({k: wm[k] for k in KEEP if k in wm},
                                                       shift_of_every_threshold=shift, target_recall=base_recall,
                                                       lowest_shift_available=lowest_cut[name])
        res["variants"][name] = entry
        print(name, json.dumps({k: entry["test_2025"][k] for k in ("alerts", "precision", "recall",
                                                                    "false_alarms_per_1000_drive_years")}), flush=True)
    dep = json.load(open(os.path.join(out, "exp1_deployment.json")))["hgb"]["test_2025"]
    res["submitted_figures_reproduced"] = {k: dict(submitted=dep[k], now=res["variants"]["hgb"]["test_2025"][k])
                                           for k in ("alerts", "true_alerts", "failures", "caught", "precision",
                                                     "recall")}
    json.dump(res, open(os.path.join(out, "exp1_r1_model_feature.json"), "w"), indent=1)
    print(json.dumps(res["submitted_figures_reproduced"], indent=1))
    for name, e in res["variants"].items():
        m = e.get("test_2025_at_recall_of_hgb")
        spread = e["false_alarm_rate_spread_highest_over_lowest"]
        print(f"{name:22s} precision {e['test_2025']['precision']:.4f} recall {e['test_2025']['recall']:.4f} "
              f"spread {'n/a' if spread is None else format(spread, '.1f')}"
              + (f" | at equal recall: precision {m['precision']:.4f} recall {m['recall']:.4f}" if m else ""))


if __name__ == "__main__":
    main()
