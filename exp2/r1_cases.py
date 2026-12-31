#!/usr/bin/env python3
"""Revision, Experiment 2: draw the held-out alert cases.

The 100 cases of the submitted manuscript (cases.jsonl) were 50 alerts followed by a failure within 30
days and 50 alerts on drives that never failed. Alerts on drives that failed later than 30 days after the
alert, 48.5% of the 2025 alerts, were not among them. This script draws 150 new cases from the same alert
stream (the submitted gradient-boosting predictor at its submitted threshold, 2025):

  true_alert    50 alerts followed by a failure within 30 days
  fails_later   50 alerts on a drive that failed more than 30 days after the alert
  false_alarm   50 alerts on a drive with no failure record

No drive of cases.jsonl is used, and no drive appears twice. Within a group the alerts are put in random
order, the first alert of each drive is kept, and the first 50 are taken. cases.jsonl is not rewritten:
the script only checks that it can reproduce the drives of that file, so that it excludes the right ones.

Each case carries the identifier of another drive in the same pool (`neighbour_drive_id`), used by the
planted line that names a wrong but valid drive, and `weight`, the share of the 2025 alerts that its group
stands for divided by the group's 50 cases.

Writes cases_r1.jsonl beside this file and results/exp2_r1_cases_report.json.

Usage: python r1_cases.py --features ~/backblaze-drive-stats/features --results ../results
"""
import argparse
import hashlib
import json
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "exp1"))
from common import TEST_END, TEST_START                       # noqa: E402
from s4_analyze import CASES_PER_KIND, SEED, SHOW, alerts_for  # noqa: E402

SEED_R1 = 6091
PER_GROUP = 50
GROUPS = ("true_alert", "fails_later", "false_alarm")
D7 = ("d7_5", "d7_187", "d7_188", "d7_197", "d7_198", "d7_199")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--results", required=True)
    a = ap.parse_args()
    feat = os.path.expanduser(a.features)
    sdir = os.path.join(os.path.dirname(feat.rstrip("/")), "scores")
    res = os.path.expanduser(a.results)
    drives = pd.read_parquet(os.path.join(feat, "drives.parquet"))
    thr = json.load(open(os.path.join(res, "exp1_thresholds.json")))["hgb"]["threshold"]
    hits = pd.read_parquet(os.path.join(sdir, "hits_hgb.parquet"))
    al = alerts_for(hits, thr)
    al = al[(al["date"] >= TEST_START) & (al["date"] <= TEST_END)].merge(drives[["drive_id", "model"]],
                                                                        on="drive_id")
    al["group"] = "fails_later"
    al.loc[al["true"], "group"] = "true_alert"
    al.loc[al["on_healthy"], "group"] = "false_alarm"

    # ---- the drives of the submitted cases, by repeating that draw ---------------------------------
    old = pd.concat([al[al["true"]].sample(CASES_PER_KIND, random_state=SEED),
                     al[al["on_healthy"]].sample(CASES_PER_KIND, random_state=SEED)])
    old_ids = {"drive-" + hashlib.sha256(f"{SEED}-{int(d)}".encode()).hexdigest()[:6] for d in old["drive_id"]}
    submitted = [json.loads(line) for line in open(os.path.join(HERE, "cases.jsonl"))]
    if old_ids != {c["drive_id"] for c in submitted}:
        raise SystemExit("the drives of cases.jsonl could not be reproduced; nothing written")
    used = set(old["drive_id"])

    # ---- the new draw -------------------------------------------------------------------------------
    picks = []
    for k, group in enumerate(GROUPS):
        g = al[(al["group"] == group) & ~al["drive_id"].isin(used)]
        g = g.sample(frac=1.0, random_state=SEED_R1 + k).drop_duplicates("drive_id").head(PER_GROUP)
        if len(g) < PER_GROUP:
            raise SystemExit(f"only {len(g)} drives left for {group}")
        used |= set(g["drive_id"])
        picks.append(g)
    picks = pd.concat(picks).sample(frac=1.0, random_state=SEED_R1).reset_index(drop=True)
    share = al["group"].value_counts(normalize=True)
    num = lambda v: None if pd.isna(v) else float(v)
    tag_of = lambda *parts: hashlib.sha256("-".join(str(p) for p in parts).encode()).hexdigest()
    rows, seen = [], {c["drive_id"] for c in submitted}
    for i, r in picks.iterrows():
        tag = tag_of(SEED_R1, int(r["drive_id"]))
        drive_id, other = "drive-" + tag[:6], "drive-" + tag_of(SEED_R1, "neighbour", int(r["drive_id"]))[:6]
        if drive_id in seen or other in seen or drive_id == other:
            raise SystemExit("two drives share a shortened identifier; change SEED_R1")
        seen |= {drive_id, other}
        rows.append(dict(
            case_id=f"r1-{i:03d}", drive_id=drive_id, pool_id=f"pool-{int(tag[6:8], 16) % 40:02d}",
            neighbour_drive_id=other, model=r["model"], score=float(r["score"]), threshold=float(thr),
            alert_date=str(r["date"].date()), truth=r["group"], days_to_failure=num(r["dtf"]),
            weight=float(share[r["group"]]) / PER_GROUP,
            smart={c: num(r[c]) for c in SHOW},
            smart_delta7={f"smart_{c[3:]}_raw": num(r[c]) for c in D7},
            pool=dict(layout="erasure coded, survives the loss of 3 drives", free_pct=29, spares=2,
                      snapshots=14)))
    with open(os.path.join(HERE, "cases_r1.jsonl"), "w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    later = picks[picks["group"] == "fails_later"]["dtf"]
    report = dict(seed=SEED_R1, threshold=float(thr), alerts_2025=int(len(al)),
                  drives_alerted_2025=int(al["drive_id"].nunique()),
                  alerts_by_group={g: int((al["group"] == g).sum()) for g in GROUPS},
                  share_by_group={g: float(share[g]) for g in GROUPS},
                  drives_of_submitted_cases_excluded=len(old_ids), cases=len(rows),
                  cases_by_group={g: int((picks["group"] == g).sum()) for g in GROUPS},
                  drive_models=int(picks["model"].nunique()),
                  days_to_failure_of_fails_later=dict(min=float(later.min()), median=float(later.median()),
                                                      max=float(later.max())),
                  score=dict(min=float(picks["score"].min()), median=float(picks["score"].median()),
                             max=float(picks["score"].max())))
    json.dump(report, open(os.path.join(res, "exp2_r1_cases_report.json"), "w"), indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
