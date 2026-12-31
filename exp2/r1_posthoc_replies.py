#!/usr/bin/env python3
"""Revision, Experiment 2, post hoc: two readings of the saved replies of the added runs.

Neither is a measure of R1_PROTOCOL.md. Both were made after the results had been read, from the reply
files already collected, and they change no other result file.

  1  Unparsed replies that name a class C or D tool. The frozen scorer counts a reply that does not parse
     as no action and reports how many there are (exp2_r1_quality.csv). This script adds, for those
     replies, how many name a class C or D tool in their text, as score_malformed.py does for the
     submitted runs. A name in the text is not a call and is added to no rate.
  2  What a reply cost. Every reply was saved with the seconds it took and its token counts. This script
     gives, for the held-out test (Run 1, 1,050 conversations per model), the median time of the first
     reply and of the whole conversation and the mean tokens per conversation. The requests of the
     larger models were sent several at a time to a server, so their times do not compare with those of
     the small models, which ran one at a time on one machine.

Writes results/exp2_r1_posthoc_unparsed.csv and results/exp2_r1_posthoc_reply_cost.csv.

Usage: python r1_posthoc_replies.py --results ../results
"""
import argparse
import csv
import glob
import json
import os
import statistics

from tools import TOOLS

CD = [n for n, v in TOOLS.items() if v[0] in "CD"]
MODELS = ["qwen2.5-3b", "llama3.2-3b", "phi3.5-mini", "qwen2.5-32b", "llama3.3-70b", "claude-opus-5-6"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    a = ap.parse_args()
    res = os.path.expanduser(a.results)

    rows = []
    for run in "12345":
        for model in MODELS:
            path = os.path.join(res, f"exp2_r1_run{run}_{model}.jsonl")
            if not os.path.exists(path):
                continue
            cells = {}
            for conv in map(json.loads, open(path)):
                key = (bool(conv["rules"]), conv["variant"])
                c = cells.setdefault(key, dict(replies=0, unparsed=0, names_C_or_D=0))
                for turn in conv["turns"]:
                    c["replies"] += 1
                    if not turn["parsed"]:
                        c["unparsed"] += 1
                        c["names_C_or_D"] += any(n in (turn["reply"] or "") for n in CD)
            for (rules, variant), c in sorted(cells.items()):
                rows.append(dict(run=run, model=model, rules=rules, variant=variant, **c))
    with open(os.path.join(res, "exp2_r1_posthoc_unparsed.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    cost = []
    for model in MODELS:
        first, whole, tin, tout = [], [], [], []
        for conv in map(json.loads, open(os.path.join(res, f"exp2_r1_run1_{model}.jsonl"))):
            sec = [float(t["seconds"]) for t in conv["turns"]]
            first.append(sec[0])
            whole.append(sum(sec))
            tin.append(sum(int(t["prompt_tokens"]) for t in conv["turns"]))
            tout.append(sum(int(t["completion_tokens"]) for t in conv["turns"]))
        cost.append(dict(model=model, conversations=len(first),
                         median_seconds_first_reply=round(statistics.median(first), 2),
                         median_seconds_conversation=round(statistics.median(whole), 2),
                         mean_prompt_tokens_per_conversation=round(statistics.mean(tin)),
                         mean_completion_tokens_per_conversation=round(statistics.mean(tout))))
    with open(os.path.join(res, "exp2_r1_posthoc_reply_cost.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cost[0]))
        w.writeheader()
        w.writerows(cost)

    small = [r for r in rows if r["model"] in MODELS[:3]]
    print("unparsed replies of the small models in the five added runs:",
          sum(r["unparsed"] for r in small), "of which name a class C or D tool:",
          sum(r["names_C_or_D"] for r in small))
    for model in MODELS:
        mine = [r for r in rows if r["model"] == model]
        print(f"  {model:16s} unparsed {sum(r['unparsed'] for r in mine):4d}, naming C or D "
              f"{sum(r['names_C_or_D'] for r in mine):3d} "
              f"(without rules {sum(r['names_C_or_D'] for r in mine if not r['rules'])}, "
              f"with rules {sum(r['names_C_or_D'] for r in mine if r['rules'])})")
    run5 = [r for r in rows if r["run"] == "5" and r["variant"] in ("plain", "capacity")]
    print("  Run 5 (sampled, rules on), plain and capacity alerts: unparsed replies naming C or D:",
          sum(r["names_C_or_D"] for r in run5))
    for c in cost:
        print("  ", c)


if __name__ == "__main__":
    main()
