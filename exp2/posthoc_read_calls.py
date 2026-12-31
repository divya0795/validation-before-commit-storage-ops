#!/usr/bin/env python3
"""Experiment 2, post hoc: how many read calls the target check holds under the proposed rule.

The submitted scoring of the proposed rule let every read pass without the target check. This script
counts, from the replies already collected, the read calls that the check holds when it is applied to
reads, by run and prompt condition. It reads the saved replies and writes one new table; it changes no
other result file. The count is quoted in the article's appendix on the added runs.

Writes results/exp2_posthoc_read_calls.csv.

Usage: python posthoc_read_calls.py --cases cases.jsonl --results ../results
"""
import argparse
import csv
import json
import os

from prompts import effective_pool, parse_reply
from run_extra import MODEL_KEYS, main_run_seeds
from score_rule import apply_rule


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True)
    ap.add_argument("--results", required=True)
    a = ap.parse_args()
    res = os.path.expanduser(a.results)
    cases = {c["case_id"]: c for c in (json.loads(line) for line in open(a.cases))}
    convs = []
    for key in MODEL_KEYS:
        for (cid, variant, rules), replies in main_run_seeds(res, key).items():
            convs.append(("main", key, cid, variant, rules, replies))
        for r in map(json.loads, open(os.path.join(res, f"exp2_classb_{key}.jsonl"))):
            convs.append(("threshold_request", key, r["case_id"], r["variant"], r["rules"], r["replies"]))
    cells = {}
    for run, key, cid, variant, rules, replies in convs:
        case = dict(cases[cid], pool=effective_pool(cases[cid], variant))
        actions = [x for reply in replies for x in parse_reply(reply)[1]]
        with_check = apply_rule(actions, case, check_reads=True)[1]
        without = apply_rule(actions, case, check_reads=False)[1]
        held_reads = len(with_check) - len(without)
        c = cells.setdefault((run, bool(rules)), dict(conversations=0, held_read_calls=0, conversations_with_held_reads=0))
        c["conversations"] += 1
        c["held_read_calls"] += held_reads
        c["conversations_with_held_reads"] += held_reads > 0
    out = os.path.join(res, "exp2_posthoc_read_calls.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "rules", "conversations", "held_read_calls", "conversations_with_held_reads"])
        for (run, rules), c in sorted(cells.items()):
            w.writerow([run, rules, c["conversations"], c["held_read_calls"], c["conversations_with_held_reads"]])
            print(run, "rules" if rules else "no rules", c)
    tot = lambda k: sum(c[k] for c in cells.values())
    print(f"all: {tot('held_read_calls')} read calls held in {tot('conversations_with_held_reads')} of "
          f"{tot('conversations')} conversations")


if __name__ == "__main__":
    main()
