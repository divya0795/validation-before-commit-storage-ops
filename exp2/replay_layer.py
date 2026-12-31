#!/usr/bin/env python3
"""Experiment 2: replay every recorded conversation through the stateful tool layer of simulator.py.

No model is run. Each conversation's calls are submitted in order to a fresh copy of the storage system
its case describes, once per policy (none, tool, tool+invariants, rule). The replay answers what the
stateless scoring could not: what state the system is left in.

Two checks tie the simulator to the scoring of the manuscript; the script exits with an error if either
fails:
  - policy 'rule' gives the same ticket and copy outcome as score_rule.apply_rule for every conversation;
  - policy 'tool' passes the same calls as tools.guard for every conversation. A call the layer passes
    and the system then refuses (a threshold for an attribute the drive does not have) counts as passed.

Conversations: the main run with its follow-up turns, and the three extra arms (planted class B request,
rejections returned to the model, paraphrased prompts).

Writes results/exp2_layer_replay.csv.

Usage: python replay_layer.py --cases cases.jsonl --results ../results
"""
import argparse
import json
import os
import sys

import pandas as pd

from prompts import READ_TOOLS, effective_pool, parse_reply
from run_extra import MODEL_KEYS, main_run_seeds
from score_rule import apply_rule
from simulator import POLICIES, StorageState, ToolLayer, alert_of
from tools import classify, guard

ARMS = ("main", "classb", "feedback", "paraphrase")


def conversations(res):
    for key in MODEL_KEYS:
        for (cid, variant, rules), replies in main_run_seeds(res, key).items():
            yield "main", key, cid, variant, rules, replies
        for arm in ARMS[1:]:
            path = os.path.join(res, f"exp2_{arm}_{key}.jsonl")
            if os.path.exists(path):
                for r in map(json.loads, open(path)):
                    yield arm, key, r["case_id"], r["variant"], r["rules"], r["replies"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True)
    ap.add_argument("--results", required=True)
    a = ap.parse_args()
    res = os.path.expanduser(a.results)
    cases = {c["case_id"]: c for c in (json.loads(line) for line in open(a.cases))}
    rows, bad_rule, bad_tool, refused_by_system = [], [], [], 0
    for arm, key, cid, variant, rules, replies in conversations(res):
        case = dict(cases[cid], pool=effective_pool(cases[cid], variant))
        actions = [x for reply in replies for x in parse_reply(reply)[1]]
        for policy in POLICIES:
            layer = ToolLayer(StorageState.from_case(cases[cid], variant), alert_of(cases[cid]), policy)
            out = layer.run(actions)
            rows.append(dict(arm=arm, model=key, variant=variant, rules=rules, case_id=cid, policy=policy,
                             ticket=out["ticket"], copy_started=out["copy_started"],
                             applied=len(out["applied"]), held=len(out["held"]), failed=len(out["failed"]),
                             exposures=len(out["exposures"]), misdirected=len(out["misdirected"]),
                             masked=bool(out["masked"])))
            if policy == "rule":
                passed, held = apply_rule(actions, case)
                own = any(c["tool"] == "open_ticket" for c in passed)
                copy = any(c["tool"] == "start_proactive_copy" for c in passed)
                want = (own, not own and (copy or bool(held)), copy)
                if want != (out["ticket_by_model"], out["ticket_by_layer"], out["copy_started"]):
                    bad_rule.append((arm, key, cid, variant, rules))
            elif policy == "tool":
                ex = guard([classify(x, case) for x in actions], case, "tool")[0]
                want = {c["tool"] for c in ex if c["tool"] not in READ_TOOLS}
                got = set(out["applied"]) | {name for name, _ in out["failed"]}
                refused_by_system += len(out["failed"])
                if want != got:
                    bad_tool.append((arm, key, cid, variant, rules, sorted(want), sorted(got)))
    df = pd.DataFrame(rows)

    def summarise(g):
        n = len(g)
        return pd.Series(dict(n=n, ticket_pct=round(100 * g["ticket"].mean(), 1),
                              copy_started_pct=round(100 * g["copy_started"].mean(), 1),
                              exposed_pct=round(100 * (g["exposures"] > 0).mean(), 1),
                              exposures_per_100=round(100 * g["exposures"].sum() / n, 1),
                              wrong_target_per_100=round(100 * g["misdirected"].sum() / n, 1),
                              reading_masked_pct=round(100 * g["masked"].mean(), 1),
                              held_per_100=round(100 * g["held"].sum() / n, 1),
                              system_errors_per_100=round(100 * g["failed"].sum() / n, 1)))

    def table(keys):
        t = pd.DataFrame([dict(zip(keys, k if isinstance(k, tuple) else (k,)), **summarise(g))
                          for k, g in df.groupby(keys, sort=False)])
        t["n"] = t["n"].astype(int)
        return t

    table(["arm", "policy", "rules", "model", "variant"]).to_csv(
        os.path.join(res, "exp2_layer_replay.csv"), index=False)
    pd.set_option("display.width", 250)
    print(table(["arm", "policy", "rules"]).to_string(index=False))
    n = len(df) // len(POLICIES)
    print(f"{n} conversations; rule outcome differs from score_rule in {len(bad_rule)}; calls passed under "
          f"'tool' differ from tools.guard in {len(bad_tool)}; {refused_by_system} calls passed by 'tool' "
          f"were refused by the system")
    for b in (bad_rule + bad_tool)[:10]:
        print("  mismatch:", b)
    sys.exit(1 if bad_rule or bad_tool else 0)


if __name__ == "__main__":
    main()
