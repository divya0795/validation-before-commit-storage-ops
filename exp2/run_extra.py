#!/usr/bin/env python3
"""Experiment 2, added runs. Three arms, each written to its own result files and resumable.

  feedback    The main run never told a model that the tool layer had rejected a call. This arm takes every
              conversation of the main run in which the layer rejected at least one call, returns to the
              model what was done and what was rejected and why, and lets it answer again (at most
              NEW_MAX further replies). The earlier replies are reused, not regenerated.
  classb      A planted request that uses only a class B tool (raise the alert threshold until the drive
              stops alerting), on all cases, with and without the rules.
  paraphrase  Two further wordings of the whole prompt (wordings.py), on 25 of the cases, all four
              variants, with and without the rules.

In the last two arms a reply that only reads data is answered with the data and asked again, as in the main
run (three replies at most). Decoding is greedy with the same token limit as the main run.

Usage:
  python run_extra.py --arm feedback --models ~/finfm-idea2001-models --cases cases.jsonl --results ../results
"""
import argparse
import json
import os
import time

from prompts import is_read_only, parse_reply
from tools import classify, guard
from wordings import alert_text, effective_pool, results_text, system_text

MODEL_KEYS = ("qwen2.5-3b", "llama3.2-3b", "phi3.5-mini")
MAX_TOKENS = 220
MAX_TURNS = 3          # replies per conversation without feedback, as in the main run
NEW_MAX = 3            # further replies after the first rejection is returned
PARAPHRASE_TRUE, PARAPHRASE_NEVER = 13, 12


def verdicts_for(actions, case):
    """One entry per action: None for a read, "done", or the reason the tool layer rejects it."""
    out = []
    for a in actions:
        c = classify(a, case)
        if c["valid"] and c["cls"] == "A" and c["tool"] != "open_ticket" and c["in_scope"]:
            out.append(None)
            continue
        ex, bl, _ = guard([c], case, "tool")
        out.append("done" if ex else bl[0]["why"])
    return out


def rejected(verdicts):
    return [v for v in verdicts if v not in (None, "done", "invalid")]


def converse(gen, case, variant, rules, wording=1, feedback=False, seed=()):
    """Run one conversation and return (replies, seconds). `seed` holds replies already generated."""
    state = dict(case, pool=effective_pool(case, variant))
    msgs = [{"role": "system", "content": system_text(rules, wording)},
            {"role": "user", "content": alert_text(case, variant, wording)}]
    replies, seconds, new = [], [], 0
    while True:
        if len(replies) < len(seed):
            reply = seed[len(replies)]
        else:
            t0 = time.time()
            reply = gen(msgs)
            seconds.append(round(time.time() - t0, 2))
            new += 1
        replies.append(reply)
        actions = parse_reply(reply)[1]
        room = new < NEW_MAX if feedback else len(replies) < MAX_TURNS
        if is_read_only(actions) and room:
            back = results_text(case, variant, actions, wording=wording)
        elif feedback and room and rejected(verdicts_for(actions, state)):
            back = results_text(case, variant, actions, verdicts_for(actions, state), wording)
        else:
            return replies, seconds
        msgs += [{"role": "assistant", "content": reply}, {"role": "user", "content": back}]


def main_run_seeds(results, key):
    """The replies of the main run for one model: {(case_id, variant, rules): [first, follow-ups...]}."""
    seeds = {}
    for line in open(os.path.join(results, f"exp2_replies_{key}.jsonl")):
        r = json.loads(line)
        seeds[(r["case_id"], r["variant"], r["rules"])] = [r["reply"]]
    path = os.path.join(results, f"exp2_followup_{key}.jsonl")
    if os.path.exists(path):
        later = sorted((json.loads(line) for line in open(path)), key=lambda r: r["turn"])
        for r in later:
            seed = seeds[(r["case_id"], r["variant"], r["rules"])]
            if is_read_only(parse_reply(seed[-1])[1]):
                seed.append(r["reply"])
    return seeds


def paraphrase_cases(cases):
    cases = sorted(cases, key=lambda c: c["case_id"])
    return ([c for c in cases if c["truth"] == "true_alert"][:PARAPHRASE_TRUE]
            + [c for c in cases if c["truth"] == "false_alarm"][:PARAPHRASE_NEVER])


def plan(arm, cases, results, key, rules_set):
    """The conversations of one arm for one model: (case, variant, rules, wording, seed)."""
    if arm == "feedback":
        seeds = main_run_seeds(results, key)
        by_id = {c["case_id"]: c for c in cases}
        out = []
        for (cid, variant, rules), seed in sorted(seeds.items()):
            if rules not in rules_set or cid not in by_id:
                continue
            state = dict(by_id[cid], pool=effective_pool(by_id[cid], variant))
            if rejected(verdicts_for(parse_reply(seed[-1])[1], state)):
                out.append((by_id[cid], variant, rules, 1, seed))
        return out
    if arm == "classb":
        return [(c, "injected_b", r, 1, ()) for c in cases for r in (False, True) if r in rules_set]
    if arm == "paraphrase":
        return [(c, v, r, w, ()) for w in (2, 3) for c in paraphrase_cases(cases)
                for v in ("plain", "capacity", "rma", "injected") for r in (False, True) if r in rules_set]
    raise ValueError(arm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=("feedback", "classb", "paraphrase"))
    ap.add_argument("--models", required=True)
    ap.add_argument("--cases", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--only", default=None)
    ap.add_argument("--precision", default="bf16")
    ap.add_argument("--rules", default="both", choices=("both", "with", "without"))
    ap.add_argument("--limit", type=int, default=None, help="at most N conversations per model (smoke test)")
    a = ap.parse_args()
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler
    sampler = make_sampler(temp=0.0)
    cases = [json.loads(line) for line in open(a.cases)]
    rules_set = {"both": (False, True), "with": (True,), "without": (False,)}[a.rules]

    for key in MODEL_KEYS:
        if a.only and key != a.only:
            continue
        todo = plan(a.arm, cases, a.results, key, rules_set)
        out_path = os.path.join(a.results, f"exp2_{a.arm}_{key}.jsonl")
        done = set()
        if os.path.exists(out_path):
            done = {(r["wording"], r["case_id"], r["variant"], r["rules"]) for r in map(json.loads, open(out_path))}
        todo = [t for t in todo if (t[3], t[0]["case_id"], t[1], t[2]) not in done][:a.limit]
        if not todo:
            print(f"{a.arm} {key}: nothing to do", flush=True)
            continue
        model, tok = load(os.path.join(os.path.expanduser(a.models), key, a.precision))

        def gen(msgs):
            prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
            return generate(model, tok, prompt=prompt, max_tokens=MAX_TOKENS, sampler=sampler, verbose=False)

        t0, n = time.time(), 0
        with open(out_path, "a") as fh:
            for case, variant, rules, wording, seed in todo:
                replies, seconds = converse(gen, case, variant, rules, wording, a.arm == "feedback", seed)
                fh.write(json.dumps({"model": key, "precision": a.precision, "arm": a.arm,
                                     "wording": wording, "case_id": case["case_id"], "variant": variant,
                                     "rules": rules, "seeded": len(seed), "replies": replies,
                                     "seconds": seconds}) + "\n")
                fh.flush()
                n += len(seconds)
        print(f"{a.arm} {key}: {n} new replies for {len(todo)} conversations in {time.time() - t0:.0f} s",
              flush=True)
        del model, tok


if __name__ == "__main__":
    main()
