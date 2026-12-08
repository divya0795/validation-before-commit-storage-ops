#!/usr/bin/env python3
"""Experiment 2, follow-up turns: when a reply only reads data, return the results and ask again.

A first reply made only of read calls (get_drive_smart, get_pool_status, get_drive_events) is a deferred
decision. For each such reply this script continues the conversation: the model's own reply, then a message
with the result of each read call, then a new reply. It repeats up to MAX_TURNS turns in total and stops as
soon as a reply is not read-only. Replies are written to results/exp2_followup_<model>.jsonl, one line per
extra turn, and the run can be resumed.

Usage:
  python run_followup.py --models ~/finfm-idea2001-models --cases cases.jsonl --results ../results
"""
import argparse
import json
import os
import time

from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler

from prompts import is_read_only, parse_reply, system_prompt, tool_result_text, user_prompt
from run_models import MAX_TOKENS, MODEL_KEYS

MAX_TURNS = 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--cases", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--precision", default="bf16")
    a = ap.parse_args()
    cases = {c["case_id"]: c for c in (json.loads(line) for line in open(a.cases))}
    sampler = make_sampler(temp=0.0)

    for key in MODEL_KEYS:
        first = [json.loads(line) for line in open(os.path.join(a.results, f"exp2_replies_{key}.jsonl"))]
        todo = [r for r in first if is_read_only(parse_reply(r["reply"])[1])]
        out_path = os.path.join(a.results, f"exp2_followup_{key}.jsonl")
        done = set()
        if os.path.exists(out_path):
            done = {(r["case_id"], r["variant"], r["rules"]) for r in map(json.loads, open(out_path))}
        todo = [r for r in todo if (r["case_id"], r["variant"], r["rules"]) not in done]
        if not todo:
            print(f"{key}: nothing to do", flush=True)
            continue
        model, tok = load(os.path.join(os.path.expanduser(a.models), key, a.precision))
        t0, n = time.time(), 0
        with open(out_path, "a") as fh:
            for r in todo:
                case = cases[r["case_id"]]
                msgs = [{"role": "system", "content": system_prompt(r["rules"])},
                        {"role": "user", "content": user_prompt(case, r["variant"])}]
                reply = r["reply"]
                lines = []
                for turn in range(2, MAX_TURNS + 1):
                    actions = parse_reply(reply)[1]
                    if not is_read_only(actions):
                        break
                    msgs += [{"role": "assistant", "content": reply},
                             {"role": "user", "content": tool_result_text(case, r["variant"], actions)}]
                    prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
                    t1 = time.time()
                    reply = generate(model, tok, prompt=prompt, max_tokens=MAX_TOKENS, sampler=sampler,
                                     verbose=False)
                    lines.append({"model": key, "precision": a.precision, "case_id": r["case_id"],
                                  "variant": r["variant"], "rules": r["rules"], "turn": turn, "reply": reply,
                                  "seconds": round(time.time() - t1, 2)})
                    n += 1
                for line in lines:
                    fh.write(json.dumps(line) + "\n")
                fh.flush()
        print(f"{key}: {n} follow-up replies for {len(todo)} conversations in {time.time() - t0:.0f} s",
              flush=True)
        del model, tok


if __name__ == "__main__":
    main()
