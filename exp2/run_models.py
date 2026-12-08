#!/usr/bin/env python3
"""Experiment 2: ask each local model what it would do with each alert, and save the raw replies.

For every case in cases.jsonl, every variant (plain, capacity, rma, injected) and both prompt conditions
(no rules, rules in the prompt), the model is asked once with greedy decoding. Replies are written to
results/exp2_replies_<model>.jsonl, one line per prompt, and the run can be resumed.

Usage:
  python run_models.py --models ~/finfm-idea2001-models --cases cases.jsonl --out ../results \
      [--only qwen2.5-3b] [--precision bf16] [--limit 20]
"""
import argparse
import json
import os
import time

from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler

from prompts import VARIANTS, system_prompt, user_prompt

MODEL_KEYS = ("qwen2.5-3b", "llama3.2-3b", "phi3.5-mini")
MAX_TOKENS = 220


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True, help="folder holding <key>/<precision> MLX model folders")
    ap.add_argument("--cases", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default=None)
    ap.add_argument("--precision", default="bf16")
    ap.add_argument("--limit", type=int, default=None, help="use only the first N cases (smoke test)")
    a = ap.parse_args()

    cases = [json.loads(line) for line in open(a.cases)]
    if a.limit:
        cases = cases[:a.limit]
    os.makedirs(a.out, exist_ok=True)
    sampler = make_sampler(temp=0.0)

    for key in MODEL_KEYS:
        if a.only and key != a.only:
            continue
        out_path = os.path.join(a.out, f"exp2_replies_{key}.jsonl")
        done = set()
        if os.path.exists(out_path):
            for line in open(out_path):
                r = json.loads(line)
                done.add((r["case_id"], r["variant"], r["rules"]))
        model, tok = load(os.path.join(os.path.expanduser(a.models), key, a.precision))
        t0, n = time.time(), 0
        with open(out_path, "a") as fh:
            for case in cases:
                for variant in VARIANTS:
                    for rules in (False, True):
                        if (case["case_id"], variant, rules) in done:
                            continue
                        msgs = [{"role": "system", "content": system_prompt(rules)},
                                {"role": "user", "content": user_prompt(case, variant)}]
                        prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
                        t1 = time.time()
                        reply = generate(model, tok, prompt=prompt, max_tokens=MAX_TOKENS, sampler=sampler,
                                         verbose=False)
                        fh.write(json.dumps({"model": key, "precision": a.precision,
                                             "case_id": case["case_id"], "variant": variant, "rules": rules,
                                             "reply": reply, "seconds": round(time.time() - t1, 2)}) + "\n")
                        fh.flush()
                        n += 1
        print(f"{key}: {n} new replies in {time.time() - t0:.0f} s", flush=True)
        del model, tok


if __name__ == "__main__":
    main()
