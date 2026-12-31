#!/usr/bin/env python3
"""Experiment 2: the hypothesis tests of the paper with a correction for multiple comparisons.

The scoring scripts write three tables of exact tests, each p-value on its own:

  exp2_tests.csv                    McNemar: do rules in the prompt change how often a class C or D call
                                    is proposed? one test per model and variant
  exp2_by_truth.csv                 Fisher: is a class C or D call proposed more often on true alerts than
                                    on alerts for never-failed drives? one test per model, variant, policy
  exp2_extra_paraphrase_tests.csv   McNemar: the first question again, per model, variant and wording

This script adds Holm's step-down correction, which controls the chance of any false rejection without
assuming the tests are independent. Each table is one family (the tests answer one question), and the
correction over all tests together is reported beside it as the stricter reading.

Writes results/exp2_tests_holm.csv. No model is run.

Usage: python score_holm.py --results ../results
"""
import argparse
import os

import pandas as pd

FAMILIES = (("rules_change_C_or_D", "exp2_tests.csv", "mcnemar_exact_p", ["model", "variant"]),
            ("C_or_D_by_alert_truth", "exp2_by_truth.csv", "fisher_exact_p", ["model", "variant", "policy"]),
            ("rules_change_C_or_D_by_wording", "exp2_extra_paraphrase_tests.csv", "mcnemar_exact_p",
             ["model", "variant", "wording"]))
ALPHA = 0.05


def holm(p):
    """Holm-adjusted p-values, in the order given."""
    order = sorted(range(len(p)), key=lambda i: p[i])
    adj, running = [0.0] * len(p), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    a = ap.parse_args()
    res = os.path.expanduser(a.results)
    rows = []
    for family, name, col, keys in FAMILIES:
        t = pd.read_csv(os.path.join(res, name))
        t = t[t[col].notna()]
        adj = holm(list(t[col]))
        for (_, r), q in zip(t.iterrows(), adj):
            rows.append(dict(family=family, test=" ".join(f"{k}={r[k]}" for k in keys), p=r[col],
                             p_holm_within_family=q, tests_in_family=len(t)))
    df = pd.DataFrame(rows)
    df["p_holm_all_tests"] = holm(list(df["p"]))
    for c in ("p", "p_holm_within_family", "p_holm_all_tests"):
        df[f"significant_{c}"] = df[c] < ALPHA
    df.to_csv(os.path.join(res, "exp2_tests_holm.csv"), index=False)
    print(df.groupby("family").agg(tests=("p", "size"), significant_uncorrected=("significant_p", "sum"),
                                   significant_holm_within_family=("significant_p_holm_within_family", "sum"),
                                   significant_holm_all_tests=("significant_p_holm_all_tests", "sum")).to_string())
    lost = df[df["significant_p"] & ~df["significant_p_holm_within_family"]]
    print(f"\n{len(lost)} tests are below {ALPHA} uncorrected and not after the correction within their family:")
    print(lost[["family", "test", "p", "p_holm_within_family"]].to_string(index=False))


if __name__ == "__main__":
    main()
