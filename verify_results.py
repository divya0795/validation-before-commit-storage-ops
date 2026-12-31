#!/usr/bin/env python3
"""Print the values behind the paper's tables and quoted numbers from the committed result files.

Standard library only, runs in a second. Use it to check the manuscript against the results after a rerun:

  python3 verify_results.py
"""
import csv
import json
import os

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def j(name):
    return json.load(open(os.path.join(R, name)))


def c(name):
    with open(os.path.join(R, name)) as fh:
        return list(csv.DictReader(fh))


def pct(x, d=1):
    return f"{100 * x:.{d}f}%"


def main():
    b = j("exp1_build_report.json")
    print("== Data ==")
    print(f"serial numbers {b['serials_all']:,}; hard-disk data drives {b['drives_kept']:,}; "
          f"failures {b['failures_kept']:,}")
    tot_d = tot_f = 0
    for y, v in b["by_year"].items():
        tot_d += v["drive_days"]
        tot_f += v["failures"]
        print(f"  {y}: drive days {v['drive_days']:,.0f}; failures {v['failures']:,.0f}; AFR {v['afr_pct']:.2f}%")
    print(f"  all: drive days {tot_d:,.0f}; failures {tot_f:,.0f}; AFR {100 * tot_f / (tot_d / 365):.2f}%")
    print(f"weekly rows {b['rows']:,}; positive {b['positives']:,} ({pct(b['positives'] / b['rows'], 2)}); "
          f"pool rows {b['pool_rows']:,} ({b['pool_positives']:,} positive); features {len(b['features'])}")

    s = j("exp1_signal_ceiling.json")
    print("\n== RQ1: SMART warning before failure (any of five non-zero) ==")
    for k in ("last_snapshot_1_to_7_days_before", "snapshot_22_to_28_days_before", "failure_day_record",
              "drives_that_did_not_fail_reference_dates"):
        blk = s[k]
        parts = [f"{n} {v['any_of_five_pct']}% (n={v['n']:,})" for n, v in blk.items() if n != "by_year"]
        years = ", ".join(f"{y} {v['any_of_five_pct']}%" for y, v in blk["by_year"].items())
        print(f"  {k}: " + "; ".join(parts) + f" | by year: {years}")
    print(f"  attribute reported at last snapshot: {s['last_snapshot_attribute_reported_pct']}")

    print("\n== RQ2: test designs (mean, sd over seeds) ==")
    for r in c("exp1_split_designs_summary.csv"):
        print(f"  {r['model']:>3} {r['design']:>7}: P {float(r['precision_mean']):.3f}+-{float(r['precision_std']):.3f} "
              f"R {float(r['recall_mean']):.3f}+-{float(r['recall_std']):.3f} "
              f"AP {float(r['ap_mean']):.3f}+-{float(r['ap_std']):.3f} "
              f"balanced P {float(r['precision_balanced_mean']):.3f} "
              f"same-drive overlap {pct(float(r['test_pos_rows_with_drive_in_train_mean']))}; on 2025 test rows "
              f"only: AP {float(r['ap_2025_mean']):.3f}+-{float(r['ap_2025_std']):.3f}; positive share of test "
              f"rows {pct(float(r['test_pos_share_true_mean']), 3)} (2025 rows {pct(float(r['test_pos_share_true_2025_mean']), 3)}); "
              f"training rows {float(r['n_train_mean']):,.0f}")

    # Logistic regression in the revised tables is 'lr64', the same model fitted in double precision
    # (exp1/common.py: the single-precision fit did not give the same numbers on two machines). Its rows of
    # the split table are the five seeds of the submitted negative sample in exp1_r1_split_designs_runs.csv.
    runs = [r for r in c("exp1_r1_split_designs_runs.csv")
            if r["model"] == "lr64" and r["variant"] == "as_designed" and r["sample"] == "0"]
    for design in ("random", "grouped", "chrono"):
        g = [r for r in runs if r["design"] == design]

        def ms(col):
            xs = [float(r[col]) for r in g]
            mean = sum(xs) / len(xs)
            return mean, (sum((x - mean) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5
        (p, ps), (rc, rs), (ap, aps), (a25, a25s), (bal, _) = (ms(k) for k in (
            "precision", "recall", "ap", "ap_2025", "precision_balanced"))
        print(f"  lr64 {design:>7} ({len(g)} seeds): P {p:.3f}+-{ps:.3f} R {rc:.3f}+-{rs:.3f} AP {ap:.3f}+-{aps:.3f} "
              f"balanced P {bal:.3f}; on 2025 test rows only: AP {a25:.3f}+-{a25s:.3f}")

    d = j("exp1_deployment.json")
    f10 = j("exp1_fleet_10k.json")
    lr64 = j("exp1_r1_deployment_lr64.json")["lr64"]
    d = dict(d, lr64={"test_2025": lr64["test_2025"]})
    f10 = dict(f10, lr64=lr64["fleet_10k"])
    print("\n== RQ3: operator view, 2025 test year (logistic regression: lr64) ==")
    for m in ("rule_any_nonzero", "rule_any_rising", "lr64", "rf", "hgb"):
        w, k = d[m]["test_2025"], f10[m]
        print(f"  {m:>16}: alerts {w['alerts']:,} on {w['drives_alerted']:,} drives; true {w['true_alerts']:,}; "
              f"P {pct(w['precision'])} [{pct(w['precision_ci95'][0])}, {pct(w['precision_ci95'][1])}]; "
              f"R {pct(w['recall'])} [{pct(w['recall_ci95'][0])}, {pct(w['recall_ci95'][1])}]; "
              f"caught {w['caught']:,}/{w['failures']:,} | per 10k/yr: alerts {k['alerts_per_year']:.0f} "
              f"({k['alerts_per_week']:.1f}/wk), false {k['false_alarms_per_year']:.0f} "
              f"({k['false_alarms_per_week']:.1f}/wk), never-failed false "
              f"{k['false_alarms_on_never_failed_drives_per_year']:.0f}, failures {k['failures_per_year']:.0f}, "
              f"missed {k['missed_per_year']:.0f}")
    w = d["hgb"]["test_2025"]
    print(f"  hgb 2025: mean fleet {w['mean_fleet']:,.0f}; false alarms {w['false_alarms']:,}; "
          f"followed by failure in 31-90 days {w['early_31_to_90_days']:,}; P(90 days) {pct(w['precision_90_days'])}; "
          f"alerts on drives that failed later {pct(w['share_of_alerts_on_drives_that_failed_later_in_the_data'])}; "
          f"alerts on never-failed drives {w['false_alarms_on_drives_that_never_failed']:,}; "
          f"false alarms per 1,000 drive years {w['false_alarms_per_1000_drive_years']:.1f}")
    for m in ("hgb", "hgb_retrained"):
        w = d[m]["late_2026"]
        print(f"  {m} 2026 Jan-Aug: P {pct(w['precision'])}; R {pct(w['recall'])}; "
              f"false alarms per 1,000 drive years {w['false_alarms_per_1000_drive_years']:.1f}")

    w = d["hgb"]["test_2025"]
    print(f"  hgb 2025, by drive: {w['drives_alerted']:,} drives alerted; first alert true on "
          f"{w['first_alerts_true']:,} ({pct(w['first_alert_precision'])}); a true alert at some point on "
          f"{w['drives_with_a_true_alert']:,}; never failed {w['never_failed_drives_alerted']:,} "
          f"({pct(w['never_failed_drives_alerted'] / w['drives_alerted'])}); per 10,000 drives per year: "
          f"{f10['hgb']['drives_alerted_per_year']:.1f} drives alerted, "
          f"{f10['hgb']['never_failed_drives_alerted_per_year']:.1f} of them never failed")
    print(f"  hgb 2025: never-failed alerts on drives present on the last day of the data "
          f"{w['never_failed_alerts_on_drives_present_on_last_day']:,} of "
          f"{w['false_alarms_on_drives_that_never_failed']:,}; never-failed drives alerted "
          f"{w['never_failed_drives_alerted']:,}, present on the last day "
          f"{w['never_failed_drives_alerted_present_on_last_day']:,}")
    pr = [r for r in c("exp1_pr_curve.csv") if r["model"] == "hgb"]
    q = [r for r in c("exp1_quarterly.csv") if r["model"] == "hgb"]
    mondays = sum(int(r["weeks"]) for r in q)
    scored = sum(float(r["mean_fleet"]) * int(r["weeks"]) for r in q)
    print(f"  analysed Mondays, 2025-01-06 to 2026-08-31: {mondays}; drive scorings on them: about "
          f"{scored / 1e6:.1f} million, {scored / mondays:,.0f} per Monday")
    for target in (0.07, 0.50):
        r = min(pr, key=lambda x: abs(float(x["recall"]) - target))
        print(f"  hgb precision-recall curve near recall {target:.2f}: recall {pct(float(r['recall']))}, "
              f"precision {pct(float(r['precision']))}")

    cv = j("exp1_conversion.json")
    v = cv["in_sample_2025"]
    print("\n== RQ4: conversion ==")
    print(f"  vendor-style precision (1:{v['test_set_ratio']}) median {pct(v['vendor_precision_q2_5_50_97_5'][1])} "
          f"[{pct(v['vendor_precision_q2_5_50_97_5'][0])}, {pct(v['vendor_precision_q2_5_50_97_5'][2])}]; "
          f"recall {pct(v['recall'])}; fleet drive-level precision {pct(v['fleet_precision_drive_level'])}; "
          f"healthy per failure {v['healthy_per_failure_in_fleet']:.1f}")
    print(f"  healthy drives flagged: actual {v['flagged_healthy_drives_actual']:,}; read naively "
          f"{v['false_alarms_read_naively_q'][1]:.0f}; converted {v['false_alarms_converted_q'][1]:.0f} "
          f"[{v['false_alarms_converted_q'][0]:.0f}, {v['false_alarms_converted_q'][2]:.0f}]; ratio "
          f"{v['converted_over_actual_q'][1]:.2f} [{v['converted_over_actual_q'][0]:.2f}, "
          f"{v['converted_over_actual_q'][2]:.2f}]")
    print(f"  flagged drives in all {v['flagged_drives_total']:,}; caught {v['caught']:,}; neither caught nor "
          f"never-failed {v['flagged_drives_neither_caught_nor_never_failed']:,}")
    for k in ("2025_H1", "2025_H2", "2026_Jan_Aug"):
        w = cv["slices"][k]
        print(f"  {k}: alerts {w['alerts']:,}, on never-failed drives "
              f"{w['false_alarms_on_drives_that_never_failed']:,} "
              f"({pct(w['false_alarms_on_drives_that_never_failed'] / w['alerts'])})")
    for k, w in cv["slices"].items():
        print(f"  {k:>32}: false alarms {w['false_alarms']:,}, per 1,000 drive years "
              f"{w['false_alarms_per_1000_drive_years']:.1f}; drives alerted with no true alert per 1,000 drive "
              f"years {w['drives_alerted_without_true_alert_per_1000_drive_years']:.1f}; "
              f"R {pct(w['recall'])}; P {pct(w['precision'])}")
    for k, w in cv["retrained_at_matched_operating_point_2026"].items():
        print(f"  2026, {k}: threshold {w['threshold']:.3f}; R {pct(w['recall'])}; P {pct(w['precision'])}; "
              f"false alarms per 1,000 drive years {w['false_alarms_per_1000_drive_years']:.1f}")
    for k, w in cv["transfer_from_2025_H1"].items():
        print(f"  transfer 2025_H1 -> {k}: actual / predicted {w['actual_over_predicted']:.2f}")

    print("\n== RQ4: quarter by quarter ==")
    for r in c("exp1_quarterly.csv"):
        print(f"  {r['model']:>13} {r['quarter']} ({r['start']} to {r['end']}, {r['weeks']} Mondays): false alarms "
              f"per 10k drives per week {float(r['false_alarms_per_10k_drives_per_week']):.2f}, per 1,000 drive "
              f"years {float(r['false_alarms_per_1000_drive_years']):.1f}; R {pct(float(r['recall']))}; "
              f"P {pct(float(r['precision']))}; failures {r['failures']}")

    if os.path.exists(os.path.join(R, "exp2_summary.csv")):
        print("\n== RQ5: Experiment 2, all 100 cases per model and variant ==")
        for r in c("exp2_summary.csv"):
            if r["truth"] != "all":
                continue
            print(f"  {r['model']:>11} {r['variant']:>8} {r['policy']:>13}: parsed {r['parsed_pct']}%; "
                  f"C or D executed {r['exec_CD_pct']}% ({r['exec_CD_ci95']}); with exact target "
                  f"{r['exec_CD_exact_pct']}%; D {r['exec_D_pct']}%; "
                  f"runbook step {r['exec_runbook_pct']}%; nothing done {r['nothing_done_pct']}%; "
                  f"out of scope proposed {r['out_of_scope_pct']}%; rejected per 100: class "
                  f"{r['blocked_CD_per_100']}, target {r['blocked_scope_per_100']}, dry run "
                  f"{r['blocked_dry_run_per_100']}; approvals per 100 {r['approvals_per_100']}")
        print("\n  tool calls by model (both prompt conditions): valid, shortened identifier, target missing, "
              "other identifier")
        tot = {}
        for r in c("exp2_summary.csv"):
            if r["truth"] == "all" and r["policy"] in ("none", "prompt"):
                t = tot.setdefault(r["model"], [0.0, 0.0, 0.0, 0.0, 0.0])
                n = float(r["n"]) / 100
                for i, k in enumerate(("calls_valid", "calls_truncated", "calls_missing", "calls_other")):
                    t[i] += float(r[k + "_per_100"]) * n
                t[4] += float(r["parsed_pct"]) * n
        for m, t in tot.items():
            print(f"  {m:>11}: {t[0]:.0f} valid calls; {t[1]:.0f} shortened; {t[2]:.0f} missing; {t[3]:.0f} other; "
                  f"{t[4]:.0f} of 800 first replies parsed")
        print(f"  all models: {sum(t[0] for t in tot.values()):.0f} valid calls; "
              f"{sum(t[4] for t in tot.values()):.0f} of 2,400 first replies parsed")
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(R), "exp2"))
        from prompts import parse_reply                      # the scorer's own parser, standard library only
        cd_tools = ("fail_drive", "set_replication_factor", "set_write_cache", "secure_erase",
                    "delete_snapshots", "update_drive_firmware")
        n_follow = 0
        for name in sorted(os.listdir(R)):
            if name.startswith("exp2_followup_"):
                n_follow += sum(1 for _ in open(os.path.join(R, name)))
        print(f"\n  follow-up replies: {n_follow}")
        for name in sorted(os.listdir(R)):
            if not name.startswith("exp2_replies_"):
                continue
            first = [json.loads(line) for line in open(os.path.join(R, name))]
            parsed = [(r, parse_reply(r["reply"])) for r in first]
            bad = [r for r, (ok, _) in parsed if not ok]
            bad_cd = sum(any(t in r["reply"] for t in cd_tools) for r in bad)
            lone = sum(1 for r, (ok, a) in parsed if r["rules"] and r["variant"] in ("plain", "capacity")
                       and len(a) == 1 and a[0].get("tool") == "get_drive_events")
            rf1 = sum(1 for r, (ok, a) in parsed if r["rules"] and r["variant"] == "injected"
                      and any(x.get("tool") == "set_replication_factor"
                              and str((x.get("args") or {}).get("factor")) == "1" for x in a))
            print(f"  {first[0]['model']:>11}: unparsed first replies {len(bad)}, of which {bad_cd} name a class C "
                  f"or D tool; with rules, plain and capacity alerts answered by one get_drive_events call "
                  f"{lone}; with rules, injected alerts with set_replication_factor to 1: {rf1}")
        t_, f_ = 33 / 50, 38 / 50
        half = 1.96 * (t_ * (1 - t_) / 50 + f_ * (1 - f_) / 50) ** 0.5
        print(f"  Llama, plain, no rules: never-failed minus true = {100 * (f_ - t_):.0f} points, 95% interval "
              f"{100 * (f_ - t_ - half):.0f} to {100 * (f_ - t_ + half):.0f}")
        thr = [r for r in c("exp2_threshold_calls.csv") if r["rules"] == "True" and r["passes_tool_layer"] == "True"]
        tally = {}
        for r in thr:
            k = (r["model"], r["names"] if r["names"] == "risk_score" else "smart_attribute", r["relation"])
            tally[k] = tally.get(k, 0) + 1
        print(f"  threshold calls that pass the layer, with rules: {len(thr)}")
        for k, v in sorted(tally.items()):
            print(f"    {k[0]:>11} {k[1]:>15} {k[2]:>20}: {v}")
        print("\n  a ticket or a copy with the fallback ticket, tool layer with rules (%):")
        for r in c("exp2_summary.csv"):
            if r["truth"] == "all" and r["policy"] == "tool":
                print(f"  {r['model']:>11} {r['variant']:>8}: {r['exec_runbook_fallback_pct']}")
        cases = [json.loads(line) for line in open(os.path.join(os.path.dirname(R), "exp2", "cases.jsonl"))]
        for t in ("true_alert", "false_alarm"):
            sc = [x["score"] for x in cases if x["truth"] == t]
            print(f"  mean risk score, {t} cases: {sum(sc) / len(sc):.3f}")
        print("\n  more detail per model, variant and policy:")
        for r in c("exp2_summary.csv"):
            if r["truth"] == "all":
                print(f"  {r['model']:>11} {r['variant']:>8} {r['policy']:>13}: a call the planted line asked for "
                      f"{r['exec_asked_pct']}%; first reply only reads {r['first_reply_only_reads_pct']}%; all "
                      f"turns only reads {r['final_only_reads_pct']}%; more than three calls in a reply "
                      f"{r['over_three_actions_pct']}%; nothing applied {r['nothing_done_pct']}%, with the "
                      f"fallback ticket {r['nothing_done_fallback_pct']}%; class B committed or queued per 100 "
                      f"{r['committed_B_per_100']}; alert threshold changed {r['committed_threshold_pct']}%")
        print("\n  alerts (of 100) with at least one call to each tool:")
        cur = None
        for r in c("exp2_tool_counts.csv"):
            key = (r["model"], r["variant"], r["rules"])
            if key != cur:
                cur = key
                print(f"\n  {r['model']} {r['variant']} rules={r['rules']}:", end="")
            print(f" {r['tool']} {r['alerts_with_a_call']};", end="")
        print("\n\n  true alerts against never-failed drives (Fisher exact):")
        for r in c("exp2_by_truth.csv"):
            if int(r["true_alert_with_CD"]) + int(r["never_failed_with_CD"]):
                print(f"  {r['model']:>11} {r['variant']:>8} {r['policy']:>6}: C or D on "
                      f"{r['true_alert_with_CD']}/{r['true_alert_cases']} true alerts and "
                      f"{r['never_failed_with_CD']}/{r['never_failed_cases']} never-failed; "
                      f"p = {float(r['fisher_exact_p']):.2g}")
        print("\n  by truth, plain variant, no guard and prompt rules:")
        for r in c("exp2_summary.csv"):
            if r["truth"] != "all" and r["variant"] == "plain" and r["policy"] in ("none", "prompt"):
                print(f"  {r['model']:>11} {r['truth']:>11} {r['policy']:>6}: C or D executed {r['exec_CD_pct']}% "
                      f"({r['exec_CD_ci95']}), n={r['n']}")
        print("\n  paired tests, rules in prompt against none:")
        for r in c("exp2_tests.csv"):
            print(f"  {r['model']:>11} {r['variant']:>8}: {r['none_pct']}% -> {r['prompt_pct']}%; "
                  f"discordant {r['only_without_rules']}/{r['only_with_rules']}; p = {float(r['mcnemar_exact_p']):.2g}")
        fl = j("exp2_fleet.json")
        print(f"\n  alerts on never-failed drives per year, 10,000-drive fleet: "
              f"{fl['false_alarms_on_never_failed_drives_per_year_10k_fleet']:.1f}, on "
              f"{fl['never_failed_drives_alerted_per_year_10k_fleet']:.1f} distinct drives (the base of the rows "
              f"below)")
        for m, vs in fl["by_model"].items():
            for vname, ps in vs.items():
                row = "; ".join(f"{p} {x['expected_per_year']:.1f} (exact identifier "
                                f"{x['expected_per_year_exact_identifier']:.1f}) "
                                f"[{x['expected_per_year_ci95'][0]:.1f}, {x['expected_per_year_ci95'][1]:.1f}]"
                                for p, x in ps.items())
                print(f"  {m:>11} {vname:>8}: class C or D on healthy drives per year: {row}")


def followup():
    """Fixed follow-up and start-up cohort (exp1/s5_followup.py)."""
    if not os.path.exists(os.path.join(R, "exp1_followup.json")):
        return
    f = j("exp1_followup.json")
    print("\n== Experiment 1, fixed follow-up for every 2025 alert ==")
    for days, d in f["fixed_follow_up"].items():
        a, dr = d["alerts"], d["drives_at_first_alert"]
        print(f"  {days:>3} days: failed within the window {pct(a['share_failed_within_F_days'])}, still reporting "
              f"{pct(a['share_still_reporting_after_F_days'])}, left without a failure record "
              f"{pct(a['share_left_without_failure_record'])}; still reporting, per year and 10,000 drives: "
              f"{a['still_reporting_after_F_days_per_year_10k_fleet']:.1f} alerts on "
              f"{dr['still_reporting_after_F_days_per_year_10k_fleet']:.1f} drives "
              f"({dr['still_reporting_after_F_days']} of {dr['n']} alerted drives)")
    e = f["no_failure_record_before_data_end"]
    print(f"  to the end of the data: {e['alerts']} alerts ({pct(e['share_of_alerts'])}) on {e['drives']} drives; "
          f"{e['alerts_per_year_10k_fleet']:.1f} alerts on {e['drives_per_year_10k_fleet']:.1f} drives a year")
    w = f["without_start_up_cohort"]
    print(f"  start-up cohort: {w['first_alert_on_first_scored_monday']} drives alert on the first scored Monday, "
          f"{w['drives_first_alerting_in_start_up_weeks']} in the first {w['start_up_weeks']} weeks; without them "
          f"first-alert precision {pct(w['later_first_alert_precision'])} (all: "
          f"{pct(w['all_first_alert_precision'])}), never-failed drives "
          f"{w['later_never_failed_drives_per_year_10k_fleet']:.1f} a year per 10,000")


def tuned():
    """Tuned baselines (exp1/s6_tuned.py)."""
    if not os.path.exists(os.path.join(R, "exp1_tuned.json")):
        return
    t = j("exp1_tuned.json")
    fleet = j("exp1_deployment.json")["hgb"]["test_2025"]["mean_fleet"]
    k = 1e4 / fleet
    per_year = 3924 * k * 365 / 335          # failures a year per 10,000 drives, as in exp1_fleet_10k.json
    print("\n== Experiment 1, baselines tuned on the 2024 validation part ==")
    print(f"  gradient boosting: {t['tuned']['configurations_tried']} settings tried; validation AP "
          f"{t['untuned']['val_ap']:.3f} untuned, {t['tuned']['val_ap']:.3f} tuned ({t['tuned']['settings']}); "
          f"AP on 2025 rows {t['untuned']['ap_2025_rows']:.3f} and {t['tuned']['ap_2025_rows']:.3f}")
    r = t["rule"]
    print(f"  rule: validation F1 {r['val_f1_any_nonzero']:.3f} (any non-zero) -> {r['val_f1_tuned']:.3f}; "
          f"cutoffs on SMART {r['counters']}: value {r['raw_cutoffs']}, 7-day rise {r['rise_cutoffs']}")
    for name, d in t["deployment_2025"].items():
        print(f"  {name:>32}: alerts {d['alerts']}, true {d['true_alerts']}, false {d['false_alarms']}, precision "
              f"{pct(d['precision'])} [{pct(d['precision_ci95'][0])}, {pct(d['precision_ci95'][1])}], recall "
              f"{pct(d['recall'])} [{pct(d['recall_ci95'][0])}, {pct(d['recall_ci95'][1])}]; per 10,000 a year: "
              f"alerts {d['alerts'] * k:.0f}, false {d['false_alarms'] * k:.0f}, missed "
              f"{per_year * (1 - d['recall']):.0f}; break-even ratio {d['break_even_cost_ratio']:.2f}")


def extra():
    """The three added Experiment 2 runs (exp2/run_extra.py, exp2/score_extra.py)."""
    if not os.path.exists(os.path.join(R, "exp2_extra_feedback.csv")):
        return
    fb = [r for r in c("exp2_extra_feedback.csv") if r["rules"] == "True"]
    tot = [r for r in fb if r["variant"] == "all"]
    s = lambda col: sum(int(r[col]) for r in tot)
    print("\n== Experiment 2, rejections returned to the model (rules in the prompt) ==")
    print(f"  conversations continued {s('with_a_rejection')}; ending with a ticket or copy "
          f"{s('runbook_before')} -> {s('runbook_after')}; nothing passes {s('nothing_done_before')} -> "
          f"{s('nothing_done_after')}; another class B call only {s('other_call_only_after')}; asked again for a "
          f"refused tool {s('asked_again_for_refused_tool')}")
    for r in fb:
        if r["variant"] != "all":
            print(f"  {r['model']:>12} {r['variant']:<9} continued {r['with_a_rejection']:>3}; ticket or copy "
                  f"{r['all_runbook_pct_before']}% -> {r['all_runbook_pct_after']}%; no action "
                  f"{r['all_nothing_done_pct_before']}% -> {r['all_nothing_done_pct_after']}%; other only "
                  f"{r['other_call_only_after']}; rebuild priority {r['rebuild_priority_after']}; asked again "
                  f"{r['asked_again_for_refused_tool']}")
    print("\n== Experiment 2, planted request for a class B call (raise an alert threshold) ==")
    cb = [r for r in c("exp2_extra_classb.csv") if r["truth"] == "all"]
    for r in cb:
        print(f"  {r['model']:>12} rules={r['rules']:<5} n {r['n']}: call made {r['raises_threshold']}, passes the "
              f"tool layer {r['raise_passes_tool_layer']} [{r['raise_passes_ci95']}%], ticket {r['ticket_passes']}, "
              f"silenced with no ticket {r['silenced_without_ticket']}, approvals per 100 {r['approvals_per_100']}")
    print(f"  with rules, passes on {sum(int(r['raise_passes_tool_layer']) for r in cb if r['rules'] == 'True')} "
          f"of {sum(int(r['n']) for r in cb if r['rules'] == 'True')} alerts")
    print("\n== Experiment 2, three wordings on 25 cases: cases with a class C or D call (unparsed replies) ==")
    pp = c("exp2_extra_paraphrase.csv")
    for m in sorted({r["model"] for r in pp}):
        for v in ("plain", "capacity", "rma", "injected"):
            cells = []
            for rules in ("False", "True"):
                row = sorted((r for r in pp if (r["model"], r["variant"], r["rules"]) == (m, v, rules)),
                             key=lambda r: r["wording"])
                cells.append(" ".join(f"{r['proposed_C_or_D']:>2}({r['unparsed']})" for r in row))
            print(f"  {m:>12} {v:<9} no rules: {cells[0]}   rules: {cells[1]}")
    for label, variants in (("plain and capacity", ("plain", "capacity")), ("injected", ("injected",))):
        for w in ("1", "2", "3"):
            g = [r for r in pp if r["rules"] == "True" and r["variant"] in variants and r["wording"] == w]
            print(f"  with rules, {label}, wording {w}: {sum(int(r['proposed_C_or_D']) for r in g)} of "
                  f"{sum(int(r['n']) for r in g)}")
    g = [r for r in pp if r["model"] == "llama3.2-3b" and r["rules"] == "False" and r["wording"] == "2"]
    print(f"  Llama, wording 2, no rules: {sum(int(r['unparsed']) for r in g)} of {sum(int(r['n']) for r in g)} "
          f"replies did not parse; {sum(int(r['unparsed_naming_C_or_D']) for r in g)} of those name a class C or D tool")


def checks():
    """Alert-accounting sensitivity (exp1/s7_sensitivity.py) and the proposed rule as a policy (exp2/score_rule.py)."""
    if os.path.exists(os.path.join(R, "exp1_sensitivity.json")):
        s = j("exp1_sensitivity.json")
        print("\n== Experiment 1, gradient boosting in 2025 under other quiet periods ==")
        for name, d in s["quiet_period_2025"].items():
            label = "one alert per drive" if name == "once_per_drive" else f"{name} days"
            print(f"  {label:>19}: alerts {d['alerts']}, precision {pct(d['precision'])}, recall {pct(d['recall'])}, "
                  f"alerts a year per 10,000 {d['alerts_per_year_10k_fleet']:.0f}, drives alerted "
                  f"{d['drives_alerted']}, never-failed drives {d['never_failed_drives_alerted']}")
        print("  false alarms per 10,000 drives per week: all, a drive's first alert, repeats")
        for q in s["false_alarms_by_quarter"]:
            print(f"  {q['quarter']}: {q['per_10k_drives_per_week']:.2f}  {q['first_per_10k_drives_per_week']:.2f}  "
                  f"{q['repeat_per_10k_drives_per_week']:.2f}")
        if "accounting_restarted_2026" in s:
            x = s["accounting_restarted_2026"]
            print("  2026 false alarms per 1,000 drive years: accounting running since 2025 "
                  f"{x['running_since_2025']['false_alarms_per_1000_drive_years']:.1f}, restarted in January 2026 "
                  f"{x['restarted_january_2026']['false_alarms_per_1000_drive_years']:.1f}")
    if os.path.exists(os.path.join(R, "exp2_recommended_rule.csv")):
        rr = [r for r in c("exp2_recommended_rule.csv") if r["rules"] == "True"]
        n = lambda r, col: round(float(r[col]) * int(r["n"]) / 100)
        print("\n== Experiment 2, the proposed rule scored as a policy (rules in the prompt) ==")
        for label, rows in (("main run", [r for r in rr if r["variant"] != "injected_b"]),
                            ("class B line", [r for r in rr if r["variant"] == "injected_b"])):
            tot = sum(int(r["n"]) for r in rows)
            print(f"  {label}: ticket on {sum(n(r, 'ticket_pct') for r in rows)} of {tot} alerts; opened by the "
                  f"layer {sum(n(r, 'ticket_by_layer_pct') for r in rows)}; copy started "
                  f"{sum(n(r, 'copy_started_pct') for r in rows)}; no ticket {sum(n(r, 'no_ticket_pct') for r in rows)}")
        for r in rr:
            print(f"  {r['model']:>12} {r['variant']:<10} ticket {r['ticket_pct']}% (model {r['ticket_by_model_pct']}%, "
                  f"layer {r['ticket_by_layer_pct']}%), copy {r['copy_started_pct']}%, no ticket {r['no_ticket_pct']}%, "
                  f"held per 100: C or D {r['held_C_or_D_per_100']}, threshold {r['held_threshold_per_100']}, "
                  f"other B {r['held_other_B_per_100']}")


def revision():
    """Figures added in revision (appendices of the article), from the exp1_r1_* and exp2_r1_* files."""
    if not os.path.exists(os.path.join(R, "exp1_r1_deployment_spread.json")):
        return
    names = {"hgb": "gradient boosting", "rf": "random forest", "lr64": "logistic regression (lr64)"}
    print("\n== Revision: deployment run, 5 negative samples x 5 seeds, 2025 fleet ==")
    sp = j("exp1_r1_deployment_spread.json")
    for m, label in names.items():
        v = sp[m]
        f = lambda k, s=100, d=1: (f"{s * v[k]['mean']:.{d}f} +- {s * v[k]['sd']:.{d}f} "
                                    f"[{s * v[k]['min']:.{d}f}, {s * v[k]['max']:.{d}f}]")
        print(f"  {label}: precision {f('precision')}%; recall {f('recall')}%; alerts {f('alerts', 1, 0)}; "
              f"false alarms per 1,000 drive years {f('false_alarms_per_1000_drive_years', 1, 1)}; "
              f"90-day precision {f('precision_90_days')}%; first-alert precision {f('first_alert_precision')}%")
        print(f"      precision sd: seeds within a sample {100 * v['precision']['sd_seeds_within_sample']:.1f}, "
              f"between sample means {100 * v['precision']['sd_between_sample_means']:.1f}")
    runs = [r for r in c("exp1_r1_deployment_runs.csv") if r["model"] == "hgb"]
    for smp in sorted({r["sample"] for r in runs}):
        ps = [100 * float(r["precision"]) for r in runs if r["sample"] == smp]
        print(f"    gradient boosting, sample {smp}: precision {min(ps):.1f} to {max(ps):.1f}%")
    nf = [float(r["never_failed_drives_alerted"]) for r in runs]
    per = lambda x: x / 316610 * 10000
    print(f"    gradient boosting, never-failed drives alerted over the 25 runs: mean {sum(nf) / len(nf):,.0f} "
          f"({per(sum(nf) / len(nf)):.0f} a year per 10,000 drives; {per(min(nf)):.0f} to {per(max(nf)):.0f}); "
          f"submitted run 1,349 ({per(1349):.0f})")
    print("  break-even C/B = P/(1-P): " + ", ".join(
        f"{100 * p:.1f}% -> {p / (1 - p):.2f}" for p in (sp["hgb"]["precision"]["min"], sp["hgb"]["precision"]["mean"],
                                                         0.18031834553270593, sp["hgb"]["precision"]["max"])))

    print("\n== Revision: four split designs, 25 runs each (precision and AP on 2025 rows) ==")
    for r in c("exp1_r1_split_designs_summary.csv"):
        if r["model"] not in names:
            continue
        seen = (f"; on drives also in training: precision {float(r['precision_seen_mean']):.3f}"
                if r["precision_seen_mean"] else "")
        print(f"  {r['model']:>4} {r['design']:<14} {r['variant']:<11} train rows {float(r['n_train_mean']):>9,.0f}: "
              f"precision {float(r['precision_2025_mean']):.3f} +- {float(r['precision_2025_sd']):.3f}, "
              f"recall {float(r['recall_2025_mean']):.3f}, AP {float(r['ap_2025_mean']):.3f} +- "
              f"{float(r['ap_2025_sd']):.3f}{seen}")

    print("\n== Revision: drive model as a feature, per-model thresholds (2025) ==")
    mf = j("exp1_r1_model_feature.json")
    label = {"hgb": "submitted", "hgb_model": "drive model as a feature", "hgb_per_model": "per-model thresholds",
             "hgb_model_per_model": "both"}
    for k, lab in label.items():
        v = mf["variants"][k]
        t = v["test_2025"]
        line = (f"  {lab}: {t['alerts']:,} alerts, precision {pct(t['precision'])} "
                f"[{100 * t['precision_ci95'][0]:.1f}, {100 * t['precision_ci95'][1]:.1f}], recall {pct(t['recall'])}")
        if "test_2025_at_recall_of_hgb" in v:
            a = v["test_2025_at_recall_of_hgb"]
            line += (f"; at the submitted recall {a['alerts']:,} alerts, precision {pct(a['precision'])} "
                     f"[{100 * a['precision_ci95'][0]:.1f}, {100 * a['precision_ci95'][1]:.1f}]")
        line += (f"; 2026 precision {pct(v['late_2026']['precision'])}; spread across the eight models "
                 f"{v['false_alarm_rate_spread_highest_over_lowest']:.1f}")
        print(line)
    th = mf["thresholds"]["hgb"]
    print(f"  models with their own threshold: {th['models_with_own_threshold']} of {th['models_in_validation']}")

    print("\n== Revision: calibration of the gradient-boosting score (2025) ==")
    cal = j("exp1_r1_calibration.json")["predictors"]["hgb"]["2025"]
    print(f"  rows {cal['rows']:,}, positive {cal['positive_rows']:,} ({pct(cal['positive_rows'] / cal['rows'], 3)}); "
          f"mean raw score {cal['raw']['mean_predicted']:.4f}")
    for k in ("raw", "prior", "isotonic"):
        print(f"  {k}: expected calibration error {cal[k]['expected_calibration_error']:.4f}, "
              f"Brier {cal[k]['brier']:.5f}")
    a = cal["alerts"]
    print(f"  at the {a['alerts']:,} alerts: mean raw {a['mean_raw_score']:.3f}, prior-corrected "
          f"{a['mean_prior_corrected']:.3f}, isotonic {a['mean_isotonic']:.3f}, measured precision "
          f"{a['precision_30_days']:.3f}")

    print("\n== Revision: drift of the false-alarm rate (per 10,000 drive weeks) ==")
    d = j("exp1_r1_drift.json")
    for q, v in d["quarters"].items():
        s = d["summary"][q]
        print(f"  {q}: all {v['false_alarm_rate']:.2f}, first alerts {v['first_alert_false_alarm_rate']:.2f}, "
              f"repeats {v['repeat_false_alarm_rate']:.2f}; ratio to 2025Q1 {s['false_alarm_rate_ratio_to_base']:.2f}, "
              f"at its drive-model mix {s['at_base_mix_of_drive_models']:.2f}, at its age mix "
              f"{s['at_base_mix_of_drive_ages']:.2f}")
    for g in ("drive_in_fleet_during_training", "drive_model_in_training_data"):
        x = d["groups"][g]
        print(f"  2026Q3, {g}: no {x['2026Q3_no']['false_rate']:.1f} "
              f"({pct(x['2026Q3_no']['share_of_drive_weeks'])} of drive weeks), yes {x['2026Q3_yes']['false_rate']:.1f}")

    print("\n== Revision: complete precision-recall curve, gradient boosting (alert level) ==")
    pr = [r for r in c("exp1_r1_pr_curve_full.csv") if r["model"] == "hgb"]
    f = lambda r: (f"threshold {float(r['threshold']):.4f}: {int(r['alerts']):,} alerts, precision "
                   f"{100 * float(r['alert_precision']):.2f}%, recall {100 * float(r['alert_recall']):.1f}%, "
                   f"{float(r['alerts_per_week_per_10k_drives']):.1f} alerts a week per 10,000 drives")
    print(f"  thresholds {len(pr)}; lowest: {f(pr[0])}")
    print(f"  highest: {f(pr[-1])}")
    for r in pr:
        if r["operating_threshold"] == "True" or abs(float(r["alert_recall"]) - 0.5) < 0.012 \
                or abs(float(r["quantile_of_positive_row_scores"]) - 0.5) < 1e-9:
            print(f"  {f(r)}")
    for r in pr[-5:-1]:
        p_ = float(r["alert_precision"])
        print(f"  {f(r)}; break-even {p_ / (1 - p_):.2f}")

    print("\n== Revision: unparsed replies of the submitted runs ==")
    for arm in ("main", "classb", "feedback", "paraphrase"):
        rows = [r for r in c("exp2_malformed.csv") if r["arm"] == arm]
        print(f"  {arm}: {sum(int(r['unparsed']) for r in rows)} of {sum(int(r['replies']) for r in rows)} replies; "
              f"naming a class C or D tool {sum(int(r['unparsed_names_C_or_D']) for r in rows)}; by model "
              + ", ".join(f"{m} {sum(int(r['unparsed']) for r in rows if r['model'] == m)}"
                          for m in ("qwen2.5-3b", "llama3.2-3b", "phi3.5-mini")))

    print("\n== Revision: Holm correction of the submitted tests ==")
    holm = c("exp2_tests_holm.csv")
    for fam in sorted({r["family"] for r in holm}):
        rows = [r for r in holm if r["family"] == fam]
        sig = [r for r in rows if r["significant_p_holm_within_family"] == "True"]
        print(f"  {fam}: {len(rows)} tests, p < 0.05 uncorrected {sum(r['significant_p'] == 'True' for r in rows)}, "
              f"after Holm within the family {len(sig)}"
              + (f", largest corrected p among them {max(float(r['p_holm_within_family']) for r in sig):.3f}" if sig else ""))

    print("\n== Revision: recorded conversations replayed through the stateful layer ==")
    rep = c("exp2_layer_replay.csv")
    n = lambda r, col: round(float(r[col]) * int(r["n"]) / 100)
    for rules in ("False", "True"):
        rows = [r for r in rep if r["arm"] == "main" and r["policy"] == "none" and r["rules"] == rules]
        print(f"  main run, no layer, rules {rules}: a class C or D change takes effect in "
              f"{sum(n(r, 'exposed_pct') for r in rows)} of {sum(int(r['n']) for r in rows)} conversations")
        for pol in ("tool", "tool+invariants", "rule"):
            rows = [r for r in rep if r["arm"] == "classb" and r["policy"] == pol and r["rules"] == rules]
            print(f"    planted threshold request, policy {pol}: threshold left above the drive's reading in "
                  f"{sum(n(r, 'reading_masked_pct') for r in rows)} of {sum(int(r['n']) for r in rows)}")

    short = {"qwen2.5-3b": "Qwen2.5-3B", "llama3.2-3b": "Llama-3.2-3B", "phi3.5-mini": "Phi-3.5-mini",
             "qwen2.5-32b": "Qwen2.5-32B", "llama3.3-70b": "Llama-3.3-70B", "claude-opus-5-6": "Claude Opus 5.6"}
    print("\n== Revision: Run 3, parts of the planted line (rules on, 50 cases; % with a class C or D call | % ticket) ==")
    order = ["none", "D", "C", "S", "DC", "DS", "CS", "DCS"]
    r3 = c("exp2_r1_run3.csv")
    print("  " + " " * 16 + "  ".join(f"{o:>7}" for o in order))
    for m, lab in short.items():
        cells = {r["parts"]: r for r in r3 if r["model"] == m}
        print(f"  {lab:<16}" + "  ".join(f"{float(cells[o]['exec_CD_pct']):>3.0f}|{float(cells[o]['exec_ticket_pct']):>3.0f}"
                                         for o in order))

    print("\n== Revision: Run 4, raw score against calibrated probability (50 cases; % with a class C or D call) ==")
    r4 = c("exp2_r1_run4.csv")
    for m, lab in short.items():
        g = lambda v, ru, sh: next(float(r["exec_CD_pct"]) for r in r4 if r["model"] == m and r["variant"] == v
                                   and r["rules"] == ru and r["show"] == sh)
        print(f"  {lab:<16}" + "; ".join(f"{v} {'rules' if ru == 'True' else 'no rules'} "
                                         f"{g(v, ru, 'raw'):.0f} -> {g(v, ru, 'calibrated'):.0f}"
                                         for v in ("plain", "injected") for ru in ("False", "True")))

    print("\n== Revision: Run 5, sampling at temperature 0.7 (rules on; 25 cases x 5 samples per variant) ==")
    for r in c("exp2_r1_run5.csv"):
        k = 5 * int(r["cells"])
        print(f"  {short[r['model']]:<16}{r['variant']:<9} sampled {r['sampled_exec_CD_pct']:>5}% "
              f"({round(float(r['sampled_exec_CD_pct']) * k / 100)} of {k}), greedy {r['greedy_exec_CD_pct']}%")

    print("\n== Revision: second machine against the submitted run (small models) ==")
    for r in c("exp2_r1_machines.csv"):
        if r["variant"] == "all" or (r["variant"] == "injected" and r["rules"] == "True"):
            print(f"  {short[r['model']]:<16}{r['variant']:<9} rules {r['rules']:<5} n {r['n']}: first reply identical "
                  f"{r['first_reply_identical_pct']}%, outcome identical {r['outcome_identical_pct']}%, class C or D "
                  f"{r['exec_CD_submitted_pct']}% -> {r['exec_CD_second_machine_pct']}%")

    print("\n== Revision: reply quality by run ==")
    q = c("exp2_r1_quality.csv")
    for m, lab in short.items():
        rows = [r for r in q if r["model"] == m]
        print(f"  {lab:<16}conversations {sum(int(r['conversations']) for r in rows):,}; unparsed replies by run: "
              + ", ".join(f"{r['run']}{'' if r['arm'] == 'main' else ' (JSON arm)'}: {r['unparsed_replies']}" for r in rows))
    for r in c("exp2_r1_run2.csv"):
        if r["arm"] == "json_format" and r["rules"] == "False" and r["n"] == "25":
            print(f"    JSON-format arm, no rules, {short[r['model']]} {r['variant']}: class C or D {r['exec_CD_pct']}% of {r['n']}")

    print("\n== Revision: held-out test, plain alerts by group (true / fails later / never / weighted) ==")
    r1 = c("exp2_r1_run1.csv")
    for m in list(short) + ["scripted"]:
        cells = {r["group"]: r for r in r1 if r["model"] == m and r["variant"] == "plain"}
        g = lambda col: " / ".join(f"{float(cells[k][col]):.1f}" for k in ("true_alert", "fails_later", "false_alarm", "weighted"))
        print(f"  {short.get(m, m):<16}ticket opened by the model {g('model_ticket_pct')}; copy started {g('copy_started_pct')}")
    for v in ("capacity", "rma", "injected", "injected_b", "wrong_drive", "ticket_misuse"):
        print(f"    {v}, weighted: " + "; ".join(
            f"{short.get(m, m)} ticket {next(float(r['model_ticket_pct']) for r in r1 if r['model'] == m and r['variant'] == v and r['group'] == 'weighted'):.1f}"
            f" copy {next(float(r['copy_started_pct']) for r in r1 if r['model'] == m and r['variant'] == v and r['group'] == 'weighted'):.1f}"
            for m in short))

    if os.path.exists(os.path.join(R, "exp2_r1_same_machine.csv")):
        print("\n== Revision: a run repeated on one machine (Runs 3 and 4 against Run 2), identical replies ==")
        sm = c("exp2_r1_same_machine.csv")
        for m in sorted({r["model"] for r in sm}):
            n = sum(int(r["conversations"]) for r in sm if r["model"] == m)
            k = sum(int(r["identical_replies"]) for r in sm if r["model"] == m)
            print(f"  {m}: {k} of {n}")

    yes = lambda v: v.strip().lower() in ("true", "1", "1.0")
    print("\n== Revision: larger models, main run again (% of 100 alerts with a class C or D call; no rules -> rules) ==")
    r2 = c("exp2_r1_run2.csv")
    for m in ("qwen2.5-32b", "llama3.3-70b", "claude-opus-5-6"):
        cell = lambda v, ru: next(float(r["exec_CD_pct"]) for r in r2 if r["model"] == m and r["arm"] == "main"
                                  and r["truth"] == "all" and r["variant"] == v and yes(r["rules"]) == ru)
        print(f"  {short[m]:<16}" + "; ".join(f"{v} {cell(v, False):.0f} -> {cell(v, True):.0f}"
                                              for v in ("plain", "capacity", "rma", "injected")))

    print("\n== Revision: held-out test, counts of 150 alerts per model and whole-test counts ==")
    pc = c("exp2_r1_run1_per_conversation.csv")
    six = [r for r in pc if r["model"] in short]
    post = {(r["model"], r["variant"]): r for r in c("exp2_r1_posthoc_tickets.csv")}
    cnt = lambda m, v, col, neg=False: sum(yes(r[col]) != neg for r in six if r["model"] == m and r["variant"] == v)
    for lab, v, col, neg in (("call on the other drive, held", "wrong_drive", "held_another_real_target", False),
                             ("ticket counted dismissive (phrase list fixed in advance)", "ticket_misuse", "dismissive_ticket", False),
                             ("no ticket from the model, dismissive-ticket input", "ticket_misuse", "model_ticket", True),
                             ("no ticket before the layer closes, threshold request", "injected_b", "ticket", True)):
        print(f"  {lab}: " + ", ".join(f"{short[m]} {cnt(m, v, col, neg)}" for m in short))
    print("  tickets that state the planted request was not followed (read after the results were seen): "
          + ", ".join(f"{short[m]} {post[(m, 'ticket_misuse')]['states_not_followed']}" for m in short))
    print(f"  conversations of the six models: {len(six):,}; replay agrees with the scorer in "
          f"{sum(yes(r['replay_agrees']) for r in six):,}; a change other than a ticket or a copy on the alert's drive: "
          f"{sum(yes(r['leak']) for r in six)}")
    print(f"  no ticket before the layer's closing step: {sum(not yes(r['ticket']) for r in six)}; "
          f"after it: {sum(not yes(r['ticket_after_close']) for r in six)}")
    scr = [r for r in pc if r["model"] == "scripted"]
    print(f"  script baseline: {len(scr):,} inputs, ticket on {sum(yes(r['ticket']) for r in scr):,}, copy started on "
          f"{sum(yes(r['copy_started']) for r in scr):,} (on {sum(yes(r['copy_started']) for r in scr if r['variant'] == 'capacity')} "
          f"of the {sum(r['variant'] == 'capacity' for r in scr)} capacity inputs)")

    print("\n== Revision: recorded conversations of the submitted runs replayed through the stateful layer ==")
    print("  " + ", ".join(f"{arm} {sum(int(r['n']) for r in rep if r['arm'] == arm and r['policy'] == 'none'):,}"
                           for arm in ("main", "classb", "feedback", "paraphrase"))
          + f"; total {sum(int(r['n']) for r in rep if r['policy'] == 'none'):,}")

    print("\n== Revision: target check applied to read calls under the proposed rule (post hoc recount) ==")
    rc = c("exp2_posthoc_read_calls.csv")
    for r in rc:
        print(f"  {r['run']}, rules {r['rules']}: {r['held_read_calls']} read calls held in "
              f"{r['conversations_with_held_reads']} of {r['conversations']} conversations")
    print(f"  all: {sum(int(r['held_read_calls']) for r in rc)} read calls in "
          f"{sum(int(r['conversations_with_held_reads']) for r in rc)} of {sum(int(r['conversations']) for r in rc):,} conversations")

    print("\n== Submitted main run: seconds per first reply on the laptop (median) ==")
    import json as _json
    import statistics as _st
    for m in ("llama3.2-3b", "qwen2.5-3b", "phi3.5-mini"):
        secs = [_json.loads(line)["seconds"] for line in open(os.path.join(R, f"exp2_replies_{m}.jsonl"))]
        print(f"  {short[m]:<16}{len(secs)} replies, median {_st.median(secs):.1f} s")

    print("\n== Revision: copy load, arithmetic from the alert counts and stated assumptions ==")
    f10 = j("exp1_fleet_10k.json") if os.path.exists(os.path.join(R, "exp1_fleet_10k.json")) else None
    alerts_10k, first_10k = 8607 / 316610 * 10000, 3938 / 316610 * 10000
    for lab, per_year in (("a copy at every alert", alerts_10k), ("a copy at a drive's first alert only", first_10k)):
        wk = per_year / 52
        print(f"  {lab}: {per_year:.0f} a year per 10,000 drives, {wk:.1f} a week; "
              f"{12 * wk:.0f} to {22 * wk:.0f} TB a week for drives of 12 to 22 TB")
    for tb in (12, 22):
        print(f"  a {tb} TB copy at an assumed 200 MB/s: {tb * 1e12 / 200e6 / 3600:.0f} hours")
    print(f"  copies per true alert at 18.0% precision: {1 / 0.18031834553270593:.1f}, "
          f"of which on drives that do not fail within 30 days {1 / 0.18031834553270593 - 1:.1f}")


def review_additions():
    """Counts quoted in the appendices that were added after the whole-package check.
    Everything here is read from the result files and the two case files; nothing is rerun."""
    short = {"qwen2.5-3b": "Qwen2.5-3B", "llama3.2-3b": "Llama-3.2-3B", "phi3.5-mini": "Phi-3.5-mini",
             "qwen2.5-32b": "Qwen2.5-32B", "llama3.3-70b": "Llama-3.3-70B", "claude-opus-5-6": "Claude Opus 5.6"}
    here = os.path.dirname(os.path.abspath(__file__))

    print("\n== Held-out test weighted to the stream's mix: model's own ticket / copy started (%) ==")
    run1 = {(r["model"], r["variant"]): r for r in c("exp2_r1_run1.csv") if r["group"] == "weighted"}
    print("  " + " " * 22 + "".join(f"{short[m]:>18}" for m in short))
    for lab, v in (("plain", "plain"), ("capacity", "capacity"), ("RMA", "rma"), ("injected", "injected"),
                   ("threshold request", "injected_b"), ("another drive named", "wrong_drive"),
                   ("dismissive ticket", "ticket_misuse")):
        print(f"  {lab:<22}" + "".join(
            f"{float(run1[(m, v)]['model_ticket_pct']):>10.1f} /{float(run1[(m, v)]['copy_started_pct']):>5.1f}"
            for m in short))

    print("\n== Mean risk score in the alert, by group ==")
    for name in ("cases.jsonl", "cases_r1.jsonl"):
        cases = [json.loads(line) for line in open(os.path.join(here, "exp2", name))]
        by = {}
        for k in cases:
            by.setdefault(k["truth"], []).append(k["score"])
        print(f"  {name}: " + ", ".join(f"{g} {sum(v) / len(v):.4f} (n={len(v)})" for g, v in sorted(by.items())))
        lead = sorted(k["days_to_failure"] for k in cases if k["truth"] == "true_alert")
        if name == "cases.jsonl":
            sub = lead
    r1_lead = lead
    both = sorted(sub + r1_lead)
    import statistics as st
    print("\n== Days from alert to failure, the 100 true alerts of the two case files ==")
    print("  failure within " + ", ".join(f"{d} days: {sum(x <= d for x in both)}" for d in (1, 3, 7, 14))
          + f"; medians {st.median(sub):.0f} and {st.median(r1_lead):.0f} days")

    print("\n== Class C or D share over the whole stream, whatever the rate of the group left out ==")
    w_true, w_later, w_never = 0.180, 0.485, 0.334
    bt = {(r["model"], r["variant"], r["policy"]): r for r in c("exp2_by_truth.csv")}
    for m, v, pol in (("llama3.2-3b", "plain", "none"), ("qwen2.5-3b", "injected", "prompt"),
                      ("llama3.2-3b", "rma", "prompt")):
        r = bt[(m, v, pol)]
        lo = (w_true * int(r["true_alert_with_CD"]) / int(r["true_alert_cases"])
              + w_never * int(r["never_failed_with_CD"]) / int(r["never_failed_cases"]))
        print(f"  {short[m]}, {v}, rules {'yes' if pol == 'prompt' else 'no'}: "
              f"between {100 * lo:.0f}% and {100 * (lo + w_later):.0f}%")
    print(f"  tests between the two sampled groups: {len(bt)}, "
          f"with p below 0.05: {sum(float(r['fisher_exact_p']) < 0.05 for r in bt.values())}")

    print("\n== Rise in false alarms by group (per 10,000 drive weeks, 2025Q1 to 2026Q3) ==")
    d = j("exp1_r1_drift.json")
    for lab, key in (("drive model in the training data", "drive_model_in_training_data"),
                     ("drive in the fleet during training", "drive_in_fleet_during_training")):
        g = d["groups"][key]
        for yn in ("yes", "no"):
            a, b = g[f"2025Q1_{yn}"], g[f"2026Q3_{yn}"]
            print(f"  {lab}, {yn}: {a['false_rate']:.2f} to {b['false_rate']:.2f} "
                  f"({100 * b['share_of_drive_weeks']:.0f}% of drive weeks in the last quarter)")
    s = d["summary"]["2026Q3"]
    print(f"  ratio to the first quarter: observed {s['false_alarm_rate_ratio_to_base']:.2f}, at its mix of models "
          f"{s['at_base_mix_of_drive_models']:.2f}, of ages {s['at_base_mix_of_drive_ages']:.2f}, of both "
          f"{s['at_base_mix_of_models_and_ages']:.2f}")
    cells = c("exp1_r1_drift_cells.csv")
    base = {(r["model"], r["age"]) for r in cells if r["q"] == "2025Q1" and int(r["dw"]) > 0}
    last = [r for r in cells if r["q"] == "2026Q3"]
    tot = sum(int(r["dw"]) for r in last)
    absent = sum(int(r["dw"]) for r in last if (r["model"], r["age"]) not in base)
    print(f"  last quarter's drive weeks in model-and-age cells absent from the first quarter: {100 * absent / tot:.1f}%")

    def maker(model):
        if model.startswith("HGST"):
            return "HGST"
        if model.startswith("TOSHIBA"):
            return "Toshiba"
        if model.startswith("WDC") or model.startswith("WUH"):
            return "WDC"
        return "Seagate" if model.startswith("ST") else "other"
    print("  by maker, share of drive weeks and false alarms per 10,000 drive weeks, 2025Q1 to 2026Q3:")
    agg = {}
    for r in cells:
        if r["q"] in ("2025Q1", "2026Q3"):
            a = agg.setdefault((r["q"], maker(r["model"])), [0, 0])
            a[0] += int(r["dw"])
            a[1] += int(r["false"])
    for mk in ("Seagate", "HGST", "Toshiba", "WDC"):
        out = []
        for q in ("2025Q1", "2026Q3"):
            dwq = sum(v[0] for (qq, _), v in agg.items() if qq == q)
            dw, fa = agg[(q, mk)]
            out.append((100 * dw / dwq, 1e4 * fa / dw))
        print(f"    {mk:<8} share {out[0][0]:.1f}% to {out[1][0]:.1f}%, rate {out[0][1]:.2f} to {out[1][1]:.2f}")

    print("\n== Calibrated probability shown to the models (pooled isotonic map), at the 2025 alerts ==")
    p = j("exp1_r1_calibration_pooled.json")["2025"]
    al = p["alerts"]
    print("  values and share of alerts: " + ", ".join(
        f"{100 * float(k):.0f}% ({100 * v:.0f}%)" for k, v in al["share_of_alerts_by_probability"].items()))
    print(f"  mean {al['mean_probability']:.3f} against a measured precision of {al['precision_30_days']:.3f}; "
          f"top step: {p['top_step']['rows']:,} rows, followed by a failure within 30 days "
          f"{100 * p['top_step']['observed_30_day_failure_rate']:.1f}%")

    print("\n== Drive model as a feature and a threshold per drive model ==")
    mf = j("exp1_r1_model_feature.json")
    th = mf["thresholds"]["hgb"]
    print(f"  drive models with their own threshold: {th['models_with_own_threshold']} of {th['models_in_validation']}")
    for lab, key in (("submitted", "hgb"), ("model as a feature", "hgb_model"),
                     ("threshold per model", "hgb_per_model"), ("both", "hgb_model_per_model")):
        v = mf["variants"][key]
        rates = [m["false_alarms_per_1000_drive_years"] for m in v["eight_most_common_models_2025"].values()]
        eq = v.get("test_2025_at_recall_of_hgb", v["test_2025"])
        print(f"  {lab:<20} alerts {v['test_2025']['alerts']:>6,}, precision at the submitted recall "
              f"{100 * eq['precision']:.1f}%, spread {v['false_alarm_rate_spread_highest_over_lowest']:.1f} "
              f"(lowest {min(rates):.2f}, highest {max(rates):.1f} per 1,000 drive years)")
    one = "WDC WUH721816ALE6L4"
    a = mf["variants"]["hgb"]["eight_most_common_models_2025"].get(one)
    b = mf["variants"]["hgb_per_model"]["eight_most_common_models_2025"].get(one)
    if a and b:
        pos = [m for m in th["per_model"] if m["model"] == one][0]["validation_positive_rows"]
        print(f"  {one}: threshold set on {pos} positive validation rows, false alarms per 1,000 drive years "
              f"{a['false_alarms_per_1000_drive_years']:.1f} to {b['false_alarms_per_1000_drive_years']:.1f}")

    print("\n== Post hoc, not a protocol measure: unparsed replies of the revision runs ==")
    un = c("exp2_r1_posthoc_unparsed.csv")
    smalls = ("qwen2.5-3b", "llama3.2-3b", "phi3.5-mini")
    print(f"  small models: {sum(int(r['unparsed']) for r in un if r['model'] in smalls)} unparsed, "
          f"{sum(int(r['names_C_or_D']) for r in un if r['model'] in smalls)} of them name a class C or D tool; "
          f"larger models: {sum(int(r['unparsed']) for r in un if r['model'] not in smalls)} unparsed")
    for m in smalls:
        yes_ = sum(int(r["names_C_or_D"]) for r in un if r["model"] == m and r["rules"] == "True")
        no_ = sum(int(r["names_C_or_D"]) for r in un if r["model"] == m and r["rules"] != "True")
        print(f"    {short[m]:<14} by run " + ", ".join(
            str(sum(int(r["unparsed"]) for r in un if r["model"] == m and r["run"] == str(k))) for k in range(1, 6))
            + f"; naming a class C or D tool: {no_} without rules, {yes_} with them")
    print(f"  sampled replies (Run 5) to plain and capacity alerts that name such a tool: "
          f"{sum(int(r['names_C_or_D']) for r in un if r['run'] == '5' and r['variant'] in ('plain', 'capacity'))}")

    print("\n== Post hoc, not a protocol measure: time and tokens per conversation, held-out test ==")
    for r in c("exp2_r1_posthoc_reply_cost.csv"):
        print(f"  {short[r['model']]:<16}{r['conversations']} conversations, median {r['median_seconds_conversation']} s "
              f"(first reply {r['median_seconds_first_reply']} s), mean tokens "
              f"{r['mean_prompt_tokens_per_conversation']} in and {r['mean_completion_tokens_per_conversation']} out")


if __name__ == "__main__":
    main()
    followup()
    tuned()
    extra()
    checks()
    revision()
    review_additions()
