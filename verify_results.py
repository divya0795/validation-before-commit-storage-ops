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

    d = j("exp1_deployment.json")
    f10 = j("exp1_fleet_10k.json")
    print("\n== RQ3: operator view, 2025 test year ==")
    for m in ("rule_any_nonzero", "rule_any_rising", "lr", "rf", "hgb"):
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


if __name__ == "__main__":
    main()
    followup()
    tuned()
    extra()
    checks()
