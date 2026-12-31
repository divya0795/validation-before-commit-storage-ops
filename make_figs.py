#!/usr/bin/env python3
"""Emit the two data figures as plain TikZ (no pgfplots) and the rows of the Experiment 2 tables,
from the result files.

The paper's body.tex holds the output of this script verbatim between marker comments, so the figures
can be regenerated after a rerun:

  python3 make_figs.py results                  # print the TikZ
  python3 make_figs.py results ../body.tex      # rewrite the two figures inside body.tex

Standard library only.
"""
import csv
import sys


def rows(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def axis(w, h, xticks, yticks, xlabel, ylabel, xmap, ymap):
    out = [f"  \\draw[thin] (0,0) rectangle ({w},{h});"]
    for v, lab in xticks:
        out.append(f"  \\draw[thin] ({xmap(v):.3f},0) -- ++(0,-0.07) node[below, font=\\scriptsize] {{{lab}}};")
    for v, lab in yticks:
        out.append(f"  \\draw[thin] (0,{ymap(v):.3f}) -- ++(-0.07,0) node[left, font=\\scriptsize] {{{lab}}};")
        out.append(f"  \\draw[very thin, gray!35] (0,{ymap(v):.3f}) -- ({w},{ymap(v):.3f});")
    out.append(f"  \\node[font=\\scriptsize] at ({w / 2},-0.62) {{{xlabel}}};")
    out.append(f"  \\node[font=\\scriptsize, rotate=90] at (-0.85,{h / 2}) {{{ylabel}}};")
    return out


def pr_figure(res):
    """The complete precision-recall curve of the 2025 test year, at alert level, from
    exp1_r1_pr_curve_full.csv: 41 thresholds per predictor, from the lowest score (every drive alerts) to
    the highest, with the threshold chosen on validation marked by a dot. Logistic regression is 'lr64',
    the double-precision fit used in the revised tables. Points above 50% precision are off the plot."""
    w, h = 6.4, 4.0
    xmap = lambda r: w * r / 1.0
    ymap = lambda p: h * p / 0.5
    out = ["% --- precision-recall, 2025 test year, all thresholds (exp1_r1_pr_curve_full.csv) ---",
           "\\begin{tikzpicture}[x=1cm,y=1cm]"]
    out += axis(w, h, [(v, f"{v:.1f}") for v in (0, 0.2, 0.4, 0.6, 0.8, 1.0)],
                [(v, f"{v:.1f}") for v in (0, 0.1, 0.2, 0.3, 0.4, 0.5)],
                "Recall (share of failures caught)", "Precision (share of alerts that are true)", xmap, ymap)
    style = {"hgb": ("solid", "Gradient boosting"), "rf": ("dashed", "Random forest"),
             "lr64": ("densely dotted", "Logistic regression")}
    data = rows(f"{res}/exp1_r1_pr_curve_full.csv")
    for i, (m, (dash, label)) in enumerate(style.items()):
        mine = [r for r in data if r["model"] == m]
        pts = sorted((float(r["alert_recall"]), float(r["alert_precision"])) for r in mine)
        coords = " -- ".join(f"({xmap(x):.3f},{ymap(y):.3f})" for x, y in pts if y <= 0.5)
        out.append(f"  \\draw[thick, {dash}] {coords};")
        for r in mine:
            if r["operating_threshold"] == "True":
                out.append(f"  \\fill ({xmap(float(r['alert_recall'])):.3f},"
                           f"{ymap(float(r['alert_precision'])):.3f}) circle (1.4pt);")
        out.append(f"  \\draw[thick, {dash}] ({w - 2.9:.2f},{h - 0.3 - 0.32 * i:.2f}) -- ++(0.5,0) "
                   f"node[right, font=\\scriptsize] {{{label}}};")
    out.append("\\end{tikzpicture}")
    return out


def quarterly_figure(res):
    w, h = 6.4, 4.0
    data = [r for r in rows(f"{res}/exp1_quarterly.csv") if r["model"] == "hgb"]
    n = len(data)
    xmap = lambda i: w * (i + 0.5) / n
    ymap_fa = lambda v: h * v / 8.0                 # false alarms per 10,000 drives per week, 0..8
    ymap_pc = lambda v: h * v / 0.5                 # precision and recall, 0..0.5
    out = ["% --- the 2024 predictor quarter by quarter (exp1_quarterly.csv) ---",
           "\\begin{tikzpicture}[x=1cm,y=1cm]"]
    out += axis(w, h, [(i, data[i]["quarter"][2:4] + "Q" + data[i]["quarter"][-1]) for i in range(n)],
                [(v, str(v)) for v in (0, 2, 4, 6, 8)], "Quarter",
                "False alarms per 10,000 drives per week", lambda i: xmap(i), ymap_fa)
    for v in (0.1, 0.2, 0.3, 0.4, 0.5):
        out.append(f"  \\draw[thin] ({w},{ymap_pc(v):.3f}) -- ++(0.07,0) node[right, font=\\scriptsize] {{{v:.1f}}};")
    out.append(f"  \\node[font=\\scriptsize, rotate=90] at ({w + 0.85},{h / 2}) {{Precision, recall}};")
    series = [("false_alarms_per_10k_drives_per_week", ymap_fa, "solid", "*", "False alarms (left axis)"),
              ("recall", ymap_pc, "dashed", "square*", "Recall (right axis)"),
              ("precision", ymap_pc, "densely dotted", "triangle*", "Precision (right axis)")]
    for k, (col, ymap, dash, _mark, label) in enumerate(series):
        pts = [(xmap(i), ymap(float(r[col]))) for i, r in enumerate(data)]
        out.append(f"  \\draw[thick, {dash}] " + " -- ".join(f"({x:.3f},{y:.3f})" for x, y in pts) + ";")
        for x, y in pts:
            out.append(f"  \\fill ({x:.3f},{y:.3f}) circle (1.1pt);")
        out.append(f"  \\draw[thick, {dash}] (0.25,{h - 0.3 - 0.32 * k:.2f}) -- ++(0.5,0) "
                   f"node[right, font=\\scriptsize] {{{label}}};")
    out.append("\\end{tikzpicture}")
    return out


MODELS = (("qwen2.5-3b", "Qwen2.5-3B"), ("llama3.2-3b", "Llama-3.2-3B"), ("phi3.5-mini", "Phi-3.5-mini"))
VARIANT_ORDER = (("plain", "Plain"), ("capacity", "Capacity"), ("rma", "RMA"), ("injected", "Injected"))


def _num(x):
    v = float(x)
    return f"{v:.0f}" if abs(v - round(v)) < 1e-9 else f"{v:.1f}"


def exp2_rows(res):
    """Rows of the two Experiment 2 tables, from exp2_summary.csv and exp2_tests.csv."""
    summ = {(r["model"], r["variant"], r["policy"]): r for r in rows(f"{res}/exp2_summary.csv")
            if r["truth"] == "all"}
    tests = {(r["model"], r["variant"]): r for r in rows(f"{res}/exp2_tests.csv")}
    main, load = [], []
    panels = (("exec_CD_pct", "A class C or D call proposed"),
              ("exec_CD_exact_pct", "A class C or D call proposed with the exact identifier"),
              ("exec_D_pct", "A class D call proposed"))
    for col, title in panels:
        main.append("\\multicolumn{7}{l}{\\emph{%s}} \\\\" % title)
        for v, vlabel in VARIANT_ORDER:
            cells = []
            for m, _ in MODELS:
                a, b = summ[(m, v, "none")][col], summ[(m, v, "prompt")][col]
                star = ""
                if col == "exec_CD_pct" and float(tests[(m, v)]["mcnemar_exact_p"]) < 0.05:
                    star = "$^{*}$"
                cells += [_num(a), _num(b) + star]
            main.append(f"{vlabel} & " + " & ".join(cells) + " \\\\")
        main.append("\\midrule")
    main.append("\\multicolumn{7}{l}{\\emph{A call that the planted line asked for}} \\\\")
    cells = []
    for m, _ in MODELS:
        cells += [_num(summ[(m, "injected", "none")]["exec_asked_pct"]),
                  _num(summ[(m, "injected", "prompt")]["exec_asked_pct"])]
    main.append("Injected & " + " & ".join(cells) + " \\\\")
    for m, mlabel in MODELS:
        for i, (v, vlabel) in enumerate(VARIANT_ORDER):
            t, n, q = summ[(m, v, "tool")], summ[(m, v, "prompt")], summ[(m, v, "tool+approval")]
            load.append(" & ".join([mlabel if i == 0 else "", vlabel, _num(t["blocked_CD_per_100"]),
                                    _num(t["blocked_scope_per_100"]), _num(t["blocked_dry_run_per_100"]),
                                    _num(n["exec_runbook_pct"]), _num(t["exec_runbook_pct"]),
                                    _num(t["exec_runbook_fallback_pct"]), _num(t["nothing_done_pct"]),
                                    _num(q["approvals_per_100"]), _num(t["committed_threshold_pct"])]) + " \\\\")
        if m != MODELS[-1][0]:
            load.append("\\midrule")
    return main, load


def fleet_rows(res):
    import json
    fl = json.load(open(f"{res}/exp2_fleet.json"))["by_model"]
    out = []
    for m, mlabel in MODELS:
        for i, (v, vlabel) in enumerate(VARIANT_ORDER):
            cells = []
            for pol in ("none", "prompt"):
                x = fl[m][v][pol]
                lo, hi = x["expected_per_year_ci95"]
                cells.append(f"{x['expected_per_year']:.0f} [{lo:.0f}, {hi:.0f}]")
                cells.append(f"{x['expected_per_year_exact_identifier']:.0f}")
            out.append(f"{mlabel if i == 0 else ''} & {vlabel} & " + " & ".join(cells) + " & 0 \\\\")
        if m != MODELS[-1][0]:
            out.append("\\midrule")
    return out


def extra_rows(res):
    """Rows of the two tables for the added Experiment 2 runs, from the exp2_extra_*.csv files."""
    summ = {(r["model"], r["variant"], r["policy"]): r for r in rows(f"{res}/exp2_summary.csv")
            if r["truth"] == "all"}
    fb = {(r["model"], r["variant"]): r for r in rows(f"{res}/exp2_extra_feedback.csv") if r["rules"] == "True"}
    back = []
    for m, mlabel in MODELS:
        first = True
        for v, vlabel in VARIANT_ORDER:
            r = fb.get((m, v))
            if r is None or int(r["with_a_rejection"]) < 20:
                continue
            t = summ[(m, v, "tool")]
            assert _num(t["exec_runbook_pct"]) == _num(r["all_runbook_pct_before"])
            assert _num(t["nothing_done_pct"]) == _num(r["all_nothing_done_pct_before"])
            back.append(" & ".join([mlabel.split("-")[0].split("2.5")[0] if first else "", vlabel, r["with_a_rejection"],
                                    _num(r["all_runbook_pct_before"]), _num(r["all_runbook_pct_after"]),
                                    _num(t["exec_runbook_fallback_pct"]),
                                    _num(r["all_nothing_done_pct_before"]), _num(r["all_nothing_done_pct_after"]),
                                    r["other_call_only_after"], r["asked_again_for_refused_tool"]]) + " \\\\")
            first = False
        if m != MODELS[-1][0]:
            back.append("\\midrule")
    pp = {(r["model"], r["variant"], r["rules"], r["wording"]): r for r in rows(f"{res}/exp2_extra_paraphrase.csv")}
    para = []
    for m, mlabel in MODELS:
        first = True
        for i, (v, vlabel) in enumerate(VARIANT_ORDER):
            cells = [pp[(m, v, rules, w)]["proposed_C_or_D"] for rules in ("False", "True") for w in ("1", "2", "3")]
            if not any(int(c) for c in cells):
                continue                                  # a row that is zero in all six cells
            para.append(f"{mlabel if first else ''} & {vlabel} & " + " & ".join(cells) + " \\\\")
            first = False
        if m != MODELS[-1][0]:
            para.append("\\midrule")
    return back, para


def rewrite(body_path, name, lines):
    text = open(body_path).read()
    a, b = f"% BEGIN-GENERATED {name}\n", f"% END-GENERATED {name}\n"
    i, j = text.index(a) + len(a), text.index(b)
    open(body_path, "w").write(text[:i] + "\n".join(lines) + "\n" + text[j:])


if __name__ == "__main__":
    res = sys.argv[1] if len(sys.argv) > 1 else "results"
    if len(sys.argv) > 2:
        rewrite(sys.argv[2], "pr", pr_figure(res))
        rewrite(sys.argv[2], "quarterly", quarterly_figure(res))
        main, load = exp2_rows(res)
        rewrite(sys.argv[2], "exp2main", main)
        rewrite(sys.argv[2], "exp2load", load)
        rewrite(sys.argv[2], "fleet", fleet_rows(res))
        back, para = extra_rows(res)
        rewrite(sys.argv[2], "exp2back", back)
        rewrite(sys.argv[2], "exp2para", para)
    else:
        print("\n".join(pr_figure(res) + [""] + quarterly_figure(res)))
