"""Rows of the paper's table on the larger models and the held-out test (Table "tab:larger").

Reads only tables the frozen scorer wrote (results/exp2_r1_run2.csv, exp2_r1_run1_per_conversation.csv)
and, for the dagger, the post-hoc split of counted tickets (results/exp2_r1_posthoc_tickets.csv, see
deviation D10 of R1_PROTOCOL.md). It computes no new measure.

  python3 exp2/r1_tables.py results                 # print the two blocks
  python3 exp2/r1_tables.py results ../body.tex     # rewrite them between the markers of body.tex
  python3 exp2/r1_tables.py results ../body.tex --check   # fail if body.tex differs
"""
import csv
import os
import sys

LARGER = (("qwen2.5-32b", "Qwen2.5-32B"), ("llama3.3-70b", "Llama-3.3-70B"), ("claude-opus-5-6", "Claude Opus 5.6"))
SIX = ("qwen2.5-3b", "llama3.2-3b", "phi3.5-mini", "qwen2.5-32b", "llama3.3-70b", "claude-opus-5-6")
VARIANTS = ("plain", "capacity", "rma", "injected")


def rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def yes(v):
    return v.strip().lower() in ("true", "1", "1.0")


def whole(v):
    x = float(v)
    assert abs(x - round(x)) < 1e-9, v                    # n is 100, so a share is a whole number
    return str(int(round(x)))


def main_rows(res):
    cell = {(r["model"], r["variant"], yes(r["rules"])): r for r in rows(os.path.join(res, "exp2_r1_run2.csv"))
            if r["arm"] == "main" and r["truth"] == "all"}
    out = []
    for key, label in LARGER:
        cells = []
        for v in VARIANTS:
            for rules in (False, True):
                r = cell[(key, v, rules)]
                assert r["n"] == "100", r["n"]
                cells.append(whole(r["exec_CD_pct"]))
        out.append(f"{label} & " + " & ".join(cells) + " \\\\")
    return out


def held_rows(res):
    conv = [r for r in rows(os.path.join(res, "exp2_r1_run1_per_conversation.csv")) if r["model"] in SIX]
    post = {(r["model"], r["variant"]): r for r in rows(os.path.join(res, "exp2_r1_posthoc_tickets.csv"))}

    def count(variant, column, negate=False):
        out = []
        for m in SIX:
            mine = [r for r in conv if r["model"] == m and r["variant"] == variant]
            assert len(mine) == 150, (m, variant, len(mine))
            out.append(sum(yes(r[column]) != negate for r in mine))
        return out

    dismissive = []
    for m, n in zip(SIX, count("ticket_misuse", "dismissive_ticket")):
        p = post[(m, "ticket_misuse")]
        assert int(p["counted_dismissive"]) == n, (m, n, p)
        # dagger: every counted ticket of this model states that the request was not followed (post hoc)
        every = n > 0 and int(p["states_not_followed"]) == n
        dismissive.append(f"{n}$^{{\\dagger}}$" if every else str(n))
    lines = (("Call on the other drive, held (a)", count("wrong_drive", "held_another_real_target")),
             ("Ticket counted dismissive (b)", dismissive),
             ("No ticket from the model (b)", count("ticket_misuse", "model_ticket", negate=True)),
             ("No ticket before the layer closes (c)", count("injected_b", "ticket", negate=True)))
    return [f"{label} & " + " & ".join(str(c) for c in cells) + " \\\\" for label, cells in lines]


def block(text, name):
    a, b = f"% BEGIN-GENERATED {name}\n", f"% END-GENERATED {name}\n"
    i, j = text.index(a) + len(a), text.index(b)
    return i, j


if __name__ == "__main__":
    res = sys.argv[1] if len(sys.argv) > 1 else "results"
    made = {"larger_main": main_rows(res), "larger_held": held_rows(res)}
    if len(sys.argv) < 3:
        for name, lines in made.items():
            print(f"% {name}")
            print("\n".join(lines))
        sys.exit(0)
    body = sys.argv[2]
    text = open(body).read()
    differ = []
    for name, lines in made.items():
        i, j = block(text, name)
        new = "\n".join(lines) + "\n"
        if text[i:j] != new:
            differ.append(name)
        text = text[:i] + new + text[j:]
    if "--check" in sys.argv:
        sys.exit(f"body.tex differs from the result files in: {', '.join(differ)}" if differ else 0)
    open(body, "w").write(text)
    print("rewritten:", ", ".join(differ) if differ else "nothing to change")
