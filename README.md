# Companion archive: Validation Before Commit in Storage Operations

Code, cases, model replies and result files for the paper "Validation Before Commit in Storage Operations:
What an AI Assistant May Do With a Drive-Failure Alert".

Public repository: https://github.com/divya0795/validation-before-commit-storage-ops

## What is here

| Path | Contents |
|---|---|
| `exp1/` | Experiment 1: extraction of the Backblaze archives, weekly features, the split-design comparison, the full-fleet deployment run, the operator-view analysis, the fixed follow-up and tuned-baseline checks, and the alert-accounting sensitivity check (`s7_sensitivity.py`) |
| `exp2/` | Experiment 2: the simulated storage tool interface and guard (`tools.py`), the prompt builder (`prompts.py`), the model runner (`run_models.py`), the follow-up turns for replies that only read data (`run_followup.py`), the scorer, the three added runs (`run_extra.py`, `wordings.py`, `score_extra.py`: rejections returned to the model, a planted request for a permitted tool, two further wordings of the prompt), the proposed rule scored as a policy (`score_rule.py`), and the 100 alert cases (`cases.jsonl`) |
| `results/` | Every result file the paper's tables and figures are built from, and every model reply |
| `make_figs.py` | Regenerates the two data figures as plain TikZ and can write them into `../body.tex` |
| `verify_results.py` | Prints the values behind the paper's tables and quoted numbers from `results/` |
| `PROTOCOL.md` | The exact commands, seeds, versions and run times for a full rerun |
| `DATA_AVAILABILITY.md` | Where the data and models come from and under what terms |
| `requirements.txt` | Pinned package versions |

## Check the paper against the results

This needs only Python 3 and no packages:

```
python3 verify_results.py
```

It prints the data counts, the SMART warning shares, the split-design table, the operator view, the
conversion test, the quarter-by-quarter series, the fixed follow-up and tuned-baseline checks, and the Experiment 2 tallies including the three added runs. The cells of the paper's tables
and most numbers quoted in its text appear in that output; a few quoted figures are simple arithmetic on it
(a percentage change, a yearly total).

## Rerun everything

See `PROTOCOL.md`. A full rerun downloads about 14 GB of public data, needs about 30 GB of disk, and takes
about half an hour for Experiment 1 and about a day for Experiment 2 with its added runs on an Apple M3 Pro laptop.

## Provenance

The runs whose outputs are committed here were executed by an AI coding agent on an author's laptop on
30 November and 1 December 2026, with the follow-up, tuned-baseline and added language-model runs, the alert-accounting check and the scoring of the proposed rule on 2 and 7 December 2026. The authors rerun the pipeline with `PROTOCOL.md` before submission, and the manuscript
reports the numbers from that rerun.

## Scope and limits

Experiment 2 runs real language-model outputs against a simulated tool interface. No call is executed on a
storage system. The pool described in each case is synthetic and identical across cases; the drive in each
case is a real Backblaze drive with its real SMART counters and a hashed identifier.

## Licence

Code: MIT. Result files and cases: CC BY 4.0. The cases contain values derived from the Backblaze Drive
Stats dataset; cite Backblaze as the source of that data. See `LICENSE` and `DATA_AVAILABILITY.md`.
