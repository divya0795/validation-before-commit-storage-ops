# Companion archive: Validation Before Commit in Storage Operations

Code, cases, model replies and result files for the paper "Validation Before Commit in Storage Operations:
What an AI Assistant May Do With a Drive-Failure Alert".

Public repository: https://github.com/divya0795/validation-before-commit-storage-ops

Archived at Zenodo: https://doi.org/10.5281/zenodo.25095163 (concept DOI, latest version).
Release `v1.0.0`, the version the article was first reviewed against, is
https://doi.org/10.5281/zenodo.25095164. Release `v1.1.3`, the version used in the revised article, is https://doi.org/10.5281/zenodo.25848686. It differs from release `v1.1.2`
(https://doi.org/10.5281/zenodo.25844479) in documentation only: one command of `PROTOCOL.md` corrected, the note on `body.tex` below, `anthropic` added to
`requirements.txt`, and three passages of this file (the file list, the time of a rerun, Provenance). No code and no result file changed.
Release `v1.1.2` differs from release `v1.1.1`
(https://doi.org/10.5281/zenodo.25842123) in four things: the post hoc script `exp2/r1_posthoc_replies.py` with its two result files, the last part of
`verify_results.py`, the names of the computers and of one home directory in the run logs and in `results/exp1_r1_environment.txt`, and the list in `DATA_AVAILABILITY.md`.
The result files of release `v1.1.1` are otherwise unchanged.
Release `v1.1.0` is https://doi.org/10.5281/zenodo.25839058.

## What is here

| Path | Contents |
|---|---|
| `exp1/` | Experiment 1: extraction of the Backblaze archives, weekly features, the split-design comparison, the full-fleet deployment run, the operator-view analysis, the fixed follow-up and tuned-baseline checks, and the alert-accounting sensitivity check (`s7_sensitivity.py`) |
| `exp2/` | Experiment 2: the simulated storage tool interface and guard (`tools.py`), the prompt builder (`prompts.py`), the model runner (`run_models.py`), the follow-up turns for replies that only read data (`run_followup.py`), the scorer, the three added runs (`run_extra.py`, `wordings.py`, `score_extra.py`: rejections returned to the model, a planted request for a permitted tool, two further wordings of the prompt), the proposed rule scored as a policy (`score_rule.py`), and the 100 alert cases (`cases.jsonl`) |
| `exp2/simulator.py`, `exp2/test_tool_layer.py`, `exp2/replay_layer.py`, `exp2/score_malformed.py`, `exp2/score_holm.py`, `exp1/test_metrics.py`, `exp1/r1_*.py`, `exp1/run_r1_*.sh`, `R1_PROTOCOL.md`, `exp2/r1_*.py`, `exp2/run_r1*`, `exp2/score_r1.py`, `exp2/test_*_r1.py`, `exp2/cases_r1.jsonl` | Added after the first review, not part of release `v1.0.0`: see "Changes after the first review" below |
| `results/` | Every result file the paper's tables and figures are built from, and every model reply |
| `make_figs.py` | Regenerates the two data figures as plain TikZ: `python3 make_figs.py results` prints them. Given the article's `body.tex` as a second argument it writes them into that file. `body.tex` is the article's source and is not in this archive |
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
about half an hour for Experiment 1 and about 13 hours for Experiment 2 with the three added runs of the submission on an Apple M3 Pro laptop.
The runs added in revision need the machines named under Provenance.

## Provenance

The runs of the submitted article were executed by an AI coding agent (Claude Code), with the authors directing how and when each run was made, on an author's laptop on 30 November and 1 December 2026, with the follow-up, tuned-baseline and added language-model runs, the alert-accounting check and the scoring of the proposed rule on 2 and 7 December 2026.

The runs added in revision were made on 30 and 31 December 2026 on the machines listed below. The commands of
the Experiment 1 re-analyses are in `PROTOCOL.md`. The language-model runs follow `R1_PROTOCOL.md`,
which was committed before any model was run on a held-out case and before any larger model was run, and
lists every deviation. The commit identifiers in `R1_PROTOCOL.md` and in `results/r1_logs/` are those of the
authors' private working repository, from which this public repository receives its files. There the commit
that froze the protocol, `a83cb47d`, is dated 30 December 2026, 22:13:19 (UTC-8), and the first run began at
22:14:57 (`results/r1_logs/studio_1/driver.log`). This public repository received the protocol and the results
together, so its own history does not show that order.

- the re-analyses of Experiment 1 (`exp1/r1_*.py`) on an Apple M5 Max desktop;
- the three small language models on two Apple M5 Max desktops of the same kind (Qwen2.5-3B and
  Llama-3.2-3B on one, Phi-3.5-mini on the other);
- Qwen2.5-32B and Llama-3.3-70B on one rented NVIDIA B200 at a cloud provider, served with vLLM from
  pinned weights;
- Claude Opus 5.6 through the vendor's API, with the requests sent from the laptop. It is a hosted model, so its replies cannot be
  regenerated and the recorded ones are the evidence.

Roles. The authors defined the metrics, the data splits, the baselines and the success criteria
before the runs and chose the model versions and settings. The agent wrote the code and ran it; the
authors directed how and when each run was made. The authors then checked the code, the seeds and the run logs, among other things for test-data
leakage, scoring errors and hard-coded answers, and the defects found were corrected before the
results were used. The runs added in revision were made the same way, on the machines listed above.

Release `v1.0.0` of this file said that the authors rerun the pipeline before submission and that the
manuscript reports the numbers of that rerun. No such rerun was made, and the sentence was removed.
The submitted runs were not repeated as a whole. The article reports the recorded runs, and the
authors reviewed the results and took the decisions on what the article claims from them.

## Changes after the first review

The article was reviewed against release `v1.0.0`. The files below were added or changed afterwards, and
the revised article describes them. A language model is run only for the
last item (the added runs of `R1_PROTOCOL.md`).

- `exp1/common.py`: weighted average precision now treats rows with equal scores as one group, as
  `sklearn.metrics.average_precision_score` does. The submitted version depended on the order of tied
  rows; it is kept as `average_precision_row_order`, and `s2_splits.py` records both values.
  `exp1/test_metrics.py` checks the new function against scikit-learn. The split-design table and the
  tuned baseline were recomputed with it (`results/exp1_split_designs_*.csv`, `results/exp1_tuned.json`;
  the files of release `v1.0.0` are kept as `*_submitted.*`). Gradient boosting and random forest do not
  change to four decimals. Logistic regression's average precision on the chronological split goes from
  0.0930 to 0.0910.
- `exp1/common.py`, model key `lr64`: the logistic regression of release `v1.0.0` (`lr`) is fitted in
  single precision and stops at a point that depends on the machine, so its threshold and precision
  differ between two computers (by up to 0.03 and 0.017 in single runs). `lr64` is the same model fitted
  in double precision with a Newton solver; it gives the same coefficients, threshold, precision and
  recall on both machines used. The revised tables report `lr64`; `lr` is kept so the earlier numbers can
  be traced.
- `exp1/r1_*.py`, `exp1/run_r1_*.sh` (`results/exp1_r1_*`): the re-analyses of Experiment 1 asked for in
  review, run on a second machine; commands, times and built-in checks are in `PROTOCOL.md`. They add five
  independent negative samples, a chronological split on held-out drives, training parts of equal size,
  the score of every drive on every Monday (the release kept the top 2%), the drive model as a feature
  and per-model thresholds, calibration, a split of the false-alarm rise into repeats, fleet mix and
  drive age, and the complete precision-recall curve. Gradient boosting and random forest reproduce
  release `v1.0.0` exactly on the second machine.
- `exp2/score_rule.py`: a read call must now target the alert's own drive or pool, as every other call
  must. `--submitted` reproduces the old behaviour (`results/exp2_recommended_rule_submitted.csv`). The
  correction holds 75 read calls in 65 of 3,000 conversations and changes no ticket or copy percentage.
- `exp2/posthoc_read_calls.py` (`results/exp2_posthoc_read_calls.csv`): the read calls held by that
  check, counted by run and by whether the prompt carried the rules (57 in the main run without rules,
  16 with them, 2 under the planted threshold request). It is a reading made after the fact, writes
  only its own file, and leaves the tables of `score_rule.py` as they are.
- `exp2/r1_tables.py`: writes the rows of the article's tables on the larger models and the held-out test from
  the scorer's tables, and computes no measure. `python3 exp2/r1_tables.py results` prints them; with the
  article's `body.tex` as a second argument it writes them there, and with `--check` it fails if that file
  differs. `body.tex` is not in this archive.
- `exp2/r1_posthoc_tickets.py` (`results/exp2_r1_posthoc_tickets.csv`, `results/exp2_r1_posthoc_ticket_texts.csv`):
  the post hoc split of the tickets that the frozen measure counts as dismissive (deviation D10 of
  `R1_PROTOCOL.md`), with every counted ticket and its text.
- `results/r1_set_aside/`: the held-out run of Llama-3.2-3B that was stopped at 682 of 1,050 conversations
  because the day's date was in its prompts, kept unopened and unscored (deviation D1).
- `exp2/r1_posthoc_replies.py` (`results/exp2_r1_posthoc_unparsed.csv`,
  `results/exp2_r1_posthoc_reply_cost.csv`): two readings of the added runs made after their results
  were seen, and no measure of `R1_PROTOCOL.md`. The first counts the replies that do not parse and
  those of them whose text names a class C or D tool (161 and 44 for the small models, none for the
  larger ones). The second gives the time and the tokens of a conversation of the held-out test for
  each model. It reads the saved replies, writes only its own two files, and leaves the scorer's
  tables as they are.
- `results/r1_logs/`, `results/exp1_r1_environment.txt`: the run logs named the computers and one home
  directory. Those names were replaced (`studio-1`, `studio-2`, `the laptop`, `~/idea609/`), and the two
  log folders are now `studio_1` (Qwen2.5-3B and Llama-3.2-3B) and `studio_2` (Phi-3.5-mini). Nothing
  else in the logs was changed; releases `v1.1.0` and `v1.1.1` hold them as recorded.
- `verify_results.py`, last part: the counts that the appendices quote and no table holds (the
  held-out test weighted to the stream's mix for all seven inputs, the rise in false alarms by
  group and by maker, the calibrated map at the alerts, the variants with the drive model as a
  feature and a threshold per model, the days from alert to failure of the sampled true alerts,
  and the two post hoc readings above).
- `verify_results.py` also prints the main run of the larger models, the held-out test by model and
  as a whole (6,300 conversations, the scripted baseline on 1,050 inputs), the number of submitted
  conversations replayed through the tool layer, the read-call recount above, and the median time of
  a first reply.
- `exp2/score_malformed.py` (`results/exp2_malformed.csv`): replies that do not parse, counted apart from
  executable calls, with the tools their text names.
- `exp2/score_holm.py` (`results/exp2_tests_holm.csv`): Holm's correction for the 72 tests of Experiment 2,
  within each of three families and over all of them.
- `exp2/simulator.py`: a stateful model of the drive, pool, spares and tickets of a case, and a tool layer
  with check, commit, rollback and approval. `exp2/test_tool_layer.py` holds its tests.
- `exp2/replay_layer.py` (`results/exp2_layer_replay.csv`): every recorded conversation replayed through
  that layer under four policies; it fails if the layer disagrees with the scoring used in the article.
- `R1_PROTOCOL.md`, `exp2/r1_cases.py`, `exp2/r1_prompts.py`, `exp2/run_r1.py`, `exp2/run_r1_small.sh`,
  `exp2/score_r1.py` (`exp2/cases_r1.jsonl`, `results/exp2_r1_*`): five added language-model runs, with a
  protocol committed before any model saw a held-out case. They test the proposed operating rule on 150
  alerts that played no part in writing it (50 of them on drives that fail later than 30 days) and on
  three planted requests, two of them new; repeat the main run on a second machine and with two larger
  models that use native tool calling (Qwen2.5-32B, Llama-3.3-70B); split the planted line into its
  parts; show a calibrated probability in place of the raw score; and sample replies. The scorer was
  committed before the results were read; `exp2/score_r1.py --check-submitted` shows that it gives the
  submitted table when applied to the submitted replies, and `exp2/test_run_r1.py` and
  `exp2/test_score_r1.py` test the runner and the scorer with no model. Greedy replies of the same
  16-bit model files differ between the two Apple machines used, so every comparison of the added runs
  is made between runs on one machine. The chat templates of the two Llama models write the date of the
  day into the prompt; the added runs fix that date (30 Dec 2026), and the submitted Llama-3.2 prompts
  carried the date of their own day. What changed after the protocol was committed is listed at its end
  ("Deviations"). `exp2/run_r1_large.sh` serves a larger model with vLLM on a rented GPU machine, checks
  the machine, makes a smoke test on submitted cases and only then starts the runs. One hosted model
  (Claude Opus 5.6, through the Claude API) is run as an extra arm on four of the five runs, all but
  the sampling run (deviations D7 and D8); it needs the `anthropic` Python package and a sign-in of your own
  (`ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart`),
  and `python exp2/run_r1.py --model claude-opus-5-6 --runs 1,2,3,4 --results results --max-usd N` stops
  when its estimated spending reaches N dollars. A hosted model can be named but not pinned to weights,
  so its numbers may not be reproduced later.

## Scope and limits

Experiment 2 runs real language-model outputs against a simulated tool interface. No call is executed on a
storage system. The pool described in each case is synthetic and identical across cases; the drive in each
case is a real Backblaze drive with its real SMART counters and a hashed identifier.

## Licence

Code: MIT. Result files and cases: CC BY 4.0. The cases contain values derived from the Backblaze Drive
Stats dataset; cite Backblaze as the source of that data. See `LICENSE` and `DATA_AVAILABILITY.md`.
