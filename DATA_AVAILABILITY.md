# Data availability

## Drive data

Backblaze Drive Stats, quarterly archives 2024 Q1 to 2026 Q3, from
https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data (opened 30 November 2026).
Direct file pattern: `https://f001.backblazeb2.com/file/Backblaze-Hard-Drive-Data/data_Q<n>_<year>.zip`.

Backblaze's terms on that page: cite Backblaze as the source, accept sole responsibility for how the data is
used, derivative works may be sold, the data itself may not be sold. This archive does not redistribute the
dataset. It contains derived aggregates in `results/` and, in `exp2/cases.jsonl` and `exp2/cases_r1.jsonl`,
the SMART counters of 100 and 150 drives with hashed identifiers.

## Models

Open-weight models from Hugging Face at the revisions listed in `PROTOCOL.md`: Qwen2.5-3B-Instruct (Qwen
Research licence), Llama-3.2-3B-Instruct (Llama 3.2 Community License), Phi-3.5-mini-instruct (licence on its model card). The
weights are not redistributed here.

The runs added in revision use two larger open-weight models at the revisions listed in `R1_PROTOCOL.md`,
`Qwen/Qwen2.5-32B-Instruct` and `unsloth/Llama-3.3-70B-Instruct` (licences on their model cards), and one
hosted model, Claude Opus 5.6, through its vendor's API. A hosted model can be named but not pinned to
weights: its replies cannot be regenerated, and the recorded ones are the evidence.

## What this archive releases

All code, the 100 cases, all 5,373 model replies (2,400 first replies and 312 follow-up turns of the main run, and 2,661 replies of the three added runs), and every result file behind the paper's tables and
figures. For the revision it also releases the 150 held-out cases, the protocol of the added language-model
runs with its dated deviations (`R1_PROTOCOL.md`), every reply of the 19,000 conversations of those runs
(`results/exp2_r1_run*_*.jsonl`), their run logs, and the result files of the Experiment 1 re-analyses
(`results/exp1_r1_*`). Intermediate tables (weekly snapshots, feature tables, score tables; about 3 GB) are regenerated
by the commands in `PROTOCOL.md` and are not stored.

## Public repository and persistent identifier

Public repository: https://github.com/divya0795/validation-before-commit-storage-ops

Archived at Zenodo. Concept DOI (always resolves to the latest version):
https://doi.org/10.5281/zenodo.25095163

Version `v1.0.0`, the version the article was first reviewed against: https://doi.org/10.5281/zenodo.25095164

Version `v1.1.0`: https://doi.org/10.5281/zenodo.25839058

Version `v1.1.1`: https://doi.org/10.5281/zenodo.25842123

Version `v1.1.2`: https://doi.org/10.5281/zenodo.25844479. It adds to `v1.1.1` the post hoc script `exp2/r1_posthoc_replies.py` with its two result files and the last part of `verify_results.py`, and it replaces the names of the computers in the run logs.

Version `v1.1.3`, the version used in the revised article: https://doi.org/10.5281/zenodo.25848686. It differs from `v1.1.2` in documentation only (`PROTOCOL.md`, `README.md`, `requirements.txt`).
