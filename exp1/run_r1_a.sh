#!/bin/bash
# Revision after the first review, part A: rerun two existing steps with the corrected average precision.
#
#   s2_splits.py   the split-design comparison (Table 2), five seeds. It now writes the corrected average
#                  precision (ap, ap_2025) beside the submitted one (ap_submitted, ap_2025_submitted).
#   s6_tuned.py    the tuned baselines; its grid point is chosen by validation average precision.
#
# The files of release v1.0.0 are kept as *_submitted.* so the two can be compared. Each step is skipped
# when its marker in the log folder exists, so the script can be started again after a stop.
#
# Layout (default root ~/idea609): venv/, data/features, data/scores, companion/, logs/.
# Usage: nohup caffeinate -s -i bash run_r1_a.sh > ~/idea609/logs/a.out 2>&1 &
set -u
ROOT=${IDEA609_ROOT:-$HOME/idea609}
PY=$ROOT/venv/bin/python
FEAT=$ROOT/data/features
OUT=$ROOT/companion/results
LOG=$ROOT/logs
# The committed results were produced on a 12-core machine. Gradient boosting sums gradients in
# per-thread chunks, so the thread count is fixed here to keep the arithmetic the same on any machine.
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-12}
mkdir -p "$LOG"
cd "$ROOT/companion/exp1" || exit 1

{ date; sw_vers; sysctl -n machdep.cpu.brand_string hw.ncpu hw.memsize; echo "OMP_NUM_THREADS=$OMP_NUM_THREADS";
  "$PY" -c 'import sys, numpy, pandas, sklearn, scipy, pyarrow, joblib, threadpoolctl as t
print(sys.version); print("numpy", numpy.__version__, "pandas", pandas.__version__, "scikit-learn", sklearn.__version__, "scipy", scipy.__version__, "pyarrow", pyarrow.__version__, "joblib", joblib.__version__, "threadpoolctl", t.__version__)'
  shasum -a 256 "$FEAT/pool.parquet" "$ROOT"/data/scores/*.parquet; } > "$LOG/env_a.txt" 2>&1

for f in exp1_split_designs_runs.csv exp1_split_designs_summary.csv exp1_tuned.json; do
  base=${f%.*}; ext=${f##*.}
  [ -f "$OUT/${base}_submitted.$ext" ] || cp "$OUT/$f" "$OUT/${base}_submitted.$ext"
done

step() {
  name=$1; shift
  if [ -f "$LOG/$name.done" ]; then echo "$(date '+%F %T') $name: already done" >> "$LOG/driver_a.log"; return 0; fi
  echo "$(date '+%F %T') $name: start" >> "$LOG/driver_a.log"
  if "$@" > "$LOG/$name.log" 2>&1; then
    touch "$LOG/$name.done"; echo "$(date '+%F %T') $name: DONE" >> "$LOG/driver_a.log"
  else
    echo "$(date '+%F %T') $name: FAILED (see $LOG/$name.log)" >> "$LOG/driver_a.log"; return 1
  fi
}

step a1_s2_splits "$PY" s2_splits.py --features "$FEAT" --out "$OUT" --seeds 5 || exit 1
step a2_s6_tuned "$PY" s6_tuned.py --features "$FEAT" --out "$OUT" || exit 1
echo "$(date '+%F %T') part A end" >> "$LOG/driver_a.log"
