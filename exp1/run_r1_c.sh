#!/bin/bash
# Revision after the first review, part C: analyses of the every-row scores written by part B.
# No model is trained here.
#
#   c1  r1_model_feature.py   drive model as a feature, thresholds per drive model
#   c2  r1_calibration.py     the scores as probabilities, and two corrections
#   c3  r1_drift.py           the false-alarm rise split into repeats, drive-model mix and drive age
#   c4  r1_pr_curve.py        the complete precision-recall curve
#   c5  r1_lr64_tables.py     the deployment figures of the double-precision logistic regression, which
#                             replaces the submitted one in the revised tables
#
# It waits for part B (run_r1_b.sh) to end. Each step is skipped when its marker in the log folder exists.
# Usage: nohup caffeinate -s -i bash run_r1_c.sh > ~/idea609/logs/c.out 2>&1 &
set -u
ROOT=${IDEA609_ROOT:-$HOME/idea609}
PY=$ROOT/venv/bin/python
FEAT=$ROOT/data/features
OUT=$ROOT/companion/results
LOG=$ROOT/logs
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-12}
cd "$ROOT/companion/exp1" || exit 1
say() { echo "$(date '+%F %T') $*" >> "$LOG/driver_c.log"; }

say "waiting for part B"
while pgrep -f '[r]un_r1_b.sh' > /dev/null; do sleep 30; done
if ! grep -q "part B end" "$LOG/driver_b.log" 2>/dev/null; then say "part B did not finish; stopping"; exit 1; fi

step() {
  name=$1; shift
  if [ -f "$LOG/$name.done" ]; then say "$name: already done"; return 0; fi
  say "$name: start"
  if "$@" > "$LOG/$name.log" 2>&1; then touch "$LOG/$name.done"; say "$name: DONE"
  else say "$name: FAILED (see $LOG/$name.log)"; return 1; fi
}

status=0
step c1_model_feature "$PY" r1_model_feature.py --features "$FEAT" --out "$OUT" || status=1
step c2_calibration "$PY" r1_calibration.py --features "$FEAT" --out "$OUT" || status=1
step c3_drift "$PY" r1_drift.py --features "$FEAT" --out "$OUT" || status=1
step c4_pr_curve "$PY" r1_pr_curve.py --features "$FEAT" --out "$OUT" || status=1
step c5_lr64_tables "$PY" r1_lr64_tables.py --features "$FEAT" --out "$OUT" || status=1
say "part C end (status $status)"
exit $status
