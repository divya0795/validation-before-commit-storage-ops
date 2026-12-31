#!/bin/bash
# Revision after the first review, part B: the new Experiment 1 runs that train models.
#
#   b1  r1_pools.py       five independent 2% samples of the negative rows (sample 0 = the original pool)
#   b2  r1_splits.py      four split designs x three models x five samples x five seeds, as designed and
#                         with matched training sizes
#   b3  r1_fleet.py       every drive scored on every Monday with every score kept; adds the predictor
#                         that has the drive model as a feature
#   b4  r1_deploy_var.py  the 2025 full-fleet alert figures for every sample and seed
#
# It waits for part A (run_r1_a.sh) to end, and for any Python job of another session on the machine to
# be gone at two checks ten minutes apart, before it starts. Each step is skipped when its marker in the
# log folder exists, and steps b2 and b4 also resume inside themselves.
#
# Usage: nohup caffeinate -s -i bash run_r1_b.sh > ~/idea609/logs/b.out 2>&1 &
set -u
ROOT=${IDEA609_ROOT:-$HOME/idea609}
PY=$ROOT/venv/bin/python
FEAT=$ROOT/data/features
OUT=$ROOT/companion/results
LOG=$ROOT/logs
WORK=$ROOT/work
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-12}      # as in part A: the thread count of the submitted run
mkdir -p "$LOG" "$WORK"
cd "$ROOT/companion/exp1" || exit 1
say() { echo "$(date '+%F %T') $*" >> "$LOG/driver_b.log"; }

say "waiting for part A"
while pgrep -f '[r]un_r1_a.sh' > /dev/null; do sleep 30; done
if ! grep -q "part A end" "$LOG/driver_a.log" 2>/dev/null; then say "part A did not finish; stopping"; exit 1; fi
clear_polls=0
while [ $clear_polls -lt 2 ]; do
  if ps -Ao command | grep -i '[p]ython' | grep -v "$ROOT" > /dev/null; then
    clear_polls=0; say "another Python job is running; waiting"; sleep 600
  else
    clear_polls=$((clear_polls + 1)); [ $clear_polls -lt 2 ] && sleep 20
  fi
done

step() {
  name=$1; shift
  if [ -f "$LOG/$name.done" ]; then say "$name: already done"; return 0; fi
  say "$name: start"
  if "$@" >> "$LOG/$name.log" 2>&1; then touch "$LOG/$name.done"; say "$name: DONE"
  else say "$name: FAILED (see $LOG/$name.log)"; return 1; fi
}

step b1_pools "$PY" r1_pools.py --features "$FEAT" --samples 5 || exit 1
step b2_splits "$PY" r1_splits.py --features "$FEAT" --work "$WORK/r1_splits" --out "$OUT" --samples 5 --seeds 5 || exit 1
step b3_fleet "$PY" r1_fleet.py --features "$FEAT" --out "$OUT" || exit 1
step b4_deploy_var "$PY" r1_deploy_var.py --features "$FEAT" --work "$WORK/r1_deploy" --out "$OUT" --samples 5 --seeds 5 || exit 1
say "part B end"
