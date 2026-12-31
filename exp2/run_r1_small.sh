#!/bin/zsh
# Revision step 4: the five added runs for the three small models, one model after another, on the
# machine that holds the converted models. Each run resumes where it stopped, so the script can be
# started again after an interruption. Design: ../R1_PROTOCOL.md.
#
# Usage: nohup caffeinate -s -i zsh run_r1_small.sh >> ~/idea609/logs/r1/driver.log 2>&1 &
# R1_MODELS names the models to run when the three are divided over two machines, for example
#        R1_MODELS="phi3.5-mini" nohup caffeinate -s -i zsh run_r1_small.sh >> ~/idea609/logs/r1/driver.log 2>&1 &
# All five runs of one model are made on one machine.
set -u
ROOT=${IDEA609:-$HOME/idea609}
PY=$ROOT/venv/bin/python
LOG=$ROOT/logs/r1
mkdir -p $LOG $ROOT/companion/results
cd $ROOT/companion/exp2 || exit 1

others() {      # Python processes on the machine (none of ours runs when this is called)
    ps -axo comm= | grep -ci "ython"
}
wait_idle() {   # another job has the machine: wait until two checks a minute apart find none
    while true; do
        if [ "$(others)" = "0" ]; then
            sleep 60
            [ "$(others)" = "0" ] && return
        fi
        echo "$(date '+%F %T') another Python job is running; waiting"
        sleep 600
    done
}

LIST=${R1_MODELS:-qwen2.5-3b llama3.2-3b phi3.5-mini}
echo "$(date '+%F %T') start on $(hostname -s), commit $(cat $ROOT/companion/COMMIT 2>/dev/null), models: $LIST"
for m in ${=LIST}; do
    wait_idle
    echo "$(date '+%F %T') $m begin"
    $PY run_r1.py --model $m --runs 1,2,3,4,5 --models-dir $ROOT/models --results ../results >> $LOG/run_$m.log 2>&1
    st=$?
    echo "$(date '+%F %T') $m end (status $st)"
    if [ $st -ne 0 ]; then
        echo "$(date '+%F %T') FAILED at $m"
        exit 1
    fi
done
wc -l ../results/exp2_r1_run*.jsonl | grep -v meta
echo "$(date '+%F %T') models end (status 0): $LIST"
