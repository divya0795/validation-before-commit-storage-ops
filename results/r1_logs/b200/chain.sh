#!/usr/bin/env bash
# Starts the second larger model when the first script (pid given) has ended with status 0.
cd ~/idea609_r1/exp2 || exit 1
while kill -0 "$1" 2>/dev/null; do sleep 20; done
if grep -q "end (status 0)" ../logs_r1/qwen.out; then
    bash run_r1_large.sh llama3.3-70b > ../logs_r1/llama.out 2>&1
else
    echo "$(date '+%F %T') the first model did not end with status 0; the second was not started" > ../logs_r1/llama.out
fi
