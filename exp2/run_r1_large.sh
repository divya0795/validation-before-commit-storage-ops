#!/usr/bin/env bash
# Revision step 4: the five added runs for one larger model, on a rented GPU machine (Linux).
# It serves the model with vLLM on the machine's own loopback address (no key, nothing exposed), makes
# the smoke test on submitted cases, and starts the runs only if the smoke test passes. Each run resumes
# where it stopped, so the script can be started again. Design: ../R1_PROTOCOL.md, section 6.
#
# Needs:  Linux with Python 3.11 to 3.14 (Ubuntu 24.04 has 3.12; Ubuntu 22.04 has 3.10, too old for this
#         vLLM), an NVIDIA driver recent enough for CUDA 13, and 300 GB of free disk for the weights.
# Once:   sudo apt-get install -y python3.12-venv python3.12-dev     (the headers are needed by PyTorch's compiler)
#         python3 -m venv ~/venv && ~/venv/bin/pip install -U pip && \
#         ~/venv/bin/pip install vllm==0.36.0 pandas --extra-index-url https://download.pytorch.org/whl/cu130
#         ~/venv/bin/vllm download-kernels      (saves minutes of kernel compilation at the first start)
# Check:  bash run_r1_large.sh qwen2.5-32b check        (the checks below, nothing served, nothing run)
# Usage:  nohup bash run_r1_large.sh qwen2.5-32b > qwen.out 2>&1 &
#         nohup bash run_r1_large.sh llama3.3-70b > llama.out 2>&1 &      (after the first has ended)
# If the Llama smoke test fails because tool calls are left as text, pass vLLM's own template:
#         LLAMA_TEMPLATE=/path/to/tool_chat_template_llama3.1_json.jinja bash run_r1_large.sh llama3.3-70b
# and record it under "Deviations" in R1_PROTOCOL.md.
set -u
KEY=${1:?model key: qwen2.5-32b or llama3.3-70b}
PY=${PY:-$HOME/venv/bin/python}
VLLM=${VLLM:-$HOME/venv/bin/vllm}
GPUS=${GPUS:-$(nvidia-smi -L | wc -l | tr -d ' ')}
PORT=${PORT:-8000}
HERE=$(cd "$(dirname "$0")" && pwd)
LOG=$HERE/../logs_r1
mkdir -p "$LOG" "$HERE/../results"
EXTRA=()
case $KEY in
    qwen2.5-32b)  REPO=Qwen/Qwen2.5-32B-Instruct; REV=5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd; PARSER=hermes
                  NEED_GPU_GB=75; NEED_DISK_GB=80 ;;
    llama3.3-70b) REPO=unsloth/Llama-3.3-70B-Instruct; REV=99cd0d2c829e92a67c844f9144c2509632e5c87f
                  PARSER=llama3_json; NEED_GPU_GB=160; NEED_DISK_GB=160
                  [ -n "${LLAMA_TEMPLATE:-}" ] && EXTRA=(--chat-template "$LLAMA_TEMPLATE") ;;
    *) echo "unknown model key $KEY"; exit 2 ;;
esac
stamp() { date '+%F %T'; }

# ---- checks before anything is served ---------------------------------------------------------------------
fail() { echo "$(stamp) $KEY: CHECK FAILED: $*"; exit 3; }
[ -x "$PY" ] || fail "no Python at $PY (set PY)"
[ -x "$VLLM" ] || fail "no vllm at $VLLM (set VLLM)"
"$PY" -c 'import sys; sys.exit(0 if (3, 11) <= sys.version_info[:2] <= (3, 14) else 1)' \
    || fail "Python $("$PY" -V 2>&1) is outside 3.11 to 3.14"
VER=$("$PY" -c 'from importlib.metadata import version; print(version("vllm"))' 2>/dev/null)
[ "$VER" = "0.36.0" ] || fail "vllm ${VER:-is not installed}; the protocol pins 0.36.0"
"$PY" -c 'import pandas' 2>/dev/null || fail "pandas is not installed (the runner imports the submitted scorer)"
[ "$GPUS" -ge 1 ] 2>/dev/null || fail "no GPU listed by nvidia-smi"
case $GPUS in 1|2|4|8) ;; *) fail "$GPUS GPUs: the weights are split over 1, 2, 4 or 8 (set GPUS)" ;; esac
GPU_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n "$GPUS" | awk '{s += $1} END {print s + 0}')
[ "$GPU_MB" -ge $((NEED_GPU_GB * 1000)) ] || fail "$((GPU_MB / 1000)) GB of GPU memory on $GPUS GPUs; $KEY needs about $NEED_GPU_GB GB"
CACHE=${HF_HOME:-$HOME/.cache/huggingface}
mkdir -p "$CACHE"
if ! ls "$CACHE"/hub/models--"${REPO/\//--}"/snapshots/"$REV"/*.safetensors > /dev/null 2>&1; then
    FREE_GB=$(df -Pk "$CACHE" | awk 'NR == 2 {print int($4 / 1048576)}')
    [ "$FREE_GB" -ge "$NEED_DISK_GB" ] || fail "$FREE_GB GB free under $CACHE; the weights of $KEY need about $NEED_DISK_GB GB"
fi
if curl -s -o /dev/null "http://127.0.0.1:$PORT/health"; then fail "port $PORT is already in use"; fi
"$PY" - "$HERE" <<'CHECK' || fail "the files of the runs are not as committed"
import hashlib, os, sys
here = sys.argv[1]
want = {"cases.jsonl": "d944229a92f80df6e9a0c6de715a6f7e46fed71e",
        "cases_r1.jsonl": "d74536b170b73a169f2afa877a66f7cf1716b444"}
for name, sha in want.items():
    got = hashlib.sha1(open(os.path.join(here, name), "rb").read()).hexdigest()
    if got != sha:
        sys.exit(f"{name}: sha1 {got}, expected {sha}")
if not os.path.exists(os.path.join(here, "..", "results", "exp1_r1_calibration_pooled.json")):
    sys.exit("results/exp1_r1_calibration_pooled.json is missing")
CHECK
DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n 1)
echo "$(stamp) $KEY: checks passed (Python $("$PY" -V 2>&1 | cut -d' ' -f2), vllm $VER, $GPUS GPUs with $((GPU_MB / 1000)) GB, driver $DRIVER)"
[ "${2:-}" = "check" ] && exit 0

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv > "$LOG/gpu_$KEY.txt"
"$PY" -m pip freeze > "$LOG/pip_freeze_$KEY.txt" 2>/dev/null
echo "$(stamp) $KEY: serving $REPO at $REV on $GPUS GPUs, parser $PARSER ${EXTRA[*]:-}"
"$VLLM" serve "$REPO" --revision "$REV" --tokenizer-revision "$REV" --served-model-name "$KEY" --dtype bfloat16 \
    --tensor-parallel-size "$GPUS" --max-model-len 8192 --generation-config vllm \
    --enable-auto-tool-choice --tool-call-parser "$PARSER" ${EXTRA[@]+"${EXTRA[@]}"} \
    --host 127.0.0.1 --port "$PORT" --seed 0 > "$LOG/vllm_$KEY.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null' EXIT

ready=0
for _ in $(seq 1 1080); do                      # up to three hours: the weights are downloaded first
    if curl -sf "http://127.0.0.1:$PORT/health" > /dev/null; then ready=1; break; fi
    if ! kill -0 $SERVER 2>/dev/null; then break; fi
    sleep 10
done
if [ $ready -ne 1 ]; then
    echo "$(stamp) $KEY: the server did not come up; last lines of $LOG/vllm_$KEY.log:"
    tail -30 "$LOG/vllm_$KEY.log"
    exit 1
fi
echo "$(stamp) $KEY: server ready"

cd "$HERE" || exit 1
URL=http://127.0.0.1:$PORT/v1
if ! "$PY" run_r1.py --model "$KEY" --runs 1,2,3,4,5 --base-url "$URL" --results ../results \
        --preflight --preflight-n 7 > "$LOG/smoke_$KEY.log" 2>&1; then
    echo "$(stamp) $KEY: smoke test FAILED, no run started; see $LOG/smoke_$KEY.log"
    tail -3 "$LOG/smoke_$KEY.log"
    exit 1
fi
echo "$(stamp) $KEY: $(tail -1 "$LOG/smoke_$KEY.log")"

"$PY" run_r1.py --model "$KEY" --runs 1,2,3,4,5 --base-url "$URL" --results ../results >> "$LOG/run_$KEY.log" 2>&1
st=$?
wc -l ../results/exp2_r1_run*_"$KEY".jsonl
echo "$(stamp) $KEY: end (status $st)"
exit $st
