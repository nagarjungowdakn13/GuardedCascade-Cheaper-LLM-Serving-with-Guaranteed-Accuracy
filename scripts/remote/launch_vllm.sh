#!/usr/bin/env bash
# Launch one vLLM OpenAI-compatible server in a detached tmux session, with logs.
#
#   GC_REMOTE_DIR=... bash scripts/remote/launch_vllm.sh <stage-name> <hf-model-id> <revision> <port> [gpu_mem_frac]
#
# GPU memory is capped with --gpu-memory-utilization (default 0.45, i.e. under half the
# card). Using more than 0.5 requires explicit user approval (shared server rule), so
# this script refuses unless GC_ALLOW_OVER_HALF_GPU=1 is set.
set -euo pipefail
: "${GC_REMOTE_DIR:?set GC_REMOTE_DIR}"
name="$1"; model="$2"; rev="$3"; port="$4"; frac="${5:-0.45}"
cd "$GC_REMOTE_DIR"
# shellcheck source=env.sh
source scripts/remote/env.sh

if awk "BEGIN{exit !($frac > 0.5)}" && [ "${GC_ALLOW_OVER_HALF_GPU:-0}" != "1" ]; then
  echo "refusing gpu_mem_frac=$frac > 0.5 without GC_ALLOW_OVER_HALF_GPU=1 (ask the user first)" >&2
  exit 2
fi

session="gc-vllm-$name"
if tmux has-session -t "$session" 2>/dev/null; then
  echo "tmux session $session already running"; exit 0
fi
log="$GC_REMOTE_DIR/logs/vllm-$name-$(date -u +%Y%m%dT%H%M%SZ).log"
tmux new-session -d -s "$session" \
  "cd '$GC_REMOTE_DIR' && source scripts/remote/env.sh && \
   uv run vllm serve '$model' --revision '$rev' --served-model-name '$model' '$name' \
     --host 127.0.0.1 --port '$port' --gpu-memory-utilization '$frac' \
     --max-model-len 4096 --max-logprobs 20 --seed 0 2>&1 | tee '$log'"
echo "started $session on 127.0.0.1:$port (log: $log)"
echo "stop with: tmux kill-session -t $session   (only sessions named gc-*, which we started)"
