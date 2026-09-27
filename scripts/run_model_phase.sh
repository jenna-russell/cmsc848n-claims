#!/usr/bin/env bash
# Serve one local model, run the analysis stage (run pilot2_<preset>) and every revision method on a reference
# suite, then stop the server. Exits non-zero (and logs why) if the model cannot be served.
# Usage: scripts/run_model_phase.sh <preset> <gpu-list> <port> [reference-run]
set -uo pipefail
preset=${1:?preset}; gpus=${2:?gpus}; port=${3:?port}; ref=${4:-pilot2_luna}
repo=$(cd "$(dirname "$0")/.." && pwd); cd "$repo"
mkdir -p runs/logs; log=runs/logs/phase_$preset.log
echo "$(date +%T) start $preset on GPUs $gpus" >> "$log"

scripts/serve_vllm.sh "$preset" "$gpus" "$port" > "runs/logs/vllm_$preset.log" 2>&1 &
server=$!
until curl -sf "localhost:$port/v1/models" > /dev/null; do
  if ! kill -0 "$server" 2> /dev/null; then
    echo "$(date +%T) $preset: server exited before becoming ready (see runs/logs/vllm_$preset.log)" >> "$log"
    exit 1
  fi
  sleep 10
done
echo "$(date +%T) $preset: server ready" >> "$log"

url="http://localhost:$port/v1"
uv run -q claimrev analyze --run "pilot2_$preset" --agent "react:$preset@$url" --workers 4 >> "$log" 2>&1
uv run -q claimrev revise --run "$ref" --workers 48 \
  --method "critique:$preset@$url" --method "agent:react:$preset@$url" \
  --method "notrace:react:$preset@$url" --method "rerun:react:$preset@$url" >> "$log" 2>&1
echo "$(date +%T) $preset: done" >> "$log"
kill "$server"; wait "$server" 2> /dev/null
