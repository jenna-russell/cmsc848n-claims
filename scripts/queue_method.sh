#!/usr/bin/env bash
# RQ2 (dependency-graph method) and RQ3 (ablations) for one model, against its running vLLM server. Resumable.
# Usage: scripts/queue_method.sh <preset> <port>
set -u
cd "$(dirname "$0")/.."
preset=$1; port=$2
until curl -sf "localhost:$port/v1/models" > /dev/null; do sleep 30; done
E="$preset@http://localhost:$port/v1"
log=runs/logs/queue_method_$preset.log
R=(uv run -q claimrev)
note() { echo "$(date +%T) $preset: $*" >> runs/logs/campaign.log; }
methods=(--method "depgraph:$E" --method "depgraph-shuffle:$E" --method "depgraph-nocheck:$E" --method "reexec:$E")
for s in pilot2_luna pilot2_qwen pilot2_laguna-s-2.1 pilot2_k2-horizon-36b pilot2_qwen3.8-flash-next; do
  "${R[@]}" revise --run "$s" --workers 32 --skip-existing "${methods[@]}" >> "$log" 2>&1
  note "RQ2/RQ3 on $s done"
done
"${R[@]}" rounds --run pilot2_luna --workers 12 --skip-existing --method "depgraph:$E" --method "reexec:$E" >> "$log" 2>&1
note "RQ5 rounds with depgraph done"
for seed in 1 2; do
  "${R[@]}" revise --run pilot2_luna --workers 32 --skip-existing --seed "$seed" --method "depgraph:$E" --method "reexec:$E" >> "$log" 2>&1
  note "depgraph seed $seed done"
done
note "method queue complete"
