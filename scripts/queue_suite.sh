#!/usr/bin/env bash
# All revision methods for one model on one suite (single corrections, no-export, multi-round). Resumable.
# Usage: scripts/queue_suite.sh <preset> <port> <run>
set -u
cd "$(dirname "$0")/.."
preset=$1; port=$2; run=$3
until curl -sf "localhost:$port/v1/models" > /dev/null; do sleep 30; done
E="$preset@http://localhost:$port/v1"
log=runs/logs/queue_suite_${run}_$preset.log
R=(uv run -q claimrev)
note() { echo "$(date +%T) $preset: $*" >> runs/logs/campaign.log; }
"${R[@]}" revise --run "$run" --workers 32 --skip-existing \
  --method "critique:$E" --method "retrieve:$E" --method "reexec:$E" --method "depgraph:$E" \
  --method "depgraph-shuffle:$E" --method "depgraph-nocheck:$E" >> "$log" 2>&1
note "$run single-call methods done"
"${R[@]}" revise --run "$run" --workers 32 --skip-existing \
  --method "agent:react:$E" --method "notrace:react:$E" --method "depgraph-notrace:react:$E" \
  --method "agent-noexport:react:$E" --method "depgraph-noexport:react:$E" --method "rerun:react:$E" >> "$log" 2>&1
note "$run agentic methods done"
"${R[@]}" rounds --run "$run" --workers 12 --skip-existing --method "critique:$E" --method "agent:react:$E" \
  --method "notrace:react:$E" --method "depgraph:$E" --method "reexec:$E" --method "depgraph-notrace:react:$E" >> "$log" 2>&1
note "$run multi-round done"
