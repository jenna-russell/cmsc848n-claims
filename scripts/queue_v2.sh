#!/usr/bin/env bash
# v2 (proposal) baselines for one model on one suite (default: the development split). Resumable.
# Score afterwards with: uv run claimrev score --run pilot2_luna --strict
# Usage: scripts/queue_v2.sh <preset> <port> [run]
set -u
cd "$(dirname "$0")/.."
preset=$1; port=$2; run=${3:-pilot2_luna}
until curl -sf "localhost:$port/v1/models" > /dev/null; do sleep 30; done
E="$preset@http://localhost:$port/v1"
log=runs/logs/queue_v2_${run}_$preset.log
R=(uv run -q claimrev)
note() { echo "$(date +%T) $preset: $*" >> runs/logs/campaign.log; }

"${R[@]}" revise --run "$run" --workers 32 --skip-existing \
  --method "critique-v2:$E" --method "retrieve-v2:$E" >> "$log" 2>&1
note "$run v2 critique and retrieval done"
"${R[@]}" revise --run "$run" --workers 32 --skip-existing --method "agent-v2:react:$E" >> "$log" 2>&1
note "$run v2 agent done"
