#!/usr/bin/env bash
# Revision methods for one model on one suite, in priority tiers (basic results first). Resumable.
# Usage: scripts/queue_suite.sh <preset> <port> <run> [max-tier]
set -u
cd "$(dirname "$0")/.."
preset=$1; port=$2; run=$3; max_tier=${4:-3}
until curl -sf "localhost:$port/v1/models" > /dev/null; do sleep 30; done
E="$preset@http://localhost:$port/v1"
log=runs/logs/queue_suite_${run}_$preset.log
R=(uv run -q claimrev)
note() { echo "$(date +%T) $preset: $*" >> runs/logs/campaign.log; }
revise() { "${R[@]}" revise --run "$run" --workers 32 --skip-existing "$@" >> "$log" 2>&1; }

# Tier 1: basic results
revise --method "critique-v2:$E" --method "retrieve-v2:$E" --method "reexec:$E" --method "depgraph:$E"
revise --method "agent-v2:react:$E" --method "notrace:react:$E"
note "$run tier 1 (basic) done"
[[ $max_tier -ge 2 ]] || exit 0
# Tier 2: provenance ladder (script buried among decoys, stale script), no-trace method, redo-from-scratch
revise --method "agent-buried:react:$E" --method "agent-stale:react:$E"
revise --method "depgraph-notrace:react:$E" --method "depgraph-buried:react:$E" --method "depgraph-stale:react:$E"
revise --method "rerun:react:$E"
note "$run tier 2 (ladder, no-trace, rerun) done"
[[ $max_tier -ge 3 ]] || exit 0
# Tier 3: ablations, no named outputs, multi-round
revise --method "depgraph-shuffle:$E" --method "depgraph-nocheck:$E" \
  --method "agent-noexport:react:$E" --method "depgraph-noexport:react:$E"
"${R[@]}" rounds --run "$run" --workers 12 --skip-existing --method "critique-v2:$E" --method "agent-v2:react:$E" \
  --method "notrace:react:$E" --method "depgraph:$E" --method "reexec:$E" >> "$log" 2>&1
note "$run tier 3 done"
