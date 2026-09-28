#!/usr/bin/env bash
# No-trace dependency-graph method (compile once per report) for one model. Resumable.
# Usage: scripts/queue_notrace_method.sh <preset> <port>
set -u
cd "$(dirname "$0")/.."
preset=$1; port=$2
until curl -sf "localhost:$port/v1/models" > /dev/null; do sleep 30; done
M="depgraph-notrace:react:$preset@http://localhost:$port/v1"
log=runs/logs/queue_notrace_$preset.log
note() { echo "$(date +%T) $preset: $*" >> runs/logs/campaign.log; }
for s in pilot2_luna pilot2_qwen pilot2_laguna-s-2.1 pilot2_k2-horizon-36b pilot2_qwen3.8-flash-next; do
  uv run -q claimrev revise --run "$s" --workers 24 --skip-existing --method "$M" >> "$log" 2>&1
  note "depgraph-notrace on $s done"
done
uv run -q claimrev rounds --run pilot2_luna --workers 12 --skip-existing --method "$M" >> "$log" 2>&1
note "depgraph-notrace rounds done"
