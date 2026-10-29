#!/usr/bin/env bash
# Harder settings for one model: silent/vague changelogs, several corrections at once, no named outputs.
# Resumable. Usage: scripts/queue_hard.sh <preset> <port>
set -u
cd "$(dirname "$0")/.."
preset=$1; port=$2
until curl -sf "localhost:$port/v1/models" > /dev/null; do sleep 30; done
E="$preset@http://localhost:$port/v1"
log=runs/logs/queue_hard_$preset.log
R=(uv run -q claimrev)
note() { echo "$(date +%T) $preset: $*" >> runs/logs/campaign.log; }
cheap=(--method "critique-v2:$E" --method "retrieve-v2:$E" --method "reexec:$E" --method "depgraph:$E")
agents=(--method "agent-v2:react:$E" --method "notrace:react:$E" --method "depgraph-notrace:react:$E")

# No named outputs (reference suite)
"${R[@]}" revise --run pilot2_luna --workers 24 --skip-existing \
  --method "agent-noexport:react:$E" --method "depgraph-noexport:react:$E" >> "$log" 2>&1
note "no-named-outputs setting done"

# Several corrections at once
"${R[@]}" revise --run pilot2_luna_multi --workers 32 --skip-existing "${cheap[@]}" "${agents[@]}" \
  --method "rerun:react:$E" >> "$log" 2>&1
note "several-at-once suite done"

# Vague and silent changelogs (reference suite)
for cl in vague silent; do
  "${R[@]}" revise --run pilot2_luna --workers 32 --skip-existing --changelog "$cl" "${cheap[@]}" "${agents[@]}" >> "$log" 2>&1
  note "changelog $cl done"
done
note "hard queue complete"
