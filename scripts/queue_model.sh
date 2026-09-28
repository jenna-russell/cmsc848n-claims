#!/usr/bin/env bash
# Priority queue of experiments for one model against its (already running) vLLM server. Every step is
# resumable (--skip-existing), so the queue can be re-run after an interruption.
# Usage: scripts/queue_model.sh <preset> <port> "<reasoning-sweep options>"
#   scripts/queue_model.sh qwen3.8-27b 8007 "effort=low effort=medium thinking=off"
set -u
cd "$(dirname "$0")/.."
preset=$1; port=$2; sweep=${3:-}
E="$preset@http://localhost:$port/v1"
log=runs/logs/queue_$preset.log
R=(uv run -q claimrev)
note() { echo "$(date +%T) $preset: $*" >> runs/logs/campaign.log; }
suites=(pilot2_qwen pilot2_laguna-s-2.1 pilot2_k2-horizon-36b pilot2_qwen3.8-flash-next)

# RQ4: dependency-depth labels for every suite (annotation, done once by the Qwen queue)
if [[ $preset == qwen3.8-27b ]]; then
  for s in "${suites[@]}"; do "${R[@]}" depth --run "$s" --agent "$E" >> "$log" 2>&1; done
  note "depth labels done"
fi

# RQ5: multi-round corrections on the reference suite
"${R[@]}" rounds --run pilot2_luna --workers 12 --skip-existing \
  --method "critique:$E" --method "agent:react:$E" --method "notrace:react:$E" >> "$log" 2>&1
note "RQ5 rounds done"

# B3 retrieval-assisted revision on the reference suite
"${R[@]}" revise --run pilot2_luna --workers 24 --skip-existing --method "retrieve:$E" >> "$log" 2>&1
note "B3 on reference suite done"

# RQ1 breadth: every method on the other analysts' suites
for s in "${suites[@]}"; do
  "${R[@]}" revise --run "$s" --workers 48 --skip-existing --method "critique:$E" --method "retrieve:$E" \
    --method "agent:react:$E" --method "notrace:react:$E" --method "rerun:react:$E" >> "$log" 2>&1
  note "suite $s done"
done

# Stretch: reasoning-budget sweep on the reference suite
for opt in $sweep; do
  "${R[@]}" revise --run pilot2_luna --workers 46 --skip-existing \
    --method "agent:react:$E?$opt" --method "notrace:react:$E?$opt" >> "$log" 2>&1
  note "reasoning sweep $opt done"
done

# Seeds 1-2 on the reference suite (confidence intervals)
for seed in 1 2; do
  "${R[@]}" revise --run pilot2_luna --workers 46 --skip-existing --seed "$seed" --method "critique:$E" \
    --method "agent:react:$E" --method "notrace:react:$E" --method "rerun:react:$E" >> "$log" 2>&1
  note "seed $seed done"
done
note "queue complete"
