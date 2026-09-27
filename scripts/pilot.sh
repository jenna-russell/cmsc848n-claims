#!/usr/bin/env bash
# End-to-end pilot with local models: analysis -> interventions -> baselines -> scores.
# Usage: scripts/pilot.sh <run-name> [agent-url]
set -euo pipefail
run=${1:?run name}; url=${2:-http://localhost:8000/v1}
model=${MODEL:-qwen3.8-27b}
cd "$(dirname "$0")/.."

uv run claimrev analyze   --run "$run" --agent "react:$model@$url" --workers 4
uv run claimrev intervene --run "$run"
uv run claimrev revise    --run "$run" --workers 24 \
  --method none \
  --method "critique:$model@$url" \
  --method "agent:react:$model@$url" \
  --method "rerun:react:$model@$url"
uv run claimrev score     --run "$run"
