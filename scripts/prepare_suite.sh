#!/usr/bin/env bash
# Everything between the analysis stage and revision runs for one suite (CPU, plus depth labels via a model).
# Usage: scripts/prepare_suite.sh <run> <endpoint for depth labels and stale drafts> [task-ids]
#   scripts/prepare_suite.sh dsb_luna qwen3.8-27b@http://localhost:8007/v1
set -u
cd "$(dirname "$0")/.."
run=$1; depth=$2; tasks=${3:-}
R=(uv run -q claimrev)
T=(); [[ -n $tasks ]] && T=(--tasks "$tasks")
log=runs/logs/prepare_$run.log
note() { echo "$(date +%T) $run: $*" >> runs/logs/campaign.log; }
"${R[@]}" validate --run "$run" "${T[@]}" --workers 8 >> "$log" 2>&1;            note "validated (stability screen)"
"${R[@]}" intervene --run "$run" "${T[@]}" >> "$log" 2>&1;                          note "corrections labelled and selected"
"${R[@]}" noexport --run "$run" "${T[@]}" --workers 8 >> "$log" 2>&1;               note "no-export scripts built"
"${R[@]}" ladder --run "$run" "${T[@]}" --agent "$depth" --workers 8 >> "$log" 2>&1;  note "provenance ladder built"
"${R[@]}" chains --run "$run" "${T[@]}" >> "$log" 2>&1;                             note "multi-round chains built"
"${R[@]}" depth --run "$run" "${T[@]}" --agent "$depth" --workers 8 >> "$log" 2>&1; note "depth labels done"
"${R[@]}" export --run "$run" "${T[@]}" >> "$log" 2>&1;                             note "suite exported"
