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
# STEPS: which steps to run (default all, in this order), e.g. STEPS="noexport ladder chains depth export"
steps=${STEPS:-validate intervene noexport ladder chains depth export}
want() { [[ " $steps " == *" $1 "* ]]; }
want validate && { "${R[@]}" validate --run "$run" "${T[@]}" --workers 8 >> "$log" 2>&1;             note "validated (stability screen)"; }
want intervene && { "${R[@]}" intervene --run "$run" "${T[@]}" >> "$log" 2>&1;                          note "corrections labelled and selected"; }
want noexport && { "${R[@]}" noexport --run "$run" "${T[@]}" --workers 8 >> "$log" 2>&1;                note "no-export scripts built"; }
want ladder && { "${R[@]}" ladder --run "$run" "${T[@]}" --agent "$depth" --workers 8 >> "$log" 2>&1;   note "provenance ladder built"; }
want chains && { "${R[@]}" chains --run "$run" "${T[@]}" >> "$log" 2>&1;                                note "multi-round chains built"; }
want depth && { "${R[@]}" depth --run "$run" "${T[@]}" --agent "$depth" --workers 8 >> "$log" 2>&1;     note "depth labels done"; }
want export && { "${R[@]}" export --run "$run" "${T[@]}" >> "$log" 2>&1;                                note "suite exported"; }
