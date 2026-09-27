#!/usr/bin/env bash
# Download serving checkpoints into the project's HF cache (defaults to /scratch; override with CLAIMREV_HF_HOME).
set -euo pipefail
export HF_HOME=${CLAIMREV_HF_HOME:-/scratch/jenna/cmsc848n/hf}
for repo in "$@"; do
  echo "== $repo"
  uvx --from "huggingface_hub[hf_xet]" hf download "$repo" --exclude "*.pth" --exclude "original/*" > /dev/null
done
