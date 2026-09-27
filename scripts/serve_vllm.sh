#!/usr/bin/env bash
# Serve a local model with an OpenAI-compatible API (chat completions + tool calls).
# Usage: scripts/serve_vllm.sh <preset> <gpu-list> <port>
#   scripts/serve_vllm.sh qwen3.8-27b 0,1 8000
#   scripts/serve_vllm.sh gpt-oss-20b 2 8001
set -euo pipefail
preset=${1:?preset}; gpus=${2:?gpus}; port=${3:?port}
repo=$(cd "$(dirname "$0")/.." && pwd)
tp=$(awk -F, '{print NF}' <<<"$gpus")

case "$preset" in
  qwen3.8-27b)
    model=Qwen/Qwen3.8-27B
    extra=(--tool-call-parser qwen3_coder --reasoning-parser qwen3 --max-model-len 131072
           --limit-mm-per-prompt '{"image":0,"video":0}' --max-num-seqs 256) ;;
  qwen3-32b)
    model=Qwen/Qwen3-32B
    extra=(--tool-call-parser hermes --reasoning-parser qwen3 --max-model-len 40960) ;;
  gpt-oss-20b)
    model=openai/gpt-oss-20b
    extra=(--tool-call-parser openai --reasoning-parser openai_gptoss --max-model-len 131072) ;;
  *) echo "unknown preset $preset" >&2; exit 1 ;;
esac

mkdir -p "$repo/runs/logs"
export CUDA_VISIBLE_DEVICES=$gpus
export PATH="$repo/.venv-vllm/bin:/usr/local/cuda/bin:$PATH"
exec "$repo/.venv-vllm/bin/vllm" serve "$model" \
  --served-model-name "$preset" --port "$port" --tensor-parallel-size "$tp" \
  --enable-auto-tool-choice --enable-prefix-caching --gpu-memory-utilization 0.90 \
  "${extra[@]}"
