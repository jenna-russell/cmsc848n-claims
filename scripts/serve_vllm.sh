#!/usr/bin/env bash
# Serve a local model with an OpenAI-compatible API (chat completions + tool calls).
# Usage: scripts/serve_vllm.sh <preset> <gpu-list> <port>
#   scripts/serve_vllm.sh qwen3.8-27b 0 8000              one GPU
#   MODE=dp scripts/serve_vllm.sh qwen3.8-27b 2,3,4,5 8002  data-parallel replicas behind one endpoint
#   scripts/serve_vllm.sh qwen3.8-flash-next 0,1,2,3,4,5,6,7 8000   tensor-parallel across GPUs
# All weights are served in BF16 (no FP8/quantized checkpoints).
# --trust-remote-code (Laguna, K2-Horizon) only loads the repos' config classes; the .py files were reviewed
# (config/modeling definitions importing torch/transformers only, no I/O) and vLLM runs its native implementation.
set -euo pipefail
preset=${1:?preset}; gpus=${2:?gpus}; port=${3:?port}
repo=$(cd "$(dirname "$0")/.." && pwd)
n=$(awk -F, '{print NF}' <<<"$gpus")
if [[ "${MODE:-tp}" == dp ]]; then par=(--data-parallel-size "$n" --tensor-parallel-size 1); else par=(--tensor-parallel-size "$n"); fi
# The fused all-reduce+RMSNorm pass JIT-compiles FlashInfer kernels and failed on this node; skip it for TP>1.
if [[ "${MODE:-tp}" != dp && "$n" -gt 1 ]]; then par+=(--compilation-config '{"pass_config":{"fuse_allreduce_rms":false}}'); fi

case "$preset" in
  qwen3.8-27b)
    model=Qwen/Qwen3.8-27B
    extra=(--tool-call-parser qwen3_coder --reasoning-parser qwen3 --max-model-len 131072
           --limit-mm-per-prompt '{"image":0,"video":0}' --max-num-seqs 256) ;;
  qwen3-32b)
    model=Qwen/Qwen3-32B
    extra=(--tool-call-parser hermes --reasoning-parser qwen3 --max-model-len 40960) ;;
  qwen3.8-flash-next)
    model=Qwen/Qwen3.8-Flash-Next; export HF_HOME=${CLAIMREV_HF_HOME:-/scratch/jenna/cmsc848n/hf}
    extra=(--tool-call-parser qwen3_coder --reasoning-parser qwen3 --max-model-len 131072
           --max-num-seqs 256 --enable-expert-parallel --no-enable-flashinfer-autotune) ;;
  laguna-s-2.1)
    # vLLM 0.30 cannot parse the checkpoint's per-layer rope config; serve a local dir with the equivalent flat
    # form (see scripts/make_laguna_flat_config.py).
    model=${LAGUNA_DIR:-/scratch/jenna/cmsc848n/models/Laguna-S-2.1-flatrope}; export HF_HOME=${CLAIMREV_HF_HOME:-/scratch/jenna/cmsc848n/hf}
    extra=(--tool-call-parser poolside_v1 --reasoning-parser poolside_v1 --max-model-len 131072 --trust-remote-code
           --default-chat-template-kwargs '{"enable_thinking": true}') ;;
  k2-horizon-36b)
    model=IFM/K2-Horizon-MoVA-36B-A4B; export HF_HOME=${CLAIMREV_HF_HOME:-/scratch/jenna/cmsc848n/hf}
    extra=(--tool-call-parser k2_horizon --reasoning-parser k2_horizon --max-model-len 131072 --trust-remote-code
           --enable-expert-parallel --chat-template-content-format string) ;;
  gpt-oss-20b)
    model=openai/gpt-oss-20b
    extra=(--tool-call-parser openai --reasoning-parser openai_gptoss --max-model-len 131072) ;;
  *) echo "unknown preset $preset" >&2; exit 1 ;;
esac

mkdir -p "$repo/runs/logs"
export CUDA_VISIBLE_DEVICES=$gpus
export PATH="$repo/.venv-vllm/bin:/usr/local/cuda/bin:$PATH"
exec "$repo/.venv-vllm/bin/vllm" serve "$model" \
  --served-model-name "$preset" --port "$port" "${par[@]}" \
  --enable-auto-tool-choice --enable-prefix-caching --gpu-memory-utilization 0.90 \
  "${extra[@]}"
