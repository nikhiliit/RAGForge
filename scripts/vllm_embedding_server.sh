#!/usr/bin/env bash

set -euo pipefail

model="${VLLM_EMBEDDING_MODEL:-Qwen/Qwen3-VL-Embedding-2B}"
host="${VLLM_EMBEDDING_HOST:-127.0.0.1}"
port="${VLLM_EMBEDDING_PORT:-8001}"
memory="${VLLM_EMBEDDING_GPU_MEMORY_UTILIZATION:-0.85}"
max_length="${VLLM_EMBEDDING_MAX_MODEL_LEN:-3072}"
command_name="${VLLM_COMMAND:-vllm}"
extra_args=()
if [[ -n "${VLLM_EMBEDDING_EXTRA_ARGS:-}" ]]; then
  read -r -a extra_args <<< "$VLLM_EMBEDDING_EXTRA_ARGS"
fi

if [[ -n "${VLLM_EMBEDDING_CUDA_VISIBLE_DEVICES:-}" ]]; then
  export CUDA_VISIBLE_DEVICES="$VLLM_EMBEDDING_CUDA_VISIBLE_DEVICES"
fi

if ! command -v "$command_name" >/dev/null 2>&1; then
  echo "vLLM is not installed. Run: pip install -r dependencies/vllm.txt" >&2
  exit 1
fi

exec "$command_name" serve "$model" \
  --runner pooling \
  --convert embed \
  --trust-remote-code \
  --host "$host" \
  --port "$port" \
  --max-model-len "$max_length" \
  --gpu-memory-utilization "$memory" \
  "${extra_args[@]}"
