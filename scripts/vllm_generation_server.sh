#!/usr/bin/env bash

set -euo pipefail

model="${VLLM_LLM_MODEL:-Qwen/Qwen3-8B}"
host="${VLLM_LLM_HOST:-127.0.0.1}"
port="${VLLM_LLM_PORT:-8000}"
memory="${VLLM_LLM_GPU_MEMORY_UTILIZATION:-0.85}"
max_length="${VLLM_LLM_MAX_MODEL_LEN:-16384}"
parallel_size="${VLLM_TENSOR_PARALLEL_SIZE:-1}"
command_name="${VLLM_COMMAND:-vllm}"
extra_args=()
if [[ -n "${VLLM_LLM_EXTRA_ARGS:-}" ]]; then
  read -r -a extra_args <<< "$VLLM_LLM_EXTRA_ARGS"
fi

if [[ -n "${VLLM_LLM_CUDA_VISIBLE_DEVICES:-}" ]]; then
  export CUDA_VISIBLE_DEVICES="$VLLM_LLM_CUDA_VISIBLE_DEVICES"
fi

if ! command -v "$command_name" >/dev/null 2>&1; then
  echo "vLLM is not installed. Run: pip install -r dependencies/vllm.txt" >&2
  exit 1
fi

exec "$command_name" serve "$model" \
  --trust-remote-code \
  --host "$host" \
  --port "$port" \
  --max-model-len "$max_length" \
  --tensor-parallel-size "$parallel_size" \
  --gpu-memory-utilization "$memory" \
  "${extra_args[@]}"
