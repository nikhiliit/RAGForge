#!/usr/bin/env bash

set -euo pipefail

model="${VLLM_JUDGE_MODEL:-Qwen/Qwen3-2B}"
host="${VLLM_JUDGE_HOST:-127.0.0.1}"
port="${VLLM_JUDGE_PORT:-8002}"
memory="${VLLM_JUDGE_GPU_MEMORY_UTILIZATION:-0.25}"
max_length="${VLLM_JUDGE_MAX_MODEL_LEN:-8192}"
parallel_size="${VLLM_JUDGE_TENSOR_PARALLEL_SIZE:-1}"
command_name="${VLLM_COMMAND:-vllm}"
extra_args=()
if [[ -n "${VLLM_JUDGE_EXTRA_ARGS:-}" ]]; then
  read -r -a extra_args <<< "$VLLM_JUDGE_EXTRA_ARGS"
fi

if [[ -n "${VLLM_JUDGE_CUDA_VISIBLE_DEVICES:-}" ]]; then
  export CUDA_VISIBLE_DEVICES="$VLLM_JUDGE_CUDA_VISIBLE_DEVICES"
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
