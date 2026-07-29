#!/usr/bin/env bash
# Background launcher/stopper for the vLLM embedding, generation, and judge
# servers, so the complete local stack can be run from a single terminal.

set -euo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"

pid_dir="$project_root/.vllm_pids"
log_dir="$project_root/.vllm_logs"
mkdir -p "$pid_dir" "$log_dir"

embedding_pid_file="$pid_dir/embedding.pid"
generation_pid_file="$pid_dir/generation.pid"
judge_pid_file="$pid_dir/judge.pid"

is_running() {
  local pid_file="$1"
  [[ -f "$pid_file" ]] && kill -0 "$(cat "$pid_file")" 2>/dev/null
}

start_embedding() {
  if is_running "$embedding_pid_file"; then
    echo "Embedding server already running (pid $(cat "$embedding_pid_file"))"
    return
  fi
  echo "Starting embedding server (log: $log_dir/embedding.log)..."
  nohup ./scripts/vllm_embedding_server.sh > "$log_dir/embedding.log" 2>&1 &
  echo $! > "$embedding_pid_file"
  echo "Embedding server pid $(cat "$embedding_pid_file")"
}

wait_for_embedding() {
  local host="${VLLM_EMBEDDING_HOST:-127.0.0.1}"
  local port="${VLLM_EMBEDDING_PORT:-8001}"
  local url="http://${host}:${port}/v1/models"
  local timeout_seconds="${VLLM_EMBEDDING_STARTUP_TIMEOUT:-300}"
  local waited=0
  echo "Waiting for embedding server to become ready at $url (timeout ${timeout_seconds}s)..."
  while ! curl -sf --max-time 2 "$url" >/dev/null 2>&1; do
    if ! is_running "$embedding_pid_file"; then
      echo "Embedding server exited before becoming ready. Check $log_dir/embedding.log" >&2
      return 1
    fi
    if (( waited >= timeout_seconds )); then
      echo "Timed out after ${timeout_seconds}s waiting for embedding server. Check $log_dir/embedding.log" >&2
      return 1
    fi
    sleep 2
    waited=$((waited + 2))
  done
  echo "Embedding server is ready."
}

start_generation() {
  if is_running "$generation_pid_file"; then
    echo "Generation server already running (pid $(cat "$generation_pid_file"))"
    return
  fi
  echo "Starting generation server (log: $log_dir/generation.log)..."
  nohup ./scripts/vllm_generation_server.sh > "$log_dir/generation.log" 2>&1 &
  echo $! > "$generation_pid_file"
  echo "Generation server pid $(cat "$generation_pid_file")"
}

start_judge() {
  if is_running "$judge_pid_file"; then
    echo "Judge server already running (pid $(cat "$judge_pid_file"))"
    return
  fi
  echo "Starting judge server (log: $log_dir/judge.log)..."
  nohup ./scripts/vllm_judge_server.sh > "$log_dir/judge.log" 2>&1 &
  echo $! > "$judge_pid_file"
  echo "Judge server pid $(cat "$judge_pid_file")"
}

stop_all() {
  local stopped=0
  for pid_file in "$embedding_pid_file" "$generation_pid_file" "$judge_pid_file"; do
    if is_running "$pid_file"; then
      local pid
      pid="$(cat "$pid_file")"
      echo "Stopping pid $pid..."
      pkill -P "$pid" 2>/dev/null || true
      kill "$pid" 2>/dev/null || true
      stopped=1
    fi
    rm -f "$pid_file"
  done
  # vLLM spawns separate engine-core worker processes; sweep any stragglers
  # by matching the model server command line, not just the wrapper PID.
  if pkill -f "vllm serve" 2>/dev/null; then
    stopped=1
  fi
  if [[ "$stopped" == 1 ]]; then
    echo "All vLLM servers stopped."
  else
    echo "No vLLM servers were running."
  fi
}

status() {
  for name_pid in \
    "embedding:$embedding_pid_file" \
    "generation:$generation_pid_file" \
    "judge:$judge_pid_file"; do
    local name="${name_pid%%:*}" pid_file="${name_pid#*:}"
    if is_running "$pid_file"; then
      echo "$name: running (pid $(cat "$pid_file"))"
    else
      echo "$name: stopped"
    fi
  done
}

case "${1:-}" in
  embedding)
    start_embedding
    ;;
  judge)
    start_judge
    ;;
  generation)
    start_generation
    ;;
  both)
    start_embedding
    # Wait for the embedding server to finish loading before starting
    # generation - launching both concurrently lets them race for GPU
    # memory during startup profiling, which can starve the embedding
    # server's KV-cache allocation and crash it.
    if wait_for_embedding; then
      start_generation
      start_judge
    else
      echo "Not starting generation server because the embedding server did not become ready." >&2
      exit 1
    fi
    ;;
  stop)
    stop_all
    ;;
  status)
    status
    ;;
  *)
    echo "Usage: $0 {embedding|generation|judge|both|stop|status}" >&2
    exit 2
    ;;
esac
