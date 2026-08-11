#!/usr/bin/env bash

set -euo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"

dataset="${1:-}"
action="${2:-help}"
if [[ -z "$dataset" ]]; then
  echo "Usage: $0 {financebench|hotpotqa|beir-scifact|kilt-nq|2wikimultihopqa|finqa} {bootstrap|download|validate|pilot|ingest|verify|ablate|all}" >&2
  exit 2
fi
shift 2 || true

config_path="${DATASET_ENV_FILE:-$project_root/config/env/${dataset}.local.env}"
if [[ ! -f "$config_path" ]]; then
  example_path="$project_root/config/env/${dataset}.example.env"
  if [[ -f "$example_path" && -z "${DATASET_ENV_FILE:-}" ]]; then
    config_path="$example_path"
    echo "Using public defaults from $example_path." >&2
    echo "Copy it to config/env/${dataset}.local.env for private overrides." >&2
  else
    echo "Configuration file not found: $config_path" >&2
    exit 1
  fi
fi

set -a
source "$config_path"
set +a

runtime_python="${RAG_PYTHON:-}"
if [[ -z "$runtime_python" && -n "${VIRTUAL_ENV:-}" ]]; then
  runtime_python="$VIRTUAL_ENV/bin/python"
fi
if [[ -z "$runtime_python" && -n "${CONDA_PREFIX:-}" ]]; then
  runtime_python="$CONDA_PREFIX/bin/python"
fi
if [[ -z "$runtime_python" && -x "$project_root/.venv/bin/python" ]]; then
  runtime_python="$project_root/.venv/bin/python"
fi

require_environment() {
  if [[ -z "$runtime_python" || ! -x "$runtime_python" ]]; then
    echo "Run '$0 $dataset bootstrap' first." >&2
    exit 1
  fi
  if ! "$runtime_python" -c "import langchain_core" >/dev/null 2>&1; then
    echo "Project dependencies are missing in $runtime_python. Run '$0 $dataset bootstrap'." >&2
    exit 1
  fi
}

bootstrap() {
  if [[ "$dataset" == "financebench" ]]; then
    for command_name in pdftoppm tesseract; do
      if ! command -v "$command_name" >/dev/null 2>&1; then
        echo "Missing $command_name. Install: sudo apt-get install poppler-utils tesseract-ocr libmagic1" >&2
        exit 1
      fi
    done
  fi
  if [[ -z "$runtime_python" || ! -x "$runtime_python" ]]; then
    python3 -m venv "$project_root/.venv"
    runtime_python="$project_root/.venv/bin/python"
  fi
  "$runtime_python" -m pip install --upgrade pip
  "$runtime_python" -m pip install -r "$project_root/dependencies/requirements.txt"
  echo "Python: $runtime_python"
  echo "LLM: ${VLLM_LLM_MODEL:-Qwen/Qwen3-8B}"
  echo "Judge: ${VLLM_JUDGE_MODEL:-Qwen/Qwen3-2B}"
  echo "Embedding: ${VLLM_EMBEDDING_MODEL:-Qwen/Qwen3-VL-Embedding-2B}"
  echo "Reranker: ${RERANK_MODEL:-cross-encoder/ms-marco-MiniLM-L-6-v2}"
  echo "Install the vLLM server separately with: pip install -r dependencies/vllm.txt"
}

require_endpoint() {
  local name="$1"
  local base_url="$2"
  if ! curl --fail --silent --show-error --max-time 3 \
    "${base_url%/}/models" >/dev/null; then
    echo "$name is unavailable at ${base_url%/}." >&2
    exit 1
  fi
}

run_workflow() {
  require_environment
  case "$1" in
    pilot|ingest|verify)
      require_endpoint "vLLM embedding server" \
        "${VLLM_EMBEDDING_BASE_URL:-http://localhost:8001/v1}"
      ;;
    ablate)
      require_endpoint "vLLM embedding server" \
        "${VLLM_EMBEDDING_BASE_URL:-http://localhost:8001/v1}"
      if [[ "$dataset" != "beir-scifact" || " $* " != *" --basic-only "* ]]; then
        require_endpoint "vLLM generation server" \
          "${VLLM_BASE_URL:-http://localhost:8000/v1}"
      fi
      if [[ "$dataset" != "beir-scifact" && "${RAG_REQUIRE_JUDGE:-true}" == "true" ]]; then
        require_endpoint "vLLM judge server" \
          "${VLLM_JUDGE_BASE_URL:-http://localhost:8002/v1}"
      fi
      ;;
  esac
  "$runtime_python" -m data_sources.orchestration "$dataset" "$@"
}

case "$action" in
  bootstrap)
    bootstrap
    ;;
  download|validate|ingest|verify|ablate)
    run_workflow "$action" "$@"
    ;;
  pilot)
    run_workflow pilot "$@"
    run_workflow verify "$@"
    ;;
  all)
    run_workflow download "$@"
    run_workflow validate
    run_workflow pilot
    run_workflow ingest
    run_workflow verify
    ;;
  help|-h|--help)
    echo "Usage: $0 {financebench|hotpotqa|beir-scifact|kilt-nq|2wikimultihopqa|finqa} {bootstrap|download|validate|pilot|ingest|verify|ablate|all}"
    ;;
  *)
    echo "Unknown action: $action" >&2
    exit 2
    ;;
esac
