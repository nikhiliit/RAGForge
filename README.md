# RAGForge Modules

Reusable Python building blocks for retrieval-augmented generation.

This repository contains composable RAG modules and a dataset-neutral
orchestration ablation runner.

## Included modules

- `ingestion` — partitioning, chunking, file builders, immutable source storage,
  PGVector/Chroma storage, and a reusable file-ingestion service.
- `models` — OpenAI and vLLM model/embedding factories and runtime profiles.
- `prompting` — typed, versioned general-purpose prompt definitions.
- `query_construction` — guarded text-to-SQL, text-to-Cypher, and vector query
  helpers.
- `rag_types` — direct, multi-query, HyDE, decomposition, step-back, and
  RAG-Fusion transformations.
- `retrieval` — vector/hybrid retrieval, reciprocal-rank fusion, refinement,
  reranking, and document scope.
- `generation` — grounded prompt formatting, filtering/PII middleware, active
  retrieval tools, and agent construction.
- `data_sources` — dataset contracts, adapters, downloads, materialization,
  validation, and resumable ingestion.
- `orchestration` — the 96-pipeline matrix and executable RAG pipeline.
- `evaluation` — document, page, evidence-text, textual, and numeric metrics.
- `runner` — resumable ablation execution and compact JSONL results.

Provider choice is an execution environment, not an orchestration dimension.
The same 96 configurations can run against local or API-backed profiles.

## Identity and resumability

Logical document identity and byte identity are intentionally separate. Vector
IDs include both, so two named documents with identical bytes cannot overwrite
one another. Dataset checkpoints include the dataset version and a complete
ingestion-configuration fingerprint.

Ablation results use dataset, configuration, environment, pipeline, and example
identity. Successful and non-retryable failed runs are resumed; transient
failures such as timeouts and rate limits are retried on the next invocation.
Changing dataset bytes or an ingestion setting selects a distinct local corpus,
checkpoint, and result path.

## Setup

Use Python 3.11 or newer:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r dependencies/requirements.txt
```

Configure only the providers you use:

```text
OPENAI_API_KEY=
COHERE_API_KEY=
DATABASE_URL=
READONLY_DATABASE_URL=
NEO4J_URI=
NEO4J_USERNAME=
NEO4J_PASSWORD=
NEO4J_DATABASE=neo4j
```

The default runtime profile uses OpenAI and PGVector. Set
`RAG_PROFILE=local_chroma_qwen` for vLLM and Chroma, or
`RAG_PROFILE=cloud_a100_qwen` for independently deployed vLLM services.

The local profile uses `Qwen/Qwen3-8B` for generation,
`Qwen/Qwen3-2B` for evaluation judging, `Qwen/Qwen3-VL-Embedding-2B` for
embeddings, and the Python-hosted
`cross-encoder/ms-marco-MiniLM-L-6-v2` reranker.

## End-to-end local workflow

The following commands cover HotpotQA download, ingestion, retrieval, generation,
and evaluation. Run them from the repository root.

### 1. Install the application

```bash
conda activate agentic_ai
./scripts/hotpotqa_local.sh bootstrap
```

The scripts use `RAG_PYTHON` when set, otherwise the active virtual environment
or Conda environment, and finally `.venv` as a fallback.

### 2. Install vLLM in a separate environment

Keeping vLLM separate prevents its pinned PyTorch, CUDA, and TorchCodec packages
from conflicting with the application-side cross-encoder:

```bash
conda create -n rag_vllm python=3.11
conda activate rag_vllm
pip install -r dependencies/vllm.txt
```

### 3. Download and validate HotpotQA

The model servers are not required for these commands:

```bash
conda activate agentic_ai
./scripts/hotpotqa_local.sh download
./scripts/hotpotqa_local.sh validate
```

### 4. Start the embedding server

Keep this running in terminal 1:

```bash
conda activate rag_vllm
./scripts/vllm_embedding_server.sh
```

This serves `Qwen/Qwen3-VL-Embedding-2B` on port `8001`.
The local default context is 3,072 tokens to fit the embedding model and its
cache on an 8 GB GPU. Override it with `VLLM_EMBEDDING_MAX_MODEL_LEN` when more
GPU memory is available.

### 5. Run pilot and complete ingestion

Run these commands in terminal 2:

```bash
conda activate agentic_ai
./scripts/hotpotqa_local.sh pilot
./scripts/hotpotqa_local.sh ingest
./scripts/hotpotqa_local.sh verify
```

The pilot ingests one document first. Complete ingestion is resumable and skips
documents already recorded in the checkpoint.

#### Chunking strategies

The default is simple character chunking with 3,000 characters and 200
characters of overlap:

```bash
./scripts/hotpotqa_local.sh pilot
./scripts/hotpotqa_local.sh ingest
./scripts/hotpotqa_local.sh verify
```

Recursive character chunking prefers paragraph, line, sentence, and word
boundaries:

```bash
./scripts/hotpotqa_local.sh pilot --chunking-strategy recursive
./scripts/hotpotqa_local.sh ingest --chunking-strategy recursive
./scripts/hotpotqa_local.sh verify --chunking-strategy recursive
```

Semantic chunking uses percentile-based breakpoints:

1. Split the document into sentences.
2. Embed every sentence through the vLLM embedding server.
3. Calculate cosine distance between each pair of adjacent sentences.
4. Calculate the configured percentile of those distances.
5. Create a boundary where the distance is greater than that threshold.
6. Apply the maximum-character limit as a safety cap.

The default percentile is `90`:

```bash
./scripts/hotpotqa_local.sh pilot --chunking-strategy semantic
./scripts/hotpotqa_local.sh ingest --chunking-strategy semantic
./scripts/hotpotqa_local.sh verify --chunking-strategy semantic
```

Semantic sentence embeddings are sent in bounded batches controlled by
`SEMANTIC_EMBEDDING_BATCH_SIZE` (default `64`). The percentile controls only
semantic boundaries; `CHUNK_MAX_CHARACTERS` remains a hard safety cap. All
supported generic document formats now use the configured maximum size and
overlap rather than a separate hard-coded 3,000-character limit.

A lower percentile creates more semantic boundaries; a higher percentile
creates fewer. For example:

```bash
./scripts/hotpotqa_local.sh ingest \
  --chunking-strategy semantic \
  --semantic-breakpoint-percentile 80
```

Chunk size and overlap can also be overridden:

```bash
./scripts/hotpotqa_local.sh ingest \
  --chunking-strategy recursive \
  --chunk-max-characters 2000 \
  --chunk-overlap-chars 150
```

Use exactly the same options for `pilot`, `ingest`, `verify`, and `ablate`.
Every distinct configuration automatically gets its own Chroma collection,
checkpoint, result file, and ablation environment identifier:

```bash
./scripts/hotpotqa_local.sh ablate \
  --chunking-strategy semantic \
  --semantic-breakpoint-percentile 80 \
  --basic-only \
  --question-limit 5
```

### 6. Start the generation server

Leave the embedding server running because retrieval must embed every question.
Keep the generation server running in terminal 3:

```bash
conda activate rag_vllm
./scripts/vllm_generation_server.sh
```

This serves `Qwen/Qwen3-8B` on port `8000`. Start the separate judge server in
terminal 4:

```bash
conda activate rag_vllm
./scripts/vllm_judge_server.sh
```

The judge serves `Qwen/Qwen3-2B` on port `8002`. The ablation evaluator uses it
for Faithfulness and Answer Relevance. The reranker remains the local
`cross-encoder/ms-marco-MiniLM-L-6-v2` Python model.

### 7. Test retrieval and generation

Run a small basic-RAG evaluation in terminal 2:

```bash
conda activate agentic_ai
./scripts/hotpotqa_local.sh ablate --basic-only --question-limit 5
```

After the pilot succeeds, run basic RAG on all selected questions:

```bash
./scripts/hotpotqa_local.sh ablate --basic-only
```

Run the complete 96-pipeline ablation:

```bash
./scripts/hotpotqa_local.sh ablate
```

The ablation output is resumable and is written to the JSONL path configured in
`config/env/hotpotqa.local.env`.

For a non-default chunking strategy, repeat the same strategy options during
evaluation:

```bash
./scripts/hotpotqa_local.sh ablate \
  --chunking-strategy recursive \
  --basic-only \
  --question-limit 5

./scripts/hotpotqa_local.sh ablate \
  --chunking-strategy recursive
```

### FinanceBench

FinanceBench uses the same servers and command sequence:

```bash
./scripts/financebench_local.sh bootstrap
./scripts/financebench_local.sh download
./scripts/financebench_local.sh validate
./scripts/financebench_local.sh pilot
./scripts/financebench_local.sh ingest
./scripts/financebench_local.sh verify
./scripts/financebench_local.sh ablate --basic-only --question-limit 5
./scripts/financebench_local.sh ablate
```

### GPU placement

When using separate GPUs:

```bash
CUDA_VISIBLE_DEVICES=0 ./scripts/vllm_embedding_server.sh
CUDA_VISIBLE_DEVICES=1 ./scripts/vllm_generation_server.sh
CUDA_VISIBLE_DEVICES=2 ./scripts/vllm_judge_server.sh
```

The embedding, generation, and judge servers are separate vLLM processes.
Prefer separate GPUs; if they share a GPU, lower each process's memory
utilization and expect lower throughput. Use the role-specific
`VLLM_*_CUDA_VISIBLE_DEVICES` variables when launching through the manager.

### Running all vLLM servers from a single terminal

If only one terminal is available, use `scripts/vllm_manage.sh` to launch the
embedding server, the generation server, or the judge as background processes
instead of opening a new terminal for each. Both servers share the
`rag_vllm` environment:

```bash
conda activate rag_vllm

# embedding server only, backgrounded
VLLM_EMBEDDING_MAX_MODEL_LEN=8192 VLLM_EMBEDDING_GPU_MEMORY_UTILIZATION=0.20 \
  ./scripts/vllm_manage.sh embedding

# all three servers, backgrounded
VLLM_EMBEDDING_MAX_MODEL_LEN=8192 VLLM_EMBEDDING_GPU_MEMORY_UTILIZATION=0.20 \
VLLM_LLM_MODEL=Qwen/Qwen3-8B VLLM_LLM_GPU_MEMORY_UTILIZATION=0.75 \
VLLM_JUDGE_MODEL=Qwen/Qwen3-2B VLLM_JUDGE_GPU_MEMORY_UTILIZATION=0.25 \
  ./scripts/vllm_manage.sh both

# judge only, if embedding and generation are already running
./scripts/vllm_manage.sh judge

# check what is running
./scripts/vllm_manage.sh status

# stop every vLLM server and worker process started this way
./scripts/vllm_manage.sh stop
```

Logs are written to `.vllm_logs/embedding.log`, `.vllm_logs/generation.log`,
and `.vllm_logs/judge.log`; PIDs are tracked in `.vllm_pids/`. `stop` also sweeps any stray `vllm serve`
worker processes, so it reliably stops both servers even if a server spawned
extra engine-core subprocesses. Once the servers are backgrounded, the same
terminal is free to `conda activate agentic_ai` and run ingestion/ablation
commands.

`both` waits for the embedding server's `/v1/models` endpoint to respond
before starting generation and the judge, since starting all three concurrently lets
them race for GPU memory during startup profiling and can starve the
embedding server's KV-cache allocation. `0.20` GPU utilization for the
embedding server, `0.75` for Qwen3-8B, and `0.25` for Qwen3-2B are starting
points, not universal limits; adjust them for the available GPU memory.

## Module examples

The generic entry point is:

```bash
./scripts/dataset_local.sh hotpotqa download
./scripts/dataset_local.sh hotpotqa validate
./scripts/dataset_local.sh hotpotqa pilot
./scripts/dataset_local.sh hotpotqa ingest
./scripts/dataset_local.sh hotpotqa verify
./scripts/dataset_local.sh hotpotqa ablate --basic-only --question-limit 5
./scripts/dataset_local.sh hotpotqa ablate
```

Settings live in `config/env/financebench.local.env` and
`config/env/hotpotqa.local.env`.
The embedding service uses port `8001`; generation and the optional judge share
port `8000`. Override the `VLLM_*` environment settings for remote servers,
quantized models, separate GPUs, or different memory limits.
The ablation action is resumable and uses the same 96-pipeline matrix for both
datasets.

Ingest a document:

```python
from ingestion import ingest_file

ingest_file("docs/handbook.pdf", collection_name="handbook")
```

Apply a query transformation using dependencies supplied by your application:

```python
from rag_types import get_transformation

transform = get_transformation("multi_query")
result = transform(question, llm, retriever)
```

Retrieve and rerank:

```python
from ingestion.storage.vectors import get_retriever
from retrieval.rerank import rerank

documents = get_retriever("handbook", k=20).invoke(question)
documents = rerank(documents, question, top_n=5)
```

Generate a grounded answer:

```python
from generation import generate_answer

result = generate_answer(
    question,
    documents,
    collection_name="handbook",
    enable_active_retrieval=True,
)
print(result.answer)
```

Restrict retrieval to one logical document:

```python
from retrieval import RetrievalScope

scope = RetrievalScope.for_document_id("tenant-a/handbook.pdf", "Employee handbook")
retriever = get_retriever("handbook", metadata_filter=scope.metadata_filter)
```

## Tests

Install the declared dependencies, then run:

```bash
ruff check .
ruff format --check .
pyright
pytest
```

## Reliability and experiment records

Ablation failures are recorded per example and do not terminate the remaining
matrix. Each JSONL row includes a status, prompt/runtime/dataset provenance,
resolved parameters, stage latency, and available token usage. A SQLite sidecar
next to the JSONL file provides transactional resume indexing.

Summarize a result file with:

```bash
ragforge-results data/hotpotqa/ablation_results.jsonl
```

The summary includes one aggregate row for every pipeline configuration. Use
`--top 10` when only the ten highest-token-F1 configurations are needed.

Hybrid BM25 indexes are cached per collection and invalidated after ingestion.
Set `RAG_INGESTION_WORKERS` for bounded parallel ingestion,
`RAG_REQUEST_MAX_RETRIES` for provider retries, and `RAG_QUERY_MAX_ROWS` for
SQL/Cypher result limits.

For disposable backend services used by integration tests:

```bash
docker compose -f infra/compose.yaml up -d postgres chroma
```

Install only the capabilities required by an application with the
`ingestion`, `storage`, `local`, and `dev` package extras.
`dependencies/requirements.txt` continues to install the complete stack used
by the local workflow. `dependencies/constraints-tested.txt` captures the
direct versions used by the Python 3.11
test run:

```bash
pip install -r dependencies/requirements.txt \
  -c dependencies/constraints-tested.txt
```

Unit tests use fakes where possible. Integration tests are isolated under
`tests/integration` and skip unless their services are explicitly enabled.
