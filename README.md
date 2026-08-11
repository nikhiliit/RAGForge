# RAGForge Modules

An open research workbench for answering a deceptively difficult question:

> Which parts of a retrieval-augmented generation pipeline actually improve
> an answer, for which kinds of tasks, and at what cost?

RAG systems are often compared as monoliths. One implementation changes the
query prompt, retriever, reranker, context filter, model, and evaluator at the
same time, making the result difficult to explain or reproduce. RAGForge turns
those choices into explicit, composable dimensions and evaluates their effects
under a shared dataset, runtime, and provenance model.

This repository is a research and engineering framework, not a hosted product.
It is designed for controlled ablations, local-model experiments, benchmark
reproduction, and reusable RAG components.

## What we are trying to achieve

RAGForge has four goals:

1. **Isolate cause and effect.** Compare query transformation, search,
   refinement, reranking, and active retrieval without silently changing the
   rest of the pipeline.
2. **Evaluate the whole system.** Measure retrieval quality, answer
   correctness, grounding, citations, context utilisation, latency, and model
   usage rather than relying on one aggregate score.
3. **Make experiments resumable and auditable.** Bind every result to dataset,
   ingestion, runtime, prompt, and code provenance so interrupted or modified
   experiments do not get mixed together.
4. **Keep infrastructure replaceable.** Run the same orchestration against
   OpenAI and PostgreSQL or local vLLM and Chroma profiles. Provider choice is
   an execution environment, not an experimental dimension.

The intended outcome is not a universal "best RAG pipeline." It is a body of
evidence showing which techniques help retrieval, single-hop QA, multi-hop QA,
and numerical reasoning under clearly stated conditions.

## Findings and interpretation

The motivation, experiment results, and practical lessons from this work are
explained in the accompanying article:

**[Why More RAG Components Do Not Make a Better RAG System](https://blog-peach-one-79.vercel.app/posts/why-more-rag-components-do-not-make-a-better-rag-system/)**

The article is the narrative interpretation of the findings; this repository
contains the implementation, evaluation protocol, and reproducibility
machinery behind them.

## Experiment model

The full matrix contains 96 configurations:

| Dimension | Choices |
|---|---|
| Query strategy | direct, multi-query, HyDE, decomposition, step-back, RAG-Fusion |
| Search | vector, hybrid vector + BM25 |
| Context refinement | off, on |
| Reranking | off, on |
| Active retrieval during generation | off, on |

`6 × 2 × 2 × 2 × 2 = 96`

The basic baseline is direct query + vector search with no refinement,
reranking, or active retrieval. Retrieval-only benchmarks use a reduced
24-configuration matrix that excludes generation stages.

## System architecture

```mermaid
flowchart LR
    A[Dataset adapters] --> B[Validated manifest]
    B --> C[Immutable source store]
    C --> D[Partition and chunk]
    D --> E[PGVector or Chroma]

    Q[Question] --> P[Prompt router and query plan]
    P --> R[Vector or hybrid retrieval]
    E --> R
    R --> F[Optional refinement]
    F --> K[Optional reranking]
    K --> G[Grounded generation]
    G -->|optional follow-up query| R

    R --> V[Retrieval evaluation]
    G --> J[Generation and benchmark evaluation]
    V --> O[JSONL results and SQLite resume index]
    J --> O
```

The main packages are:

| Package | Responsibility |
|---|---|
| `data_sources` | Download, validate, materialize, and describe benchmark datasets |
| `ingestion` | Safe source storage, parsing, chunking, artifacts, and vector persistence |
| `rag_types` | Query transformations and query-plan construction |
| `retrieval` | Vector/hybrid retrieval, fusion, refinement, reranking, and scoping |
| `generation` | Grounded prompts, filtering, PII middleware, tools, and agent execution |
| `prompt_router` | Versioned task- and benchmark-aware prompt resolution |
| `orchestration` | Pipeline configuration, construction, and end-to-end execution |
| `evaluation` | Retrieval, generation, citation, evidence, and benchmark metrics |
| `runner` | Resumable matrix execution, provenance, result storage, and analysis |

## Benchmarks

The benchmark suite separates deterministic task metrics from optional or
required model-judge metrics.

| Layer | Dataset | Primary measurements |
|---|---|---|
| Retrieval | BEIR SciFact | nDCG@10, MAP@10, Recall@10, Precision@10, MRR@10 |
| Single-hop QA | KILT Natural Questions | exact match, token F1, alias accuracy, provenance |
| Multi-hop QA | 2WikiMultiHopQA | answer quality, supporting evidence, evidence path |
| Numerical QA | FinQA | numeric accuracy, program match, execution accuracy |
| General multi-hop development | HotpotQA | answer and supporting-evidence metrics |
| Financial QA development | FinanceBench | retrieval and grounded-answer evaluation |

Generation evaluation additionally records atomic-claim faithfulness,
contradictions, answer relevance, semantic correctness, citation validity and
coverage, semantic context precision/recall, and paired context utilisation.
Official QA runs require a separately configured judge; development mode can
skip it but marks the result incomplete and excludes it from ranking.

## Reproducibility and resumability

Logical document identity is kept separate from byte identity. Vector IDs
include both, preventing two named documents with identical bytes from
overwriting one another. A successful new version is stored before stale
vectors are removed.

Ingestion checkpoints include:

- dataset identifier and version;
- document checksum and logical identity;
- embedding/runtime identity;
- the complete ingestion-configuration fingerprint.

Ablation resume keys include dataset, configuration, environment, pipeline,
and example identity. Successful and terminally failed runs are skipped;
transient failures remain retryable. Results are append-only JSONL with a
transactional SQLite sidecar for fast resume lookup.

Prompt IDs, versions, routes, and SHA-256 hashes are stored in experiment
provenance. Prompt routing can use task and benchmark semantics, but never gold
answers or expected documents from the evaluated split.

## Quick start

Python 3.11 or newer is required.

```bash
git clone https://github.com/nikhiliit/RAG_R.git
cd RAG_R

python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r dependencies/requirements.txt
```

Public defaults live in `config/env/*.example.env`. Create a private local
override when needed:

```bash
cp config/env/hotpotqa.example.env config/env/hotpotqa.local.env
```

Never commit credentials. Supply them through shell environment variables, a
secret manager, or a private copy of the provided template:

```bash
cp config/env/keys.example.env config/env/keys.env
```

The supported secret settings are:

```text
OPENAI_API_KEY=
COHERE_API_KEY=
DATABASE_URL=
READONLY_DATABASE_URL=
NEO4J_URI=
NEO4J_USERNAME=
NEO4J_PASSWORD=
```

The ignored local configuration, downloaded datasets, parsed artifacts,
vector stores, logs, result files, and SQLite indexes are intentionally kept
outside version control.

## Runtime profiles

Three profiles are provided:

| Profile | Generation/embedding | Vector store | Intended use |
|---|---|---|---|
| `api_pg_openai` | OpenAI APIs | PGVector | API-backed experiments |
| `local_chroma_qwen` | local vLLM Qwen services | Chroma | workstation/server experiments |
| `cloud_a100_qwen` | remote vLLM Qwen services | Chroma | separately hosted GPU services |

The local defaults use Qwen3-8B for generation, Qwen3-2B for judging,
Qwen3-VL-Embedding-2B for embeddings, and
`cross-encoder/ms-marco-MiniLM-L-6-v2` for reranking.

Keep vLLM in a separate environment to avoid conflicts with application-side
PyTorch and cross-encoder dependencies:

```bash
conda create -n rag_vllm python=3.11
conda activate rag_vllm
pip install -r dependencies/vllm.txt
```

Start the three services in separate terminals:

```bash
./scripts/vllm_embedding_server.sh   # http://localhost:8001/v1
./scripts/vllm_generation_server.sh  # http://localhost:8000/v1
./scripts/vllm_judge_server.sh       # http://localhost:8002/v1
```

`scripts/vllm_manage.sh` can start, inspect, and stop the services from one
terminal. GPU placement and memory fractions are environment-configurable.

## Dataset workflow

Every dataset uses the same lifecycle:

```bash
./scripts/dataset_local.sh hotpotqa download
./scripts/dataset_local.sh hotpotqa validate
./scripts/dataset_local.sh hotpotqa pilot
./scripts/dataset_local.sh hotpotqa ingest
./scripts/dataset_local.sh hotpotqa verify
./scripts/dataset_local.sh hotpotqa ablate --basic-only --question-limit 5
./scripts/dataset_local.sh hotpotqa ablate
```

Replace `hotpotqa` with `financebench`, `beir-scifact`, `kilt-nq`,
`2wikimultihopqa`, or `finqa`. Dataset-specific wrapper scripts provide the
same commands.

Use `--chunking-strategy simple`, `recursive`, or `semantic`. The same
chunking parameters must be used for ingestion, verification, and ablation;
each distinct configuration gets its own collection, checkpoint, result path,
and environment identity.

Semantic chunking embeds sentences, detects high cosine-distance boundaries,
and applies the configured maximum character count as a hard cap. It therefore
requires the embedding service during ingestion.

## Results

Run summaries with:

```bash
ragforge-results data/hotpotqa/ablation_results.jsonl
```

Each result records pipeline configuration, retrieval traces, generation
metrics, benchmark metrics, latency, token usage where available, failures,
and provenance. Retrieved content is omitted from result files by default to
reduce accidental publication of source data.

Judge calibration and isolated counterfactual context-utilisation diagnostics
are also available:

```bash
ragforge-calibration evaluation/fixtures/judge_calibration.example.jsonl
ragforge-counterfactual evaluation/fixtures/counterfactual.jsonl \
  --dataset-id finqa \
  --output data/evaluation/counterfactual_results.json
```

## Using individual modules

```python
from ingestion import ingest_file

ingest_file("docs/handbook.pdf", collection_name="handbook")
```

```python
from rag_types import get_transformation

transform = get_transformation("multi_query")
result = transform(question, llm, retriever)
```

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

## Development and validation

Install development tools and run the same checks as CI:

```bash
python -m pip install -r dependencies/dev.txt
ruff check .
ruff format --check .
pyright
pytest
python -m build
```

Unit tests use fakes where practical. The vector-storage integration test is
opt-in and requires a disposable backend. Local PostgreSQL and Chroma services
can be started with:

```bash
docker compose -f infra/compose.yaml up -d postgres chroma
```

## Security and data handling

- Archive extraction rejects traversal paths, links, and configured size/count
  overflows.
- Retrieved context is deduplicated and common credential patterns are
  redacted before generation.
- SQL and Cypher helpers reject write-oriented query shapes, but must still use
  least-privilege database accounts.
- Dataset licenses and terms remain the user's responsibility. Corpora and
  derived artifacts are not distributed by this repository.
- Local vLLM and storage services are development defaults; do not expose them
  to untrusted networks without authentication and TLS.

See [SECURITY.md](SECURITY.md) for private reporting and credential handling.

## Current limitations

- Hybrid BM25 currently builds an in-process lexical index from the selected
  collection. This is useful for bounded experiments but is not appropriate
  for very large corpora without replacing it with a persistent lexical
  backend.
- The full 96-pipeline QA protocol is computationally expensive. A judged run
  adds a no-context generation and several narrow evaluator calls per result.
- Automated judge scores require calibration against human-reviewed labels and
  should not be treated as ground truth.
- The framework is synchronous and experiment-oriented; it does not provide an
  authenticated multi-tenant API or production serving layer.

## Further documentation

- [Results and findings: Why More RAG Components Do Not Make a Better RAG System](https://blog-peach-one-79.vercel.app/posts/why-more-rag-components-do-not-make-a-better-rag-system/)
- [2WikiMultiHopQA and FinQA evaluation guide](docs/2wiki-finqa-evaluation-guide.md)
- [Historical HotpotQA local experiment report](docs/hotpotqa-experiment-report.md)
- [Environment configuration](config/env/README.md)
- [Contributing](CONTRIBUTING.md)

## License

Released under the [MIT License](LICENSE).
