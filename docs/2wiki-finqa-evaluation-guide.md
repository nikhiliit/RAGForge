# 2WikiMultiHopQA + FinQA: 96-Configuration Evaluation Guide

This document is the dedicated experiment protocol for evaluating every RAG
configuration in this repository on two complementary datasets:

- **2WikiMultiHopQA** for multi-hop retrieval, supporting evidence, evidence
  ordering, citations, and answer generation.
- **FinQA** for retrieval over financial text and tables, numerical answers,
  units, arithmetic programs, citations, and answer generation.

The commands and metric descriptions below reflect the current implementation
in `data_sources`, `orchestration`, `evaluation`, and `runner`. This is an
end-to-end RAG experiment: both datasets measure retrieval and generation.

## 1. What the experiment compares

`orchestration.matrix.build_pipeline_matrix()` constructs the Cartesian product
of five dimensions:

| Dimension | Values | Count |
|---|---|---:|
| Query strategy | direct, multi-query, HyDE, decomposition, step-back, RAG-Fusion | 6 |
| Search method | vector, hybrid vector+BM25 | 2 |
| Context refinement | disabled, enabled | 2 |
| Cross-encoder reranking | disabled, enabled | 2 |
| Active follow-up retrieval | fixed, active | 2 |

Therefore:

```text
6 × 2 × 2 × 2 × 2 = 96 configurations per dataset
```

With 20 evaluation questions from each dataset:

```text
2Wiki: 20 × 96 = 1,920 runs
FinQA: 20 × 96 = 1,920 runs
Total:             3,840 runs
```

Pipeline IDs encode all five choices. For example:

```text
decomposition__hybrid__refine__rerank__active
```

Provider selection is not an ablation dimension. All 96 configurations use the
same runtime profile, embedding model, generation model, judge, and reranker so
that the orchestration comparison remains controlled.

## 2. How the datasets are represented

### 2WikiMultiHopQA

`data_sources/twowiki.py` deterministically samples rows using the configured
seed. It materializes every title and context passage appearing in the selected
rows as a text document. Supporting facts become evidence references containing:

- Wikipedia-style document title;
- sentence index;
- supporting sentence text;
- expected multi-document path.

The current environment selects 150 development examples with seed 42. The
retrieval corpus is the union of documents supplied in those selected examples,
including their distractors. It is not the whole of Wikipedia. A
`--question-limit 20` run evaluates the first deterministic 20 examples while
retaining the corpus materialized for the configured 150-example dataset.

Generation is instructed to return JSON containing an answer, citations, and an
evidence path. The evidence path contains identifiers rather than private
chain-of-thought.

### FinQA

`data_sources/finqa.py` turns each selected financial report into one structured
text document:

```text
[pre_text_N] narrative before the table
[table]
[table_N] cell | cell | cell
[post_text_N] narrative after the table
```

Gold evidence keys become evidence references. The adapter also records the
gold arithmetic program and execution answer. The current environment selects
150 development examples with seed 42; `--question-limit 20` evaluates the
first deterministic 20.

Generation is instructed to return JSON containing the numeric answer, unit,
scale, executable program, abstention flag, and citations.

## 3. Retrieval behavior

Every configuration first builds a query plan:

- `direct`: retrieve with the original question.
- `multi_query`: add four generated query rewrites and merge unique results.
- `hyde`: retrieve with a generated hypothetical answer passage.
- `decomposition`: retrieve independently for three generated subquestions.
- `step_back`: retrieve with the original and one broader question.
- `rag_fusion`: retrieve across rewrites and combine rankings with reciprocal
  rank fusion.

Vector search uses the persistent Chroma collection configured for the dataset.
Hybrid search combines vector retrieval with an in-process BM25 index using
reciprocal-rank fusion. Unlike full KILT, the bounded 2Wiki and FinQA corpora make
this BM25 implementation reasonable for a pilot experiment.

The default retrieval parameters are:

```text
RAG_RETRIEVAL_K=10
RAG_CANDIDATE_K=30
RAG_GENERATION_TOP_N=8
RAG_MAX_ACTIVE_ROUNDS=2
```

Refinement performs embedding-based redundancy removal, an LLM relevance
decision, and LLM evidence extraction. Reranking uses
`cross-encoder/ms-marco-MiniLM-L-6-v2`. Both dataset environments set
`RERANK_DEVICE=cpu` so the cross-encoder does not compete with vLLM for GPU
memory.

Active configurations allow the generator to request up to two additional
retrieval rounds. Initial and active retrieval traces are stored separately.

## 4. Metrics produced

### Retrieval metrics for both datasets

The runner evaluates initial retrieval and the combined initial+active context:

- document Hit@K;
- document Precision@K;
- document Recall@K;
- document MRR;
- evidence-text Hit@K, Precision@K, Recall@K, and MRR when evidence text exists;
- joint document hit rate;
- deterministic context precision;
- deterministic context recall;
- semantic context precision and recall from the judge.

The evidence matcher first requires the correct document ID. Evidence text then
matches by normalized substring or by at least 60% evidence-token recall.

### 2Wiki deterministic generation metrics

- exact match;
- token F1;
- alias accuracy;
- answerability accuracy;
- evidence-path accuracy;
- joint answer/evidence score.

The implemented evidence-path score checks whether all expected supporting
documents were retrieved and appeared in their expected order. It currently
uses expected document IDs, not the free-form `reasoning_steps` strings stored
by the adapter.

### FinQA deterministic generation metrics

- exact match and token F1;
- numeric accuracy with absolute and relative tolerances;
- program exact match;
- program execution accuracy;
- answerability accuracy;
- joint score.

The program executor intentionally supports a small allow-listed language:
`add`, `subtract`, `multiply`, `divide`, `exp`, and `greater`, including `#N`
references to previous program results.

### Judge-based generation metrics for both datasets

The separate judge produces:

- atomic-claim faithfulness;
- supported, contradicted, and unsupported claim counts;
- answer relevance;
- reference-based semantic correctness;
- citation validity, precision, and coverage;
- semantic context precision and recall;
- paired with-context/without-context utilisation;
- per-claim audit records.

An official run requires the judge. `--development-without-judge` is only for
plumbing tests and produces incomplete, non-reportable generation evaluation.

## 5. Computational cost

Each of the 3,840 pipeline runs makes at least:

1. one answer-generation call;
2. one no-context baseline call;
3. nine narrow evaluator calls.

That is a minimum of 42,240 model calls before query transformation, refinement,
or active retrieval. Non-direct query strategies add planning calls. Active
pipelines may add two generation calls. Refinement is especially expensive: it
can make relevance and extraction calls for many of the candidate chunks,
although those calls run concurrently in bounded thread pools.

Run a three-question full-matrix smoke test before committing to 20 questions.

## 6. Environment setup

Use Python 3.11 for the application:

```bash
cd /path/to/ragforge-modules

conda create -n agentic_ai python=3.11 -y
conda activate agentic_ai
python -m pip install --upgrade pip
python -m pip install -r dependencies/requirements.txt
```

Verify the current checkout:

```bash
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
python -m pyright --pythonpath "$CONDA_PREFIX/bin/python"
```

Install vLLM in a separate Python 3.11 environment on a Linux NVIDIA machine:

```bash
conda create -n rag_vllm python=3.11 -y
conda activate rag_vllm
python -m pip install --upgrade pip
python -m pip install -r dependencies/vllm.txt
```

Do not install vLLM into `agentic_ai`; its PyTorch/CUDA dependency stack can
conflict with the application-side reranker and document-processing packages.

## 7. Download and validate

Return to the application environment:

```bash
conda activate agentic_ai
cd /path/to/ragforge-modules
```

Download and materialize both datasets:

```bash
./scripts/twowiki_local.sh download
./scripts/twowiki_local.sh validate

./scripts/finqa_local.sh download
./scripts/finqa_local.sh validate
```

`validate` must report `invalid=0` for both datasets.

## 8. Start the model services

The configured services are:

| Role | Model | Default port |
|---|---|---:|
| Embedding | `Qwen/Qwen3-VL-Embedding-2B` | 8001 |
| Generation | `Qwen/Qwen3-8B` | 8000 |
| Judge | `Qwen/Qwen3-2B` | 8002 |

With three GPUs:

```bash
conda activate rag_vllm
cd /path/to/ragforge-modules

VLLM_EMBEDDING_CUDA_VISIBLE_DEVICES=0 \
VLLM_LLM_CUDA_VISIBLE_DEVICES=1 \
VLLM_JUDGE_CUDA_VISIBLE_DEVICES=2 \
VLLM_JUDGE_GPU_MEMORY_UTILIZATION=0.80 \
VLLM_LLM_EXTRA_ARGS="--enable-auto-tool-choice --tool-call-parser hermes" \
./scripts/vllm_manage.sh both
```

The tool-calling flags are mandatory for the `active` half of the matrix. Check
the services before ingestion or evaluation:

```bash
./scripts/vllm_manage.sh status
curl --fail http://127.0.0.1:8001/v1/models
curl --fail http://127.0.0.1:8000/v1/models
curl --fail http://127.0.0.1:8002/v1/models
```

When the application runs on a different machine, change the `VLLM_*_BASE_URL`
values in both dataset environment files. The CUDA server must either bind its
services to an accessible protected interface or be reached through SSH
forwarding; the server scripts bind to `127.0.0.1` by default.

## 9. Ingest the corpora

Run a one-document pilot, then complete resumable ingestion:

```bash
conda activate agentic_ai

./scripts/twowiki_local.sh pilot
./scripts/twowiki_local.sh verify
./scripts/twowiki_local.sh ingest
./scripts/twowiki_local.sh verify

./scripts/finqa_local.sh pilot
./scripts/finqa_local.sh verify
./scripts/finqa_local.sh ingest
./scripts/finqa_local.sh verify
```

The 2Wiki environment uses semantic chunking; sentence embeddings therefore
require the embedding endpoint during ingestion. FinQA uses recursive chunking.
Ingestion checkpoints include dataset version, document checksum, runtime, and
the complete ingestion-configuration fingerprint. Re-running unchanged
ingestion skips successful documents.

## 10. Validate the full matrix on three questions

First test direct vector RAG:

```bash
./scripts/twowiki_local.sh ablate --basic-only --question-limit 3
./scripts/finqa_local.sh ablate --basic-only --question-limit 3
```

Then exercise all 96 configurations:

```bash
./scripts/twowiki_local.sh ablate --question-limit 3
./scripts/finqa_local.sh ablate --question-limit 3
```

Expected scheduled count for each full-matrix smoke test:

```text
3 questions × 96 configurations = 288 runs
```

Do not begin the 20-question runs until the command summaries report
`failed=0`. Inspect `.vllm_logs/` if active configurations fail and inspect the
JSONL failure records for configuration, parsing, timeout, or resource errors.

## 11. Run all 96 configurations on 20 questions

Run datasets sequentially unless the model endpoints have deliberately
provisioned concurrency capacity:

```bash
./scripts/twowiki_local.sh ablate --question-limit 20
./scripts/finqa_local.sh ablate --question-limit 20
```

Both runs are resumable. The earlier three-question results are skipped and the
remaining 17 questions continue under the same dataset, runtime, prompt, and
configuration fingerprint.

Each command prints its exact result path. Paths contain the chunking variant
and configuration fingerprint; copy the printed paths rather than guessing
them.

## 12. Analyze results

Summarize each result file separately:

```bash
python -m runner.analyze /exact/path/to/twowiki-results.jsonl --top 10
python -m runner.analyze /exact/path/to/finqa-results.jsonl --top 10
```

The output contains:

- `pipelines`: configurations passing the analyzer's aggregate thresholds;
- `excluded_pipelines`: incomplete or aggregate-threshold-failing
  configurations;
- mean benchmark, retrieval, generation, and latency metrics per pipeline.

Do not merge the two primary metrics into one number. Rank 2Wiki primarily by
`mean_benchmark_joint_score` and FinQA by
`mean_benchmark_numeric_accuracy`. Then compare common dimensions across
datasets:

1. Did hybrid retrieval increase context recall?
2. Did reranking improve MRR or context precision?
3. Did decomposition help 2Wiki but hurt or add cost on FinQA?
4. Did retrieval gains translate into answer correctness?
5. Did active retrieval improve combined retrieval over initial retrieval?
6. What latency and model-call cost bought each improvement?

For 20 questions, one example changes a mean by five percentage points. Treat
the experiment as a configuration-selection pilot. Report raw per-question
results or uncertainty intervals, and validate the finalists on a larger sample
before making strong quality claims.

## 13. Important implementation caveats

### Analyzer eligibility is aggregate, not strictly per-run

`runner.analyze` currently applies thresholds to pipeline means. Although the
runner stores `gate_passed` and per-run failures such as
`task_correctness<1`, the analyzer does not require every individual run to
pass. Interpret `pipelines` as passing aggregate analyzer thresholds, not as a
guarantee that every run passed every release gate.

### Structured generation is prompt-enforced

The generation output contract is communicated through the prompt, but the
final answer is not schema-validated or automatically repaired. Malformed JSON
falls back to raw answer scoring and normally loses citation/program credit.
Inspect malformed-output rates when comparing pipelines.

### Evidence-path semantics are simplified

2Wiki stores detailed reasoning-step strings, but the deterministic path metric
currently evaluates the order of expected supporting document IDs. Describe it
as document evidence-path accuracy rather than full reasoning-chain accuracy.

### Checkpoint identity versus question limit

The dataset environment fixes a deterministic 150-example manifest. The CLI
`--question-limit` controls which examples the runner executes; it does not
change the indexed corpus. This is why a three-question smoke run can be safely
resumed into a 20-question run.

## 14. Suggested experiment report

For each dataset, record:

- dataset version, split, seed, and question IDs;
- all provenance and configuration fingerprints;
- model names and endpoint versions;
- chunking strategy and embedding model;
- successful, failed, retried, and skipped run counts;
- malformed structured-output count;
- initial and combined retrieval metrics;
- deterministic task metrics;
- judge metrics and calibration information;
- mean, median, and tail latency;
- model, embedding, and reranker call counts;
- ranking method and any exclusions.

Finally, compare configuration effects rather than only the top pipeline. The
main scientific value of this matrix is determining which retrieval and
generation stages generalize across multi-hop textual QA and numerical
financial QA.

## 15. Stop services

```bash
conda activate rag_vllm
cd /path/to/ragforge-modules
./scripts/vllm_manage.sh status
./scripts/vllm_manage.sh stop
```
