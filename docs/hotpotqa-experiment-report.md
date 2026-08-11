# Historical HotpotQA local ablation report

> This report records one hardware-specific development run. It is retained
> for reproducibility and troubleshooting; it is not a general benchmark
> claim or a guarantee of performance on other systems.

**Purpose of this document:** a complete, self-contained account of what was set up, what was
run, every quirk/bug hit along the way and how it was fixed, and the resulting numbers — written
so that another agent (human or LLM) picking up this repo cold can understand the full picture
without re-deriving any of it. Written 2026-07-29 on a single-GPU Vast.ai instance.

---

## 1. What this repo is

`RAGForge Modules` (`/workspace/RAG_R`) is a composable RAG library plus a dataset-neutral
**96-pipeline ablation runner**. The matrix crosses 5 dimensions:

- `query_strategy`: `direct`, `multi_query`, `hyde`, `decomposition`, `step_back`, `rag_fusion` (6)
- `search_method`: `vector`, `hybrid` (2)
- `refine`: on/off (2)
- `rerank`: on/off (2)
- `active_retrieval` (agentic retry via a tool call mid-generation): `fixed`/`active` (2)

6 × 2 × 2 × 2 × 2 = **96 pipeline configurations**, each run over the same dataset/example set so
they're directly comparable. Pipeline IDs are literally the dimension values joined with `__`,
e.g. `step_back__hybrid__no_refine__rerank__active`.

Evaluation is via an LLM judge that scores each generated answer on three axes:
`faithfulness` (grounded in retrieved context?), `answer_relevance` (directly answers the
question?), `answer_correctness` (agrees with the reference answer, paraphrase-tolerant?) — all
in `[0, 1]`.

Everything below concerns the **HotpotQA** dataset specifically (distractor dev split, seed 42,
limited to 150 examples — see `config/env/hotpotqa.local.env`). A second dataset, FinanceBench,
uses the identical workflow via `./scripts/financebench_local.sh` but was not run in this session.

---

## 2. Environment this was run on

- Vast.ai GPU instance, PyTorch base image, **1× NVIDIA A100 80GB PCIe** (vLLM/torch report the
  usable total as **79.25 GiB**, slightly below the nominal 80GB/81920MiB `nvidia-smi` figure).
- `/workspace` on this instance is **not** a persistent volume — nothing here survives
  recycle/destroy, only stop/start. If this data matters long-term, copy it off-box.
- Conda (miniforge3) at `/opt/miniforge3`, already initialized in `.bashrc`.
- Two conda environments, kept separate deliberately (vLLM pins its own torch/CUDA/torchcodec
  stack that would otherwise conflict with the app's local cross-encoder reranker):
  - **`agentic_ai`** (Python 3.11) — the application: ingestion, orchestration, ablation runner.
    Installed via `dependencies/requirements.txt`.
  - **`rag_vllm`** (Python 3.11) — vLLM only (`dependencies/vllm.txt`, vLLM **0.26.0**), runs the
    three model servers below.

### Setup commands actually used

```bash
cd /workspace/RAG_R
conda create -n agentic_ai python=3.11 -y
conda activate agentic_ai
./scripts/hotpotqa_local.sh bootstrap      # pip installs dependencies/requirements.txt

conda create -n rag_vllm python=3.11 -y
conda activate rag_vllm
pip install -r dependencies/vllm.txt
```

---

## 3. The three local model servers

| Role | Model | Port | Backend script |
|---|---|---|---|
| Embedding | `Qwen/Qwen3-VL-Embedding-2B` | 8001 | `scripts/vllm_embedding_server.sh` |
| Generation | `Qwen/Qwen3-8B` | 8000 | `scripts/vllm_generation_server.sh` |
| Judge | `Qwen/Qwen3-2B` | 8002 | `scripts/vllm_judge_server.sh` |

Reranker is **not** a vLLM server — it's a local PyTorch cross-encoder
(`cross-encoder/ms-marco-MiniLM-L-6-v2`, `RERANK_BACKEND=local`) loaded in-process by whichever
process runs ingestion/ablation (the `agentic_ai` env). This matters for §5.2.

All three (plus the app's reranker) share **one GPU** in this session — the README recommends
separate GPUs per server when available; this session did not have that luxury, which is the
direct cause of both quirks below.

### 3.1 Final working launch commands (after fixes in §5)

```bash
# terminal / background, env: rag_vllm
VLLM_EMBEDDING_MAX_MODEL_LEN=3072 VLLM_EMBEDDING_GPU_MEMORY_UTILIZATION=0.20 \
  ./scripts/vllm_manage.sh embedding

VLLM_JUDGE_GPU_MEMORY_UTILIZATION=0.28 \
  ./scripts/vllm_manage.sh judge

VLLM_LLM_GPU_MEMORY_UTILIZATION=0.50 \
VLLM_LLM_EXTRA_ARGS="--enable-auto-tool-choice --tool-call-parser hermes" \
  ./scripts/vllm_manage.sh generation

./scripts/vllm_manage.sh status   # sanity check all three are "running"
```

Logs: `.vllm_logs/{embedding,generation,judge}.log`. PIDs: `.vllm_pids/`.

---

## 4. Data

- Source: HotpotQA distractor dev split, downloaded to
  `data/hotpotqa/hotpot_dev_distractor_v1.json` (~7,405 examples total; this run used 150,
  `HOTPOTQA_SEED=42`, `HOTPOTQA_EXAMPLE_LIMIT=150` in `config/env/hotpotqa.local.env`).
- `dataset_version` recorded in every result row: `distractor-dev-seed-42-limit-150`.
- Materialized source documents: `data/hotpotqa/documents/`; raw ingested bytes:
  `data/raw/<hash>/...`.

```bash
conda activate agentic_ai
./scripts/hotpotqa_local.sh download
./scripts/hotpotqa_local.sh validate
```

---

## 5. Ingestion

Chunking config used throughout this run (all defaults except explicitly noted):

| Setting | Value |
|---|---|
| `CHUNKING_STRATEGY` | `semantic` |
| `CHUNK_MAX_CHARACTERS` | 3000 |
| `CHUNK_OVERLAP_CHARS` | 200 |
| `SEMANTIC_BREAKPOINT_PERCENTILE` | 90 |
| `SEMANTIC_EMBEDDING_BATCH_SIZE` | 64 |

Semantic chunking splits into sentences, embeds each sentence via the vLLM embedding server,
computes cosine distance between adjacent sentence embeddings, and cuts a chunk boundary wherever
that distance exceeds the 90th-percentile threshold (with `CHUNK_MAX_CHARACTERS` as a hard cap
regardless).

Vector store: Chroma at `data/chroma/hotpotqa`, collection name
`hotpotqa_qwen3vl2b_vllm_v1_semantic_c3000_o200_p90_cfgd8388dec7261` (the trailing hex is an
ingestion-config fingerprint — any chunking/embedding-parameter change produces a *different*
collection, checkpoint, and result path automatically, so configs never silently collide).

Ingestion checkpoint (resumable, skips already-ingested docs):
`data/hotpotqa/ingestion_qwen3vl2b_vllm_semantic_c3000_o200_p90_cfgd8388dec7261.jsonl`

```bash
conda activate agentic_ai
./scripts/hotpotqa_local.sh pilot     # ingest 1 doc as a smoke test
./scripts/hotpotqa_local.sh ingest    # full corpus
./scripts/hotpotqa_local.sh verify
```

---

## 6. Quirks discovered and how they were fixed

These cost real debugging time and **will recur** if the servers are ever restarted without the
fixes below. Both are now also documented in `README.md`.

### 6.1 `gpu_memory_utilization` is a fraction of *total* card memory, not of what's free

**Symptom:** starting the judge server last (after embedding + generation were already up) with
`VLLM_JUDGE_GPU_MEMORY_UTILIZATION=0.15` failed:
```
INFO ... Available KV cache memory: -15.29 GiB
ValueError: No available memory for the cache blocks. Try increasing `gpu_memory_utilization`...
```
Retrying with `0.85` failed the *other* way, with a much clearer message:
```
ValueError: Free memory on device cuda:0 (27.26/79.25 GiB) on startup is less than desired
GPU memory utilization (0.85, 67.36 GiB). Decrease GPU memory utilization or reduce GPU memory
used by other processes.
```

**Root cause:** vLLM computes its target as `gpu_memory_utilization × total_device_memory` and
requires that target to fit within memory that is *actually free at that moment* — which already
reflects every sibling process (embedding + generation had already claimed most of the 80GB
card). Naively picking fractions that sum to ≤ 1.0 across servers is not sufficient, because the
real constraint is about actual free bytes at each server's individual startup time, not a clean
partition of the total.

**Fix:** before starting each additional server on a shared GPU, check real free memory —
`nvidia-smi --query-gpu=memory.free,memory.total --format=csv` — and pick
`gpu_memory_utilization` so `fraction × total` sits safely under that free figure. In this
session that landed on embedding `0.20`, generation `0.50`, judge `0.28` (order: embedding →
generation → judge). vLLM's own error message on failure already tells you the exact ceiling to
retry under, so a failed start is self-diagnosing.

### 6.2 Active-retrieval pipelines need explicit tool-calling flags on the generation server

**Symptom:** every pipeline with `active_retrieval=True` (pipeline ID ends `__active`) failed
100% of its examples:
```
error=Error code: 400 - {'error': {'message': '"auto" tool choice requires
--enable-auto-tool-choice and --tool-call-parser to be set', 'type': 'BadRequestError', ...}}
```

**Root cause:** `active_retrieval` pipelines give the model a `retrieve` tool it can call
mid-generation if the initial context is insufficient (see `GENERAL_GENERATION_SYSTEM` in
`prompting/templates.py`), which means the app sends `tool_choice="auto"`. vLLM's OpenAI-compatible
server rejects `tool_choice="auto"` unless tool-calling was explicitly enabled at server start.
`scripts/vllm_generation_server.sh` does not enable it by default.

**Fix:** pass extra flags via the script's existing `VLLM_LLM_EXTRA_ARGS` hook:
```bash
VLLM_LLM_EXTRA_ARGS="--enable-auto-tool-choice --tool-call-parser hermes" \
  ./scripts/vllm_generation_server.sh
```
`hermes` is the correct parser for Qwen3's ChatML/Hermes-style tool-call output — this was
**verified live**, not assumed, with a direct `curl` to `/v1/chat/completions` with a dummy
`get_weather` tool and `tool_choice: "auto"`; the response correctly returned
`finish_reason: "tool_calls"` with a well-formed `function.arguments` JSON payload. (vLLM 0.26.0
also ships `qwen3_xml` / `qwen3_coder` parsers registered to the same underlying
`Qwen3EngineToolParser`, tuned for the Coder variant — `hermes` is the one confirmed working for
plain `Qwen/Qwen3-8B` chat output.)

Non-active pipelines are unaffected since they never send `tool_choice`.

### 6.3 Local reranker OOMs intermittently during the full 96-pipeline run (STILL UNRESOLVED)

**Symptom:** in the full run (§8), 239/14400 rows failed, 100% with `CUDA out of memory`,
concentrated exclusively in the 24 pipelines combining `hybrid` search + `rerank=True`:

```
"exception_type": "OutOfMemoryError",
"message": "CUDA out of memory. Tried to allocate 56.00 MiB. GPU 0 has a total capacity of
79.25 GiB of which 47.62 MiB is free. Process 1255944 has 15.05 GiB memory in use.
Process 1266968 has 22.11 GiB memory in use. Process 1282514 has 41.24 GiB memory in use.
Process 1291140 has 776.00 MiB memory in use. ..."
```

**Root cause:** the local cross-encoder reranker runs as plain PyTorch inside the `agentic_ai`
app process — unlike the three vLLM servers, it has **no memory budget/cap** (`RERANK_DEVICE` env
var exists in `settings.py`/`RerankSettings` to force `cpu` or a specific device but was not set
this run). With the three vLLM servers already holding ~79/79.25 GiB combined, the reranker's own
forward-pass allocations have essentially zero headroom, and `hybrid` search pipelines feed it a
larger reranking candidate pool (`RAG_CANDIDATE_K=30`) than `vector`-only pipelines, which is
plausibly why failures cluster there specifically.

**Not yet fixed.** Two options, not yet applied:
1. Set `RERANK_DEVICE=cpu` for the `agentic_ai` process (slower reranking, but removes GPU
   contention entirely).
2. Lower one of the three vLLM servers' `gpu_memory_utilization` further to leave dedicated
   headroom for the reranker, then retry.

**Important operational note:** these 239 failures are recorded with `"retryable": false`
(`failure.category = "internal"`), and per `runner/results.py::resumable_keys`, **non-retryable
failures are permanently treated as terminal** — simply re-running `ablate` again will **not**
retry them; they'll just be skipped again (same as successful rows). To actually fill them in,
their specific rows must be removed from the results JSONL *and* its `.sqlite3` resume index
before re-running `ablate` (after applying one of the fixes above). This was flagged to the user
but **not yet done** as of this document.

---

## 7. Results — Basic RAG only (`--basic-only`, before the full matrix)

Pipeline `direct__vector__no_refine__no_rerank__fixed` (`QueryStrategy.DIRECT` +
`SearchMethod.VECTOR`, no refine/rerank/active — the intentionally weakest baseline in the
matrix), 150/150 examples succeeded, 0 failed.

| Metric | Value |
|---|---|
| Mean latency | 0.67s |
| **Faithfulness** | 0.41 |
| **Answer relevance** | 0.46 |
| **Answer correctness** | 0.40 |
| Document hit rate | 0.80 |
| Document precision / recall | 0.198 / 0.59 |
| Document MRR | 0.64 |
| Evidence-text hit rate | 0.75 |
| Joint document hit rate (both bridge docs retrieved) | **0.38** |
| Context precision / recall | 0.51 / 0.60 |

### 7.1 Deep-dive: why Basic RAG scores were low (root-cause investigation)

Three hypotheses were tested against the raw per-example JSONL rows (not assumed):

**Hypothesis 1 — answer format mismatch (verbose sentences vs. HotpotQA's terse gold answers):
ruled out.** Generated answers are never terse (min 7 words, median 21, mean 25.3 words vs.
gold answers like `"1952"` or `"no"`), but verbosity does not correlate with lower scores —
longer answers (>20 words, n=82) scored *higher* mean correctness (0.433) than medium ones
(6–20 words, n=68, 0.368). The judge prompt (`evaluation/generation.py::_judge_prompt`) also
explicitly instructs `"allowing explanatory text, paraphrasing, and equivalent dates or
numbers"`.

**Hypothesis 2 — judge (Qwen3-2B) harshness/inconsistency: real, but a minor secondary effect.**
Spot-checking 8 examples where retrieval *did* find both bridge documents (`joint_hit=1`) but
`answer_correctness` was still scored `< 0.5` found ~2/8 clear judge mis-grades — e.g. a yes/no
question where the model's answer literally concludes "the answer is no" against gold `"no"`
was scored `0.0`; another where the model said "BBC Radio 1" against gold "BBC" (a more specific
correct answer) also scored `0.0`. Real, but only explains a minority of low scores.

**Hypothesis 3 — retrieval failing to find both required documents for multi-hop questions:
the dominant cause, confirmed quantitatively.** HotpotQA questions require evidence from *two*
Wikipedia articles; Basic RAG issues one direct vector query with no decomposition, so it often
misses one of the two. Splitting the 150 examples on `joint_document_hit_at_k`:

| Both bridge docs retrieved? | n | Refusal rate | Mean answer_correctness |
|---|---|---|---|
| Yes (`joint_hit=1`) | 57 | 12.3% | **0.71** |
| No (`joint_hit=0`) | 93 | 75.3% | **0.22** |

**51.3% of all 150 answers (77/150) were the literal refusal string**
`"I don't have an answer regarding '{question}'."` — dictated verbatim by the grounded-generation
system prompt (`GENERAL_GENERATION_SYSTEM` / `GENERAL_GENERATION_USER` in
`prompting/templates.py`) whenever the model judges retrieved context insufficient, and this
fires almost exactly when retrieval missed a required document. The model is behaving correctly
per its instructions (avoiding hallucination); it simply isn't given enough context most of the
time under Basic RAG's single-query retrieval. This is *by design* — Basic RAG exists specifically
to be beaten by the multi-hop-aware strategies in the full matrix, which is exactly what §8 shows.

---

## 8. Results — Full 96-pipeline ablation matrix

```bash
conda activate agentic_ai
./scripts/hotpotqa_local.sh ablate
```

Results file:
`data/hotpotqa/ablation_qwen3_8b_qwen3_2b_qwen3vl2b_vllm_semantic_c3000_o200_p90_cfgd8388dec7261.jsonl`
(147MB, 14,400 rows = 96 pipelines × 150 examples) + `.sqlite3` resume index (9.9MB).

Summarize any results file with:
```bash
python -m runner.analyze <path.jsonl>          # or: ragforge-results <path.jsonl> [--top N]
```

**Totals: 14,161/14,400 succeeded (98.3%), 239 failed** — all GPU-OOM in the local reranker,
see §6.3. Failures are concentrated in 24/96 `hybrid + rerank` pipelines (worst:
`step_back__hybrid__no_refine__rerank__active` at 27/150 failed); all other 72 pipelines
completed all 150 examples cleanly.

**Overall weighted mean `answer_correctness` across all successful runs: 0.494** (vs. 0.40 for
Basic RAG alone — confirms the multi-hop-aware strategies help, consistent with §7.1's diagnosis).

### 8.1 Top 5 pipelines by answer_correctness

| Pipeline | n | Correctness | Faithfulness | Relevance |
|---|---|---|---|---|
| `step_back__hybrid__no_refine__rerank__active` | 123 | **0.663** | 0.637 | 0.805 |
| `step_back__hybrid__no_refine__rerank__fixed` | 124 | 0.653 | 0.644 | 0.810 |
| `direct__hybrid__no_refine__rerank__active` | 150 | 0.640 | 0.612 | 0.747 |
| `direct__hybrid__no_refine__rerank__fixed` | 150 | 0.637 | 0.615 | 0.763 |
| `decomposition__hybrid__no_refine__rerank__fixed` | 124 | 0.633 | 0.627 | 0.789 |

### 8.2 Bottom 5 pipelines by answer_correctness

| Pipeline | n | Correctness |
|---|---|---|
| `decomposition__vector__no_refine__no_rerank__fixed` | 150 | 0.329 |
| `decomposition__hybrid__no_refine__no_rerank__active` | 150 | 0.350 |
| `decomposition__hybrid__no_refine__no_rerank__fixed` | 150 | 0.353 |
| `hyde__vector__refine__rerank__active` | 150 | 0.360 |
| `decomposition__vector__no_refine__no_rerank__active` | 150 | 0.361 |

### 8.3 Weighted mean answer_correctness by dimension (all 96 pipelines, weighted by successful `n`)

| Dimension | Value | Mean correctness | n |
|---|---|---|---|
| `search_method` | **hybrid** | **0.5455** | 6,970 |
| `search_method` | vector | 0.4436 | 7,191 |
| `rerank` | **rerank** | **0.5218** | 6,961 |
| `rerank` | no_rerank | 0.4667 | 7,200 |
| `query_strategy` | **rag_fusion** | **0.5334** | 2,345 |
| `query_strategy` | multi_query | 0.5200 | 2,344 |
| `query_strategy` | step_back | 0.5052 | 2,339 |
| `query_strategy` | direct | 0.4827 | 2,400 |
| `query_strategy` | decomposition | 0.4639 | 2,339 |
| `query_strategy` | hyde (worst) | 0.4584 | 2,394 |
| `refine` | no_refine | 0.5048 | 6,978 |
| `refine` | refine | 0.4830 | 7,183 |
| `active_retrieval` | active | 0.4946 | 7,082 |
| `active_retrieval` | fixed | 0.4929 | 7,079 |

**Reading this:**
- **`hybrid` search is the single biggest lever** (+0.10 correctness over `vector`-only) — makes
  sense given §7.1's finding that missed bridge documents are the dominant failure mode; hybrid
  (vector + BM25) simply finds more of the required documents.
- **Reranking helps consistently** (+0.055).
- Among query strategies, **`rag_fusion` wins**, **`hyde` is worst** — HyDE's hypothetical-document
  approach appears to hurt more than it helps on this dataset/model combination.
- **`refine` slightly *hurts*** (-0.022) — worth investigating further, counter to the usual
  assumption that a refine/filter step should only help.
- **Active retrieval (agentic tool-calling) is basically a wash** (+0.002) — the extra retrieval
  rounds it enables aren't paying off much here, despite the setup cost in §6.2.

---

## 9. Open items / suggested next steps for whoever continues this

1. **Fix §6.3** (reranker OOM) — set `RERANK_DEVICE=cpu` or lower a vLLM server's
   `gpu_memory_utilization`, then delete the 239 failed rows (by `environment_id` +
   `pipeline_id` + `example_id`) from both the `.jsonl` and `.sqlite3`, and re-run `ablate` to
   fill them in. Until then, treat the 24 affected `hybrid+rerank` pipelines' numbers as based on
   ~123-127/150 examples rather than the full 150 (still directly comparable to each other, just
   slightly higher sampling noise).
2. **Investigate why `refine` underperforms** — check `REFINE_FILTER_GENERAL` /
   `REFINE_EXTRACT_GENERAL` prompts in `prompting/templates.py` and whether the filter step is
   discarding needed evidence for multi-hop questions.
3. **Investigate why `hyde` underperforms** — plausibly the hypothetical-document generation step
   (`HYDE_GENERAL` prompt) produces passages that drift from the actual bridge entities needed for
   2-hop questions; worth comparing HyDE's `joint_document_hit_rate` against `direct`'s.
4. Only HotpotQA was run this session; FinanceBench (`./scripts/financebench_local.sh`) uses the
   identical workflow and has not been touched.
5. `RAG_PROFILE=local_chroma_qwen` was in effect throughout (see `config/env/hotpotqa.local.env`).

---

## 10. Reference — all file/data locations mentioned above

| What | Path |
|---|---|
| Env config | `config/env/hotpotqa.local.env` |
| Gold dataset | `data/hotpotqa/hotpot_dev_distractor_v1.json` |
| Materialized docs | `data/hotpotqa/documents/` |
| Raw ingested bytes | `data/raw/` |
| Ingestion checkpoint | `data/hotpotqa/ingestion_qwen3vl2b_vllm_semantic_c3000_o200_p90_cfgd8388dec7261.jsonl` |
| Vector store | `data/chroma/hotpotqa/` (collection `hotpotqa_qwen3vl2b_vllm_v1_semantic_c3000_o200_p90_cfgd8388dec7261`) |
| Full 96-pipeline ablation results | `data/hotpotqa/ablation_qwen3_8b_qwen3_2b_qwen3vl2b_vllm_semantic_c3000_o200_p90_cfgd8388dec7261.jsonl` (+ `.sqlite3`) |
| vLLM server logs | `.vllm_logs/{embedding,generation,judge}.log` |
| vLLM server PIDs | `.vllm_pids/` |
| Judge/generation/correctness prompt | `evaluation/generation.py` (`_judge_prompt`) |
| Grounded-generation prompt (refusal string source) | `prompting/templates.py` (`GENERAL_GENERATION_SYSTEM`, `GENERAL_GENERATION_USER`) |
| Pipeline matrix definition | `orchestration/matrix.py` |
| Rerank device override | `settings.py` (`RerankSettings`, env var `RERANK_DEVICE`) |
| This report | `EXPERIMENT_REPORT.md` (repo root) |

**Note on the ablation results file:** all `data/` is gitignored (see `.gitignore`) — none of the
above (including this experiment's raw results) is or should be committed to git. Only the
narrative/analysis (this document, README.md) belongs in version control.
