"""Download, prepare, ingest, and verify local datasets."""

import argparse
import logging
import os
from dataclasses import dataclass
from pathlib import Path

from data_sources.contracts import DatasetEndpoint
from data_sources.financebench import FinanceBenchEndpoint
from data_sources.financebench_download import (
    DEFAULT_QUESTIONS_URL,
    download_financebench,
    validate_financebench_files,
)
from data_sources.hotpotqa import (
    DEFAULT_HOTPOTQA_URL,
    HotpotQaEndpoint,
    download_hotpotqa,
)
from data_sources.ingestion import ingest_dataset_resumable
from settings import IngestionSettings
from observability import configure_logging, configure_telemetry


@dataclass(frozen=True)
class Workflow:
    endpoint: DatasetEndpoint
    checkpoint_path: Path
    collection_name: str
    result_path: Path


def _chunking_variant() -> str | None:
    settings = IngestionSettings.from_env()
    if (
        settings.chunking_strategy == "simple"
        and settings.chunk_max_characters == 3000
        and settings.chunk_overlap_chars == 200
    ):
        return None
    variant = (
        f"{settings.chunking_strategy}"
        f"_c{settings.chunk_max_characters}"
        f"_o{settings.chunk_overlap_chars}"
    )
    if settings.chunking_strategy == "semantic":
        percentile = f"{settings.semantic_breakpoint_percentile:g}".replace(
            ".",
            "_",
        )
        variant += f"_p{percentile}"
    return variant


def _variant_name(value: str) -> str:
    variant = _chunking_variant()
    return value if variant is None else f"{value}_{variant}"


def _variant_path(path: Path) -> Path:
    variant = _chunking_variant()
    if variant is None:
        return path
    return path.with_name(f"{path.stem}_{variant}{path.suffix}")


def _financebench_workflow() -> Workflow:
    questions = Path(
        os.getenv(
            "FINANCEBENCH_QUESTIONS_PATH",
            "data/financebench/questions.jsonl",
        )
    )
    pdfs = Path(
        os.getenv("FINANCEBENCH_PDF_DIRECTORY", "data/financebench/pdfs")
    )
    endpoint = FinanceBenchEndpoint(questions, pdfs)
    return Workflow(
        endpoint=endpoint,
        checkpoint_path=_variant_path(
            Path(
                os.getenv(
                    "FINANCEBENCH_INGESTION_CHECKPOINT",
                    "data/financebench/ingestion.jsonl",
                )
            )
        ),
        collection_name=_variant_name(
            os.getenv(
                "FINANCEBENCH_COLLECTION",
                "financebench_bge_v1",
            )
        ),
        result_path=_variant_path(
            Path(
                os.getenv(
                    "FINANCEBENCH_ABLATION_RESULTS",
                    "data/financebench/ablation_results.jsonl",
                )
            )
        ),
    )


def _hotpotqa_endpoint() -> HotpotQaEndpoint:
    raw_limit = os.getenv("HOTPOTQA_EXAMPLE_LIMIT", "150")
    return HotpotQaEndpoint(
        os.getenv(
            "HOTPOTQA_DATASET_PATH",
            "data/hotpotqa/hotpot_dev_distractor_v1.json",
        ),
        os.getenv("HOTPOTQA_DOCUMENT_DIRECTORY", "data/hotpotqa/documents"),
        limit=None if raw_limit.casefold() == "all" else int(raw_limit),
        seed=int(os.getenv("HOTPOTQA_SEED", "42")),
    )


def _hotpotqa_workflow() -> Workflow:
    return Workflow(
        endpoint=_hotpotqa_endpoint(),
        checkpoint_path=_variant_path(
            Path(
                os.getenv(
                    "HOTPOTQA_INGESTION_CHECKPOINT",
                    "data/hotpotqa/ingestion.jsonl",
                )
            )
        ),
        collection_name=_variant_name(
            os.getenv(
                "HOTPOTQA_COLLECTION",
                "hotpotqa_bge_v1",
            )
        ),
        result_path=_variant_path(
            Path(
                os.getenv(
                    "HOTPOTQA_ABLATION_RESULTS",
                    "data/hotpotqa/ablation_results.jsonl",
                )
            )
        ),
    )


def _workflow(dataset: str) -> Workflow:
    if dataset == "financebench":
        return _financebench_workflow()
    if dataset == "hotpotqa":
        return _hotpotqa_workflow()
    raise ValueError(f"Unsupported dataset: {dataset}")


def _download(dataset: str, args: argparse.Namespace) -> int:
    if dataset == "financebench":
        workflow = _financebench_workflow()
        endpoint = workflow.endpoint
        assert isinstance(endpoint, FinanceBenchEndpoint)
        result = download_financebench(
            endpoint.questions_path,
            endpoint.pdf_directory,
            questions_url=args.url or DEFAULT_QUESTIONS_URL,
            workers=args.workers,
            force_questions=args.force,
            questions_sha256=os.getenv("FINANCEBENCH_QUESTIONS_SHA256"),
        )
        print(
            f"examples={result.examples} documents={result.documents} "
            f"downloaded={result.downloaded} existing={result.existing} "
            f"failed={len(result.failed)}"
        )
        return int(bool(result.failed))

    endpoint = _hotpotqa_endpoint()
    download_hotpotqa(
        endpoint.dataset_path,
        url=args.url or DEFAULT_HOTPOTQA_URL,
        force=args.force,
        expected_sha256=os.getenv("HOTPOTQA_DATASET_SHA256"),
    )
    result = endpoint.materialize()
    print(
        f"examples={result.examples} documents={result.documents} "
        f"written={result.written_documents}"
    )
    return 0


def _validate(dataset: str) -> int:
    workflow = _workflow(dataset)
    manifest = workflow.endpoint.load_manifest()
    if dataset == "financebench":
        endpoint = workflow.endpoint
        assert isinstance(endpoint, FinanceBenchEndpoint)
        _, _, invalid = validate_financebench_files(
            endpoint.questions_path,
            endpoint.pdf_directory,
        )
    else:
        endpoint = workflow.endpoint
        assert isinstance(endpoint, HotpotQaEndpoint)
        invalid = endpoint.validate_files()
    print(
        f"dataset={manifest.dataset_id} examples={len(manifest.examples)} "
        f"documents={len(manifest.documents)} invalid={len(invalid)}"
    )
    if invalid:
        print("invalid_documents=" + ",".join(invalid))
        return 1
    return 0


def _ingest(dataset: str, *, limit: int | None) -> int:
    workflow = _workflow(dataset)
    result = ingest_dataset_resumable(
        workflow.endpoint,
        collection_name=workflow.collection_name,
        profile=os.getenv("RAG_PROFILE", "local_chroma_qwen"),
        checkpoint_path=workflow.checkpoint_path,
        limit=limit,
    )
    print(
        f"scheduled={result.scheduled_documents} "
        f"completed={result.completed_documents} "
        f"skipped={result.skipped_documents} "
        f"failed={len(result.failed_documents)} "
        f"stored_vectors={result.stored_vectors}"
    )
    if result.failed_documents:
        print("failed_documents=" + ",".join(result.failed_documents))
        return 1
    return 0


def _verify(dataset: str) -> int:
    from ingestion.storage.chroma_vectors import get_vectorstore
    from models.embeddings import get_embedding_model
    from models.runtime import get_runtime_profile

    workflow = _workflow(dataset)
    profile = get_runtime_profile(os.getenv("RAG_PROFILE", "local_chroma_qwen"))
    if profile.vector_backend != "chroma":
        raise ValueError("Local dataset workflow requires the Chroma backend")
    embedding = get_embedding_model(profile)
    settings = IngestionSettings.from_env()
    vectorstore = get_vectorstore(
        workflow.collection_name,
        embedding_model=embedding,
        persist_directory=profile.chroma_persist_directory,
    )
    print(
        f"collection={vectorstore._collection.name} "
        f"vectors={vectorstore._collection.count()} "
        f"directory={profile.chroma_persist_directory} "
        f"embedding={profile.embedding_model} "
        f"chunking={settings.chunking_strategy} "
        f"llm={profile.llm_model}"
    )
    return 0


def _ablate(dataset: str, args: argparse.Namespace) -> int:
    from models.embeddings import get_embedding_model
    from models.llm import get_llm
    from models.runtime import get_runtime_profile
    from orchestration.factory import EnvironmentConfig, build_pipeline
    from orchestration.matrix import BASIC_RAG, build_pipeline_matrix
    from runner.ablation import AblationRunner
    from runner.results import JsonlResultStore
    from runner.provenance import build_provenance

    workflow = _workflow(dataset)
    manifest = workflow.endpoint.load_manifest()
    example_ids = (
        tuple(
            example.example_id
            for example in manifest.examples[: args.question_limit]
        )
        if args.question_limit is not None
        else None
    )
    pipelines = (BASIC_RAG,) if args.basic_only else build_pipeline_matrix()
    profile = os.getenv("RAG_PROFILE", "local_chroma_qwen")
    runtime = get_runtime_profile(profile)
    llm = get_llm(profile=runtime)
    embedding_model = get_embedding_model(runtime)
    settings = IngestionSettings.from_env()
    environment = EnvironmentConfig(
        environment_id=(
            f"{os.getenv('RAG_ENVIRONMENT_ID', profile)}"
            f"|chunking={settings.chunking_strategy}"
            f"|max_chars={settings.chunk_max_characters}"
            f"|overlap={settings.chunk_overlap_chars}"
            f"|semantic_percentile="
            f"{settings.semantic_breakpoint_percentile:g}"
        ),
        profile=profile,
        collection_name=workflow.collection_name,
        rerank_backend=os.getenv("RERANK_BACKEND", "local"),
        rerank_model=os.getenv("RERANK_MODEL"),
    )

    def pipeline_factory(config):
        return build_pipeline(
            config,
            environment,
            llm=llm,
            embedding_model=embedding_model,
            retrieval_k=int(os.getenv("RAG_RETRIEVAL_K", "10")),
            candidate_k=int(os.getenv("RAG_CANDIDATE_K", "30")),
            generation_top_n=int(os.getenv("RAG_GENERATION_TOP_N", "8")),
            max_active_rounds=int(os.getenv("RAG_MAX_ACTIVE_ROUNDS", "2")),
        )

    parameters = {
        "retrieval_k": int(os.getenv("RAG_RETRIEVAL_K", "10")),
        "candidate_k": int(os.getenv("RAG_CANDIDATE_K", "30")),
        "generation_top_n": int(os.getenv("RAG_GENERATION_TOP_N", "8")),
        "max_active_rounds": int(os.getenv("RAG_MAX_ACTIVE_ROUNDS", "2")),
        "chunking_strategy": settings.chunking_strategy,
        "chunk_max_characters": settings.chunk_max_characters,
        "chunk_overlap_chars": settings.chunk_overlap_chars,
        "semantic_breakpoint_percentile": settings.semantic_breakpoint_percentile,
        "semantic_embedding_batch_size": settings.semantic_embedding_batch_size,
        "rerank_backend": environment.rerank_backend,
        "rerank_model": environment.rerank_model,
    }
    summary = AblationRunner(
        workflow.endpoint,
        pipeline_factory,
        JsonlResultStore(workflow.result_path),
        pipelines=pipelines,
        example_ids=example_ids,
        provenance=build_provenance(
            dataset_id=manifest.dataset_id,
            dataset_version=manifest.version,
            runtime=runtime,
            parameters=parameters,
        ),
    ).run()
    print(
        f"dataset={summary.dataset_id} scheduled={summary.scheduled_runs} "
        f"completed={summary.completed_runs} failed={summary.failed_runs} "
        f"skipped={summary.skipped_runs} "
        f"results={workflow.result_path}"
    )
    return 0


def _run(args: argparse.Namespace) -> int:
    if args.chunking_strategy:
        os.environ["CHUNKING_STRATEGY"] = args.chunking_strategy
    if args.chunk_max_characters is not None:
        os.environ["CHUNK_MAX_CHARACTERS"] = str(args.chunk_max_characters)
    if args.chunk_overlap_chars is not None:
        os.environ["CHUNK_OVERLAP_CHARS"] = str(args.chunk_overlap_chars)
    if args.semantic_breakpoint_percentile is not None:
        os.environ["SEMANTIC_BREAKPOINT_PERCENTILE"] = str(
            args.semantic_breakpoint_percentile
        )
    if args.action == "download":
        return _download(args.dataset, args)
    if args.action == "validate":
        return _validate(args.dataset)
    if args.action == "pilot":
        return _ingest(args.dataset, limit=1)
    if args.action == "ingest":
        return _ingest(args.dataset, limit=args.document_limit)
    if args.action == "verify":
        return _verify(args.dataset)
    if args.action == "ablate":
        return _ablate(args.dataset, args)
    raise ValueError(f"Unsupported action: {args.action}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("financebench", "hotpotqa"))
    parser.add_argument(
        "action",
        choices=("download", "validate", "pilot", "ingest", "verify", "ablate"),
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--url")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--document-limit", type=int)
    parser.add_argument("--question-limit", type=int)
    parser.add_argument("--basic-only", action="store_true")
    parser.add_argument(
        "--chunking-strategy",
        choices=("simple", "recursive", "semantic"),
    )
    parser.add_argument("--chunk-max-characters", type=int)
    parser.add_argument("--chunk-overlap-chars", type=int)
    parser.add_argument("--semantic-breakpoint-percentile", type=float)
    parser.add_argument(
        "--log-level",
        default=os.getenv("LOG_LEVEL", "INFO"),
    )
    return parser


def main() -> int:
    args = _parser().parse_args()
    configure_logging(args.log_level)
    configure_telemetry("ragforge-dataset")
    for logger_name in (
        "chromadb",
        "huggingface_hub",
        "httpcore",
        "httpx",
        "sentence_transformers",
        "transformers",
        "urllib3",
    ):
        logging.getLogger(logger_name).setLevel(logging.WARNING)
    return _run(args)


if __name__ == "__main__":
    raise SystemExit(main())
