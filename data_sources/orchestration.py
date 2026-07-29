"""Download, prepare, ingest, and verify local datasets."""

import argparse
import hashlib
import logging
import os
from dataclasses import asdict, dataclass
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
from fingerprints import configuration_fingerprint
from observability import configure_logging, configure_telemetry
from settings import IngestionSettings


@dataclass(frozen=True)
class Workflow:
    endpoint: DatasetEndpoint
    checkpoint_path: Path
    collection_name: str
    result_path: Path


def _file_identity(path: str) -> str:
    source = Path(path).expanduser()
    if not source.is_file():
        return "missing"
    digest = hashlib.sha256()
    with source.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _chunking_variant(dataset: str) -> str:
    settings = IngestionSettings.from_env()
    descriptive = (
        f"{settings.chunking_strategy}"
        f"_c{settings.chunk_max_characters}"
        f"_o{settings.chunk_overlap_chars}"
    )
    if settings.chunking_strategy == "semantic":
        percentile = f"{settings.semantic_breakpoint_percentile:g}".replace(
            ".",
            "_",
        )
        descriptive += f"_p{percentile}"
    dataset_configuration = (
        {
            "path": (
                dataset_path := os.getenv(
                    "HOTPOTQA_DATASET_PATH",
                    "data/hotpotqa/hotpot_dev_distractor_v1.json",
                )
            ),
            "source_checksum": _file_identity(dataset_path),
            "limit": os.getenv("HOTPOTQA_EXAMPLE_LIMIT", "150"),
            "seed": os.getenv("HOTPOTQA_SEED", "42"),
        }
        if dataset == "hotpotqa"
        else {
            "questions": (
                questions_path := os.getenv(
                    "FINANCEBENCH_QUESTIONS_PATH",
                    "data/financebench/questions.jsonl",
                )
            ),
            "questions_checksum": _file_identity(questions_path),
            "pdfs": os.getenv(
                "FINANCEBENCH_PDF_DIRECTORY",
                "data/financebench/pdfs",
            ),
            "version": os.getenv("FINANCEBENCH_VERSION", "public"),
        }
    )
    fingerprint = configuration_fingerprint(
        {
            "dataset": dataset,
            "dataset_configuration": dataset_configuration,
            "profile": os.getenv("RAG_PROFILE", "local_chroma_qwen"),
            "ingestion": asdict(settings),
        }
    )[:12]
    return f"{descriptive}_cfg{fingerprint}"


def _variant_name(value: str, variant: str) -> str:
    return f"{value}_{variant}"


def _variant_path(path: Path, variant: str) -> Path:
    return path.with_name(f"{path.stem}_{variant}{path.suffix}")


def _financebench_workflow() -> Workflow:
    variant = _chunking_variant("financebench")
    questions = Path(
        os.getenv(
            "FINANCEBENCH_QUESTIONS_PATH",
            "data/financebench/questions.jsonl",
        )
    )
    pdfs = Path(os.getenv("FINANCEBENCH_PDF_DIRECTORY", "data/financebench/pdfs"))
    endpoint = FinanceBenchEndpoint(
        questions,
        pdfs,
        version=os.getenv("FINANCEBENCH_VERSION", "public"),
    )
    return Workflow(
        endpoint=endpoint,
        checkpoint_path=_variant_path(
            Path(
                os.getenv(
                    "FINANCEBENCH_INGESTION_CHECKPOINT",
                    "data/financebench/ingestion.jsonl",
                )
            ),
            variant,
        ),
        collection_name=_variant_name(
            os.getenv(
                "FINANCEBENCH_COLLECTION",
                "financebench_bge_v1",
            ),
            variant,
        ),
        result_path=_variant_path(
            Path(
                os.getenv(
                    "FINANCEBENCH_ABLATION_RESULTS",
                    "data/financebench/ablation_results.jsonl",
                )
            ),
            variant,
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
    variant = _chunking_variant("hotpotqa")
    return Workflow(
        endpoint=_hotpotqa_endpoint(),
        checkpoint_path=_variant_path(
            Path(
                os.getenv(
                    "HOTPOTQA_INGESTION_CHECKPOINT",
                    "data/hotpotqa/ingestion.jsonl",
                )
            ),
            variant,
        ),
        collection_name=_variant_name(
            os.getenv(
                "HOTPOTQA_COLLECTION",
                "hotpotqa_bge_v1",
            ),
            variant,
        ),
        result_path=_variant_path(
            Path(
                os.getenv(
                    "HOTPOTQA_ABLATION_RESULTS",
                    "data/hotpotqa/ablation_results.jsonl",
                )
            ),
            variant,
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
        f"partial={len(result.partial_documents)} "
        f"failed={len(result.failed_documents)} "
        f"stored_vectors={result.stored_vectors}"
    )
    incomplete = (*result.partial_documents, *result.failed_documents)
    if incomplete:
        print("incomplete_documents=" + ",".join(incomplete))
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
    from runner.provenance import build_provenance
    from runner.results import JsonlResultStore

    workflow = _workflow(dataset)
    manifest = workflow.endpoint.load_manifest()
    example_ids = (
        tuple(example.example_id for example in manifest.examples[: args.question_limit])
        if args.question_limit is not None
        else None
    )
    pipelines = (BASIC_RAG,) if args.basic_only else build_pipeline_matrix()
    profile = os.getenv("RAG_PROFILE", "local_chroma_qwen")
    runtime = get_runtime_profile(profile)
    llm = get_llm(profile=runtime)
    judge = get_llm(profile=runtime, role="judge")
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
        "collection_name": workflow.collection_name,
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
        judge=judge,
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
        os.environ["SEMANTIC_BREAKPOINT_PERCENTILE"] = str(args.semantic_breakpoint_percentile)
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
