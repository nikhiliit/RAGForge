"""Validated environment-backed settings."""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import overload

from exceptions import ConfigurationError

PROJECT_ROOT = Path(__file__).resolve().parent
ENVIRONMENT_DIRECTORY = PROJECT_ROOT / "config" / "env"


def load_environment() -> None:
    """Load the organized local environment files when python-dotenv is present."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(ENVIRONMENT_DIRECTORY / "app.env")
    load_dotenv(ENVIRONMENT_DIRECTORY / "keys.env")


def _integer(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError as exc:
        raise ConfigurationError(f"{name} must be an integer") from exc


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError as exc:
        raise ConfigurationError(f"{name} must be a number") from exc


def _boolean(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    return default if value is None else value.lower() in {"1", "true", "yes", "on"}


def required(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise ConfigurationError(f"{name} environment variable is not set")
    return value


@overload
def value(name: str, default: str) -> str: ...


@overload
def value(name: str, default: None = None) -> str | None: ...


def value(name: str, default: str | None = None) -> str | None:
    """Read an optional setting."""
    return os.getenv(name, default)


@dataclass(frozen=True)
class AppSettings:
    database_url: str | None
    readonly_database_url: str | None
    openai_api_key: str | None
    cohere_api_key: str | None
    rag_profile: str
    request_timeout_seconds: float
    request_max_retries: int
    request_retry_backoff_seconds: float

    @classmethod
    def from_env(cls) -> "AppSettings":
        max_retries = _integer("RAG_REQUEST_MAX_RETRIES", 3)
        backoff = _float("RAG_REQUEST_RETRY_BACKOFF_SECONDS", 0.5)
        timeout = _float("LLM_REQUEST_TIMEOUT_SECONDS", 120)
        if max_retries < 0:
            raise ConfigurationError("RAG_REQUEST_MAX_RETRIES must be non-negative")
        if backoff < 0 or timeout <= 0:
            raise ConfigurationError("Request timeout/backoff settings are invalid")
        return cls(
            database_url=os.getenv("DATABASE_URL"),
            readonly_database_url=os.getenv("READONLY_DATABASE_URL"),
            openai_api_key=os.getenv("OPENAI_API_KEY"),
            cohere_api_key=os.getenv("COHERE_API_KEY"),
            rag_profile=os.getenv("RAG_PROFILE", "api_pg_openai"),
            request_timeout_seconds=timeout,
            request_max_retries=max_retries,
            request_retry_backoff_seconds=backoff,
        )


@dataclass(frozen=True)
class IngestionSettings:
    raw_store: Path
    artifact_store: Path
    max_file_bytes: int
    max_archive_files: int
    max_archive_bytes: int
    max_depth: int
    max_email_attachments: int
    max_email_attachment_bytes: int
    chunking_strategy: str
    chunk_max_characters: int
    chunk_overlap_chars: int
    semantic_breakpoint_percentile: float
    vision_enabled: bool
    transcription_enabled: bool
    vision_model: str
    transcription_model: str
    video_frame_interval_seconds: int
    semantic_embedding_batch_size: int
    ingestion_workers: int
    parser_timeout_seconds: int
    parser_isolation_enabled: bool
    parser_memory_mb: int

    @classmethod
    def from_env(cls) -> "IngestionSettings":
        chunking_strategy = os.getenv("CHUNKING_STRATEGY", "simple").lower()
        if chunking_strategy not in {"simple", "recursive", "semantic"}:
            raise ConfigurationError(
                "CHUNKING_STRATEGY must be simple, recursive, or semantic"
            )
        semantic_percentile = _float("SEMANTIC_BREAKPOINT_PERCENTILE", 90)
        if not 0 <= semantic_percentile <= 100:
            raise ConfigurationError(
                "SEMANTIC_BREAKPOINT_PERCENTILE must be between 0 and 100"
            )
        max_characters = _integer("CHUNK_MAX_CHARACTERS", 3000)
        overlap = _integer("CHUNK_OVERLAP_CHARS", 200)
        if max_characters <= 0:
            raise ConfigurationError("CHUNK_MAX_CHARACTERS must be greater than zero")
        if not 0 <= overlap < max_characters:
            raise ConfigurationError(
                "CHUNK_OVERLAP_CHARS must be non-negative and smaller than "
                "CHUNK_MAX_CHARACTERS"
            )
        numeric_limits = {
            "RAG_MAX_FILE_BYTES": _integer("RAG_MAX_FILE_BYTES", 100 * 1024 * 1024),
            "RAG_MAX_ARCHIVE_FILES": _integer("RAG_MAX_ARCHIVE_FILES", 1_000),
            "RAG_MAX_ARCHIVE_BYTES": _integer(
                "RAG_MAX_ARCHIVE_BYTES", 500 * 1024 * 1024
            ),
            "RAG_MAX_DEPTH": _integer("RAG_MAX_DEPTH", 3),
            "RAG_MAX_EMAIL_ATTACHMENTS": _integer("RAG_MAX_EMAIL_ATTACHMENTS", 50),
            "RAG_MAX_EMAIL_ATTACHMENT_BYTES": _integer(
                "RAG_MAX_EMAIL_ATTACHMENT_BYTES", 200 * 1024 * 1024
            ),
            "RAG_VIDEO_FRAME_INTERVAL_SECONDS": _integer(
                "RAG_VIDEO_FRAME_INTERVAL_SECONDS", 30
            ),
            "SEMANTIC_EMBEDDING_BATCH_SIZE": _integer(
                "SEMANTIC_EMBEDDING_BATCH_SIZE", 64
            ),
            "RAG_INGESTION_WORKERS": _integer("RAG_INGESTION_WORKERS", 1),
            "RAG_PARSER_TIMEOUT_SECONDS": _integer(
                "RAG_PARSER_TIMEOUT_SECONDS", 300
            ),
            "RAG_PARSER_MEMORY_MB": _integer("RAG_PARSER_MEMORY_MB", 2048),
        }
        if any(value <= 0 for name, value in numeric_limits.items() if name != "RAG_MAX_DEPTH"):
            raise ConfigurationError("Ingestion limits must be greater than zero")
        if numeric_limits["RAG_MAX_DEPTH"] < 0:
            raise ConfigurationError("RAG_MAX_DEPTH must be non-negative")
        if not 1 <= numeric_limits["RAG_INGESTION_WORKERS"] <= 32:
            raise ConfigurationError("RAG_INGESTION_WORKERS must be between 1 and 32")

        return cls(
            raw_store=Path(os.getenv("RAG_RAW_STORE", "data/raw")),
            artifact_store=Path(os.getenv("RAG_ARTIFACT_STORE", "data/artifacts")),
            max_file_bytes=numeric_limits["RAG_MAX_FILE_BYTES"],
            max_archive_files=numeric_limits["RAG_MAX_ARCHIVE_FILES"],
            max_archive_bytes=numeric_limits["RAG_MAX_ARCHIVE_BYTES"],
            max_depth=numeric_limits["RAG_MAX_DEPTH"],
            max_email_attachments=numeric_limits["RAG_MAX_EMAIL_ATTACHMENTS"],
            max_email_attachment_bytes=numeric_limits[
                "RAG_MAX_EMAIL_ATTACHMENT_BYTES"
            ],
            chunking_strategy=chunking_strategy,
            chunk_max_characters=max_characters,
            chunk_overlap_chars=overlap,
            semantic_breakpoint_percentile=semantic_percentile,
            vision_enabled=_boolean("RAG_ENABLE_VISION"),
            transcription_enabled=_boolean("RAG_ENABLE_TRANSCRIPTION"),
            vision_model=os.getenv("RAG_VISION_MODEL", "gpt-4o-mini"),
            transcription_model=os.getenv(
                "RAG_TRANSCRIPTION_MODEL", "gpt-4o-mini-transcribe"
            ),
            video_frame_interval_seconds=numeric_limits[
                "RAG_VIDEO_FRAME_INTERVAL_SECONDS"
            ],
            semantic_embedding_batch_size=numeric_limits[
                "SEMANTIC_EMBEDDING_BATCH_SIZE"
            ],
            ingestion_workers=numeric_limits["RAG_INGESTION_WORKERS"],
            parser_timeout_seconds=numeric_limits["RAG_PARSER_TIMEOUT_SECONDS"],
            parser_isolation_enabled=_boolean("RAG_PARSER_ISOLATION"),
            parser_memory_mb=numeric_limits["RAG_PARSER_MEMORY_MB"],
        )


@dataclass(frozen=True)
class RerankSettings:
    backend: str
    model: str
    device: str | None

    @classmethod
    def from_env(cls) -> "RerankSettings":
        return cls(
            backend=os.getenv("RERANK_BACKEND", "cohere"),
            model=os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
            device=os.getenv("RERANK_DEVICE"),
        )
