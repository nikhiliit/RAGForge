"""Builder contracts."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from langchain_core.documents import Document

from settings import IngestionSettings


@dataclass(frozen=True)
class BuilderContext:
    settings: IngestionSettings
    attachment_directory: Path | None = None
    embedding_model: Any = None


@dataclass(frozen=True)
class BuilderResult:
    documents: tuple[Document, ...]
    attachments: tuple[Path, ...] = ()


class DocumentBuilder(Protocol):
    def __call__(
        self,
        path: Path,
        metadata: dict[str, Any],
        context: BuilderContext,
    ) -> BuilderResult: ...
