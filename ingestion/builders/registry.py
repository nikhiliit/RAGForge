"""Type-specific builder registry."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

from exceptions import IngestionError
from ingestion.builders.base import BuilderContext, BuilderResult, DocumentBuilder
from ingestion.builders.code import code_documents
from ingestion.builders.email import email_documents, msg_documents
from ingestion.builders.media import media_document, video_frame_documents
from ingestion.builders.spreadsheet import spreadsheet_documents
from ingestion.builders.text import text_documents
from ingestion.types import (
    AUDIO_EXTENSIONS,
    CODE,
    PLAIN_TEXT,
    SPREADSHEETS,
    VIDEO_EXTENSIONS,
)


def _simple(builder: Callable) -> DocumentBuilder:
    def build(path: Path, metadata: dict[str, Any], context: BuilderContext) -> BuilderResult:
        return BuilderResult(tuple(builder(path, metadata)))

    return build


def _email(path: Path, metadata: dict[str, Any], context: BuilderContext) -> BuilderResult:
    if context.attachment_directory is None:
        raise IngestionError("Email builder requires an attachment directory")
    documents, attachments = email_documents(
        path, metadata, context.attachment_directory, context.settings
    )
    return BuilderResult(tuple(documents), tuple(attachments))


def _msg(path: Path, metadata: dict[str, Any], context: BuilderContext) -> BuilderResult:
    if context.attachment_directory is None:
        raise IngestionError("MSG builder requires an attachment directory")
    documents, attachments = msg_documents(
        path, metadata, context.attachment_directory, context.settings
    )
    return BuilderResult(tuple(documents), tuple(attachments))


def _media(path: Path, metadata: dict[str, Any], context: BuilderContext) -> BuilderResult:
    documents = media_document(path, metadata, context.settings)
    if path.suffix.lower() in VIDEO_EXTENSIONS:
        documents.extend(video_frame_documents(path, metadata, context.settings))
    return BuilderResult(tuple(documents))


def _text(path: Path, metadata: dict[str, Any], context: BuilderContext) -> BuilderResult:
    return BuilderResult(
        tuple(
            text_documents(
                path,
                metadata,
                settings=context.settings,
                embedding_model=context.embedding_model,
            )
        )
    )


BUILDERS: dict[str, DocumentBuilder] = {
    **{extension: _simple(spreadsheet_documents) for extension in SPREADSHEETS},
    **{extension: _simple(code_documents) for extension in CODE},
    **{extension: _text for extension in PLAIN_TEXT},
    **{extension: _media for extension in AUDIO_EXTENSIONS | VIDEO_EXTENSIONS},
    ".eml": _email,
    ".msg": _msg,
}


def get_builder(extension: str) -> DocumentBuilder | None:
    return BUILDERS.get(extension.lower())
