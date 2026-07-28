"""Audio transcription and video frame sampling."""

import subprocess
import tempfile
from pathlib import Path

from ingestion.builders.common import DocumentKind, create_document
from ingestion.builders.vision import visual_description_document
from ingestion.storage.artifacts import store_binary_artifact
from ingestion.types import VIDEO_EXTENSIONS
from settings import IngestionSettings

TRANSCRIPT_KIND = DocumentKind("transcript", "audio", "transcript", "transcript_text")


def _has_video_stream(path):
    """Probe with ffprobe so audio-only containers (e.g. .webm) never enter
    frame-extraction, which would otherwise fail or produce meaningless output."""
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_type",
            "-of",
            "csv=p=0",
            str(path),
        ],
        capture_output=True,
        text=True,
        timeout=IngestionSettings.from_env().parser_timeout_seconds,
    )
    return result.returncode == 0 and result.stdout.strip() == "video"


def media_document(path, metadata, settings=None):
    """Transcribe audio; video is converted to mono WAV with the installed FFmpeg.

    Returns per-segment transcript documents with timestamps when the model
    supports timestamped output, falling back to one flat transcript document.
    """
    settings = settings or IngestionSettings.from_env()
    if not settings.transcription_enabled:
        return []
    path = Path(path)
    audio_path = path
    if path.suffix.lower() in VIDEO_EXTENSIONS:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp:
            temporary_name = temp.name
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(path), "-vn", "-ac", "1", "-ar", "16000", temporary_name],
            check=True,
            capture_output=True,
            timeout=settings.parser_timeout_seconds,
        )
        audio_path = Path(temporary_name)
    try:
        from openai import OpenAI

        client = OpenAI()
        model = settings.transcription_model

        segments = None
        try:
            with audio_path.open("rb") as handle:
                verbose = client.audio.transcriptions.create(
                    model=model,
                    file=handle,
                    response_format="verbose_json",
                    timestamp_granularities=["segment"],
                )
            segments = getattr(verbose, "segments", None)
        except Exception:
            segments = None  # model doesn't support segment timestamps; fall back below

        if segments:
            return [
                create_document(
                    segment.text,
                    DocumentKind("transcript", "audio", "transcript_segment", "transcript_text"),
                    {
                        **metadata,
                        "start_seconds": segment.start,
                        "end_seconds": segment.end,
                        "segment_index": index,
                    },
                )
                for index, segment in enumerate(segments)
                if (segment.text or "").strip()
            ]

        with audio_path.open("rb") as handle:
            result = client.audio.transcriptions.create(model=model, file=handle)
        return [create_document(result.text, TRANSCRIPT_KIND, metadata)]
    finally:
        if audio_path != path:
            audio_path.unlink(missing_ok=True)


def video_frame_documents(path, metadata, settings=None):
    """Sample video frames and describe them when vision enrichment is enabled."""
    settings = settings or IngestionSettings.from_env()
    if not settings.vision_enabled:
        return []
    if not _has_video_stream(path):
        return []
    interval = settings.video_frame_interval_seconds
    with tempfile.TemporaryDirectory() as directory:
        pattern = str(Path(directory) / "frame-%06d.jpg")
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(path), "-vf", f"fps=1/{interval}", "-q:v", "3", pattern],
            check=True,
            capture_output=True,
            timeout=settings.parser_timeout_seconds,
        )
        documents = []
        for index, frame in enumerate(sorted(Path(directory).glob("*.jpg"))):
            artifact = store_binary_artifact(
                frame.read_bytes(), metadata["source_id"], "video_frame", ".jpg", "image/jpeg"
            )
            doc = visual_description_document(
                frame,
                {
                    **metadata,
                    "content_type": "video_frame",
                    "artifact_kind": "video_frame",
                    "timestamp_seconds": index * interval,
                    **artifact,
                },
                settings,
            )
            if doc:
                documents.append(doc)
        return documents
