"""Local immutable source storage and safe archive extraction."""

import hashlib
import shutil
import tarfile
import zipfile
from pathlib import Path

from exceptions import IngestionLimitError
from settings import IngestionSettings

# Deprecated compatibility values. Runtime code reads IngestionSettings.
MAX_FILE_BYTES = 100 * 1024 * 1024


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def store_source(
    path: str | Path,
    *,
    settings: IngestionSettings | None = None,
) -> tuple[str, Path]:
    settings = settings or IngestionSettings.from_env()
    path = Path(path).resolve()
    if path.stat().st_size > settings.max_file_bytes:
        raise IngestionLimitError(f"File exceeds {settings.max_file_bytes} bytes")
    source_id = sha256_file(path)
    destination = settings.raw_store / source_id / path.name
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        shutil.copy2(path, destination)
    return source_id, destination


def extract_archive(
    path: str | Path,
    destination: str | Path,
    *,
    settings: IngestionSettings | None = None,
) -> list[Path]:
    """Extract an archive without links or path traversal."""
    settings = settings or IngestionSettings.from_env()
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    path = Path(path)
    if zipfile.is_zipfile(path):
        members = zipfile.ZipFile(path).infolist()
        total = sum(member.file_size for member in members)
        if len(members) > settings.max_archive_files or total > settings.max_archive_bytes:
            raise IngestionLimitError("Archive exceeds extraction limits")
        with zipfile.ZipFile(path) as archive:
            for member in members:
                target = (destination / member.filename).resolve()
                if not target.is_relative_to(destination) or member.is_dir():
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as source, target.open("wb") as output:
                    shutil.copyfileobj(source, output)
    elif tarfile.is_tarfile(path):
        with tarfile.open(path) as archive:
            members = [m for m in archive.getmembers() if m.isfile()]
            total = sum(member.size for member in members)
            if len(members) > settings.max_archive_files or total > settings.max_archive_bytes:
                raise IngestionLimitError("Archive exceeds extraction limits")
            for member in members:
                target = (destination / member.name).resolve()
                if not target.is_relative_to(destination):
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                source = archive.extractfile(member)
                if source is None:
                    continue
                with source, target.open("wb") as output:
                    shutil.copyfileobj(source, output)
    else:
        raise ValueError("Unsupported archive format")
    return [child for child in destination.rglob("*") if child.is_file()]
