"""Shared download primitives."""

import shutil
import hashlib
import time
import urllib.request
from pathlib import Path


def download_file(
    url: str,
    destination: str | Path,
    *,
    attempts: int = 3,
    expected_sha256: str | None = None,
) -> Path:
    if not url.startswith(("https://", "file://")):
        raise ValueError("Dataset downloads require HTTPS (or file:// for tests)")
    destination = Path(destination).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(f"{destination.suffix}.part")
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "RAGForge dataset downloader"},
    )
    for attempt in range(attempts):
        try:
            with (
                urllib.request.urlopen(request, timeout=180) as response,
                temporary.open("wb") as output,
            ):
                shutil.copyfileobj(response, output)
            temporary.replace(destination)
            if expected_sha256:
                actual = hashlib.sha256(destination.read_bytes()).hexdigest()
                if actual.casefold() != expected_sha256.casefold():
                    destination.unlink(missing_ok=True)
                    raise ValueError(
                        f"Checksum mismatch for {destination.name}: {actual}"
                    )
            return destination
        except Exception:
            temporary.unlink(missing_ok=True)
            if attempt + 1 == attempts:
                raise
            time.sleep(2**attempt)
    raise RuntimeError("Download attempts exhausted")


def has_file_signature(path: str | Path, signature: bytes) -> bool:
    path = Path(path)
    if not path.is_file() or path.stat().st_size < len(signature):
        return False
    with path.open("rb") as handle:
        return handle.read(len(signature)) == signature
