"""Shared validation, file handling, and formatting helpers."""

import hashlib
import re
from pathlib import Path
from typing import Iterable


def safe_filename(name: str) -> str:
    """Return a plain filename without path components or unsafe characters."""
    leaf = Path(name.replace("\\", "/")).name
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", leaf).strip("._")
    return cleaned[:120] or "document.pdf"


def file_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def format_source(metadata: dict) -> str:
    filename = metadata.get("source", "Uploaded document")
    page = metadata.get("page")
    if page is not None:
        return f"{filename}, page {page}"
    return str(filename)


def unique_sources(metadata_items: Iterable[dict]) -> list[str]:
    return list(dict.fromkeys(format_source(item) for item in metadata_items))


def plain_text(value: str) -> str:
    """Normalize model-generated text for plain-text file exports."""
    return value.replace("\r\n", "\n").replace("\r", "\n").strip()
