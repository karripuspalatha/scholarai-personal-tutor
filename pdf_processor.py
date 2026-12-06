"""PDF extraction and chunking."""

import hashlib
from collections import OrderedDict
from functools import lru_cache
from io import BytesIO
from threading import Lock
from typing import BinaryIO

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from config import CHUNK_OVERLAP, CHUNK_SIZE
from utils import safe_filename


class PDFProcessingError(ValueError):
    """Raised when an uploaded file is not a usable PDF."""


_PDF_TEXT_CACHE_LIMIT = 16
_PDF_TEXT_CACHE: OrderedDict[
    bytes, tuple[int, tuple[tuple[int, str], ...]]
] = OrderedDict()
_PDF_TEXT_CACHE_LOCK = Lock()


@lru_cache(maxsize=32)
def _cached_split_chunks(
    page_contents: tuple[str, ...],
    chunk_size: int,
    chunk_overlap: int,
) -> tuple[tuple[int, str, int], ...]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = []
    for page_index, content in enumerate(page_contents):
        for chunk in splitter.create_documents([content]):
            chunks.append(
                (
                    page_index,
                    chunk.page_content,
                    int(chunk.metadata.get("start_index", 0)),
                )
            )
    return tuple(chunks)


def _cached_page_texts(
    data: bytes,
) -> tuple[int, tuple[tuple[int, str], ...]]:
    cache_key = hashlib.sha256(data).digest()
    with _PDF_TEXT_CACHE_LOCK:
        if cache_key in _PDF_TEXT_CACHE:
            _PDF_TEXT_CACHE.move_to_end(cache_key)
            return _PDF_TEXT_CACHE[cache_key]

    reader = PdfReader(BytesIO(data), strict=False)
    if reader.is_encrypted:
        try:
            unlocked = reader.decrypt("")
        except Exception as exc:
            raise PDFProcessingError(
                "This PDF is password-protected and cannot be read."
            ) from exc
        if not unlocked:
            raise PDFProcessingError(
                "This PDF is password-protected and cannot be read."
            )

    page_count = len(reader.pages)
    if page_count == 0:
        raise PDFProcessingError(
            "This PDF contains no pages and may be corrupted or incomplete."
        )

    page_texts = tuple(
        (page_number, text)
        for page_number, page in enumerate(reader.pages, start=1)
        if (text := (page.extract_text() or "").strip())
    )
    result = (page_count, page_texts)
    with _PDF_TEXT_CACHE_LOCK:
        _PDF_TEXT_CACHE[cache_key] = result
        _PDF_TEXT_CACHE.move_to_end(cache_key)
        while len(_PDF_TEXT_CACHE) > _PDF_TEXT_CACHE_LIMIT:
            _PDF_TEXT_CACHE.popitem(last=False)
    return result


def clear_cached_pdf(document_id: str) -> None:
    """Evict page text derived from a deleted PDF."""
    try:
        cache_key = bytes.fromhex(document_id)
    except ValueError as exc:
        raise ValueError("The PDF document ID must be a SHA-256 digest.") from exc
    if len(cache_key) != hashlib.sha256().digest_size:
        raise ValueError("The PDF document ID must be a SHA-256 digest.")
    with _PDF_TEXT_CACHE_LOCK:
        _PDF_TEXT_CACHE.pop(cache_key, None)
    _cached_split_chunks.cache_clear()


def read_uploaded_pdf(uploaded_file: BinaryIO) -> bytes:
    """Read an uploaded file from its beginning and leave its cursor rewound."""
    try:
        uploaded_file.seek(0)
        data = uploaded_file.read()
    except (AttributeError, OSError, ValueError) as exc:
        raise PDFProcessingError(f"Could not read the uploaded file: {exc}") from exc
    finally:
        try:
            uploaded_file.seek(0)
        except (AttributeError, OSError, ValueError) as exc:
            raise PDFProcessingError(
                f"Could not reset the uploaded file after reading: {exc}"
            ) from exc

    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise PDFProcessingError("The uploaded file did not provide binary data.")
    content = bytes(data)
    reported_size = getattr(uploaded_file, "size", None)
    if isinstance(reported_size, int) and reported_size != len(content):
        raise PDFProcessingError(
            "The upload appears incomplete: Streamlit reports "
            f"{reported_size:,} bytes, but {len(content):,} bytes were read. "
            "Please choose the file again."
        )
    return content


def format_file_size(size: int) -> str:
    """Format an exact byte count for the upload screen."""
    if size < 1024:
        return f"{size:,} bytes"
    if size < 1024 * 1024:
        return f"{size / 1024:.1f} KB ({size:,} bytes)"
    return f"{size / (1024 * 1024):.1f} MB ({size:,} bytes)"


def extract_pdf_pages(
    data: bytes, filename: str, document_id: str | None = None
) -> list[Document]:
    if not data:
        raise PDFProcessingError("The uploaded file is empty (0 bytes).")
    if not data.startswith(b"%PDF-"):
        raise PDFProcessingError(
            f"The uploaded file is not a valid PDF: expected a %PDF- signature "
            f"at the start, but received {len(data):,} bytes."
        )

    try:
        _, page_texts = _cached_page_texts(data)
    except PDFProcessingError:
        raise
    except Exception as exc:
        raise PDFProcessingError(
            f"Could not read the PDF; it may be corrupted or incomplete: {exc}"
        ) from exc

    if not page_texts:
        raise PDFProcessingError(
            "No selectable text was found. This may be a scanned/image-only or "
            "blank PDF; scanned documents need OCR before upload."
        )
    source = safe_filename(filename)
    return [
        Document(
            page_content=text,
            metadata={
                "source": source,
                "page": page_number,
                **({"document_id": document_id} if document_id else {}),
            },
        )
        for page_number, text in page_texts
    ]


def split_pages(
    pages: list[Document],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[Document]:
    if chunk_size < 1 or chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("Chunk overlap must be non-negative and smaller than chunk size.")
    split_results = _cached_split_chunks(
        tuple(page.page_content for page in pages),
        chunk_size,
        chunk_overlap,
    )
    chunks = [
        Document(
            page_content=text,
            metadata={
                **pages[page_index].metadata,
                "start_index": start_index,
            },
        )
        for page_index, text, start_index in split_results
    ]
    if not chunks:
        raise PDFProcessingError("No readable text chunks could be created.")
    return chunks
