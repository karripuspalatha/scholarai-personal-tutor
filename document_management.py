"""Coordinated operations for locally uploaded study documents."""

import hashlib
from pathlib import Path

from pdf_processor import clear_cached_pdf
from vector_store import VectorStoreManager


def delete_uploaded_document(
    manager: VectorStoreManager,
    document_id: str,
    stored_name: str,
    upload_directory: Path,
) -> int:
    """Delete one upload and its indexed data, restoring the file on index errors."""
    try:
        digest = bytes.fromhex(document_id)
    except (TypeError, ValueError) as exc:
        raise ValueError("The PDF document ID must be a SHA-256 digest.") from exc
    if len(digest) != 32:
        raise ValueError("The PDF document ID must be a SHA-256 digest.")
    if (
        not isinstance(stored_name, str)
        or not stored_name
        or Path(stored_name).name != stored_name
        or not stored_name.lower().endswith(".pdf")
        or not stored_name.startswith(f"{document_id[:12]}_")
    ):
        raise ValueError("The stored PDF filename does not match its document ID.")

    upload_root = Path(upload_directory).resolve()
    candidate = upload_root / stored_name
    if candidate.is_symlink():
        raise ValueError("The stored PDF must not be a symbolic link.")
    stored_path = candidate.resolve()
    if stored_path.parent != upload_root:
        raise ValueError("The stored PDF path is outside the uploads directory.")
    if not stored_path.is_file():
        raise FileNotFoundError("The selected PDF is missing from the uploads directory.")

    pdf_data = stored_path.read_bytes()
    if hashlib.sha256(pdf_data).hexdigest() != document_id:
        raise ValueError("The stored PDF content does not match its document ID.")
    stored_path.unlink()
    try:
        removed_chunks = manager.delete_document(document_id)
    except Exception as exc:
        try:
            stored_path.write_bytes(pdf_data)
        except OSError as restore_error:
            raise RuntimeError(
                "The index update failed and the uploaded PDF could not be restored: "
                f"{restore_error}"
            ) from exc
        raise

    clear_cached_pdf(document_id)
    return removed_chunks
