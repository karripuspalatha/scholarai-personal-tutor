"""Tests for deleting a single uploaded PDF and its indexed content."""

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.embeddings import Embeddings
from langchain_core.documents import Document

from document_management import delete_uploaded_document
from vector_store import VectorStoreManager


class FakeEmbeddings(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        values = [0.0, 0.0, 0.0]
        for character in text.lower():
            values[ord(character) % len(values)] += 1.0
        return values


class DocumentDeletionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        root = Path(self.temporary_directory.name)
        self.upload_directory = root / "uploads"
        self.vector_directory = root / "vectorstore"
        self.upload_directory.mkdir()
        self.manager = VectorStoreManager(
            FakeEmbeddings(), directory=self.vector_directory
        )
        self.documents: dict[str, tuple[str, bytes]] = {}
        chunks = []
        for name, text in (
            ("first.pdf", "First PDF content"),
            ("second.pdf", "Second PDF content"),
        ):
            pdf_data = f"%PDF-1.4 {text}".encode("utf-8")
            document_id = hashlib.sha256(pdf_data).hexdigest()
            stored_name = f"{document_id[:12]}_{name}"
            (self.upload_directory / stored_name).write_bytes(pdf_data)
            self.documents[document_id] = (stored_name, pdf_data)
            for page in (1, 2):
                chunks.append(
                    Document(
                        page_content=f"{text}, page {page}",
                        metadata={
                            "document_id": document_id,
                            "source": name,
                            "page": page,
                        },
                    )
                )
            self.manager.record_document(
                {
                    "sha256": document_id,
                    "name": name,
                    "stored_name": stored_name,
                    "pages": 2,
                    "chunks": 2,
                }
            )
        self.manager.add_documents(chunks)

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def test_deleting_one_pdf_preserves_other_upload_and_faiss_chunks(self) -> None:
        first_id, second_id = self.documents
        first_name, _ = self.documents[first_id]
        second_name, second_data = self.documents[second_id]

        removed = delete_uploaded_document(
            self.manager, first_id, first_name, self.upload_directory
        )

        self.assertEqual(removed, 2)
        self.assertFalse((self.upload_directory / first_name).exists())
        self.assertEqual(
            (self.upload_directory / second_name).read_bytes(), second_data
        )
        self.assertEqual(
            [item["sha256"] for item in self.manager.get_manifest()], [second_id]
        )
        self.assertEqual(
            self.manager.stored_documents_for_source(first_id), []
        )
        retained = self.manager.stored_documents_for_source(second_id)
        self.assertEqual([document.metadata["page"] for document in retained], [1, 2])

        reloaded = VectorStoreManager(
            FakeEmbeddings(), directory=self.vector_directory
        )
        self.assertTrue(reloaded.load())
        self.assertEqual(reloaded.store.index.ntotal, 2)
        self.assertEqual(
            [document.metadata["document_id"] for document in reloaded.stored_documents_for_source(second_id)],
            [second_id, second_id],
        )

    def test_failed_index_deletion_restores_the_uploaded_pdf(self) -> None:
        document_id = next(iter(self.documents))
        stored_name, pdf_data = self.documents[document_id]

        with patch.object(
            self.manager, "delete_document", side_effect=RuntimeError("index write failed")
        ):
            with self.assertRaisesRegex(RuntimeError, "index write failed"):
                delete_uploaded_document(
                    self.manager,
                    document_id,
                    stored_name,
                    self.upload_directory,
                )

        self.assertEqual(
            (self.upload_directory / stored_name).read_bytes(), pdf_data
        )
        self.assertEqual(len(self.manager.get_manifest()), 2)
        self.assertEqual(self.manager.store.index.ntotal, 4)


if __name__ == "__main__":
    unittest.main()
