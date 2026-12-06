"""Focused tests for PDF processing, safety helpers, and export behavior."""

import unittest
import tempfile
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from reportlab.pdfgen import canvas
from io import BytesIO

from google.api_core.exceptions import (
    DeadlineExceeded,
    NotFound,
    ResourceExhausted,
    TooManyRequests,
    Unauthenticated,
)
from langchain_core.embeddings import Embeddings
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader, PdfWriter
from streamlit.proto.Common_pb2 import FileURLs
from streamlit.runtime.uploaded_file_manager import UploadedFile, UploadedFileRec

from pdf_processor import (
    PDFProcessingError,
    extract_pdf_pages,
    format_file_size,
    read_uploaded_pdf,
    split_pages,
)
from embeddings import create_embeddings
from quiz_generator import QuizGenerationError, evaluate_quiz, generate_quiz
from rag_pipeline import (
    GeminiRequestError,
    NOT_FOUND_ANSWER,
    NOT_FOUND_ANSWER_TELUGU,
    answer_question,
)
from study_notes import notes_pdf
from utils import file_sha256, safe_filename
from vector_store import VectorStoreManager


class FakeEmbeddings(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        values = [0.0, 0.0, 0.0]
        for index, character in enumerate(text.lower()):
            values[ord(character) % len(values)] += 1.0
        return values


class CountingEmbeddings(FakeEmbeddings):
    def __init__(self) -> None:
        self.document_calls = 0
        self.query_calls = 0

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_calls += 1
        return [FakeEmbeddings.embed_query(self, text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        self.query_calls += 1
        return super().embed_query(text)


class EmptySearch:
    def search(self, query: str, k: int) -> list:
        return []


class FixedSearch:
    def __init__(self, documents: list[Document]) -> None:
        self.documents = documents

    def search(self, query: str, k: int) -> list:
        return [(document, 0.9) for document in self.documents[:k]]


def make_pdf(text: str) -> bytes:
    output = BytesIO()
    pdf = canvas.Canvas(output)
    pdf.drawString(72, 720, text)
    pdf.save()
    return output.getvalue()


def make_encrypted_pdf(password: str) -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(width=100, height=100)
    writer.encrypt(password)
    output = BytesIO()
    writer.write(output)
    return output.getvalue()


class CoreTests(unittest.TestCase):
    def test_streamlit_upload_is_read_from_start_even_if_cursor_was_consumed(self) -> None:
        sample = (Path("samples") / "sample_biology.pdf").read_bytes()
        uploaded = UploadedFile(
            UploadedFileRec(
                file_id="sample",
                name="sample_biology.pdf",
                type="application/pdf",
                data=sample,
            ),
            FileURLs(),
        )
        uploaded.read()
        self.assertEqual(uploaded.tell(), len(sample))

        data = read_uploaded_pdf(uploaded)

        self.assertEqual(len(data), uploaded.size)
        self.assertEqual(data[:5], b"%PDF-")
        self.assertEqual(uploaded.tell(), 0)
        pages = extract_pdf_pages(data, uploaded.name)
        self.assertIn("Photosynthesis", pages[0].page_content)

    def test_upload_read_checks_streamlit_reported_size(self) -> None:
        class SizedUpload(BytesIO):
            size = 10

        upload = SizedUpload(b"%PDF-")
        with self.assertRaisesRegex(PDFProcessingError, "upload appears incomplete"):
            read_uploaded_pdf(upload)
        self.assertEqual(upload.tell(), 0)

    def test_upload_read_and_size_display_handle_zero_bytes(self) -> None:
        self.assertEqual(read_uploaded_pdf(BytesIO(b"")), b"")
        self.assertEqual(format_file_size(0), "0 bytes")
        with self.assertRaisesRegex(PDFProcessingError, "empty"):
            extract_pdf_pages(b"", "empty.pdf")

    def test_non_pdf_signature_is_rejected(self) -> None:
        with self.assertRaisesRegex(PDFProcessingError, "not a valid PDF"):
            extract_pdf_pages(b"not a PDF", "notes.pdf")

    def test_corrupted_pdf_is_reported_as_corrupted(self) -> None:
        with self.assertRaisesRegex(PDFProcessingError, "corrupted or incomplete"):
            extract_pdf_pages(b"%PDF-1.7\nnot a valid PDF", "broken.pdf")

    def test_password_protected_pdf_is_reported_clearly(self) -> None:
        with self.assertRaisesRegex(PDFProcessingError, "password-protected"):
            extract_pdf_pages(make_encrypted_pdf("secret"), "protected.pdf")

    def test_scanned_or_blank_pdf_reports_missing_selectable_text(self) -> None:
        with self.assertRaisesRegex(PDFProcessingError, "scanned/image-only or blank"):
            extract_pdf_pages(make_pdf(""), "scanned.pdf")

    def test_pdf_text_is_extracted_and_split_with_source_metadata(self) -> None:
        pages = extract_pdf_pages(make_pdf("Photosynthesis converts light into chemical energy."), "biology.pdf")
        chunks = split_pages(pages, chunk_size=24, chunk_overlap=4)
        self.assertTrue(chunks)
        self.assertEqual(chunks[0].metadata["source"], "biology.pdf")
        self.assertEqual(chunks[0].metadata["page"], 1)

    def test_bundled_sample_pdf_is_readable(self) -> None:
        pages = extract_pdf_pages(
            (Path("samples") / "sample_biology.pdf").read_bytes(),
            "sample_biology.pdf",
        )
        self.assertIn("Photosynthesis", pages[0].page_content)

    def test_pdf_page_text_is_cached_without_reusing_file_metadata(self) -> None:
        sample = make_pdf("A unique cached extraction sample.")
        with patch("pdf_processor.PdfReader", wraps=PdfReader) as reader:
            first = extract_pdf_pages(sample, "first.pdf", "first-id")
            second = extract_pdf_pages(sample, "second.pdf", "second-id")

        self.assertEqual(reader.call_count, 1)
        self.assertEqual(first[0].metadata["source"], "first.pdf")
        self.assertEqual(second[0].metadata["source"], "second.pdf")
        self.assertEqual(second[0].metadata["document_id"], "second-id")

    def test_split_chunks_are_cached_without_reusing_source_metadata(self) -> None:
        content = "A unique chunking cache test. " * 10
        with patch(
            "pdf_processor.RecursiveCharacterTextSplitter",
            wraps=RecursiveCharacterTextSplitter,
        ) as splitter:
            first = split_pages(
                [Document(page_content=content, metadata={"source": "first.pdf", "page": 1})],
                chunk_size=32,
                chunk_overlap=4,
            )
            second = split_pages(
                [Document(page_content=content, metadata={"source": "second.pdf", "page": 2})],
                chunk_size=32,
                chunk_overlap=4,
            )

        self.assertEqual(splitter.call_count, 1)
        self.assertEqual(first[0].metadata["source"], "first.pdf")
        self.assertEqual(second[0].metadata["source"], "second.pdf")
        self.assertEqual(second[0].metadata["page"], 2)

    def test_sample_pdf_text_is_chunked_and_indexed_for_retrieval(self) -> None:
        sample = (Path("samples") / "sample_biology.pdf").read_bytes()
        document_id = file_sha256(sample)
        pages = extract_pdf_pages(sample, "sample_biology.pdf", document_id)
        chunks = split_pages(pages)
        with tempfile.TemporaryDirectory() as temporary_directory:
            manager = VectorStoreManager(
                FakeEmbeddings(), directory=Path(temporary_directory)
            )
            manager.add_documents(chunks)
            retrieved = manager.documents_for_source(document_id)
        self.assertTrue(retrieved)
        self.assertIn("Photosynthesis", "\n".join(doc.page_content for doc in retrieved))

    def test_invalid_and_empty_text_pdfs_are_rejected(self) -> None:
        with self.assertRaises(PDFProcessingError):
            extract_pdf_pages(b"not a pdf", "notes.pdf")
        with self.assertRaises(PDFProcessingError):
            extract_pdf_pages(make_pdf(""), "empty.pdf")

    def test_filename_is_reduced_to_safe_leaf(self) -> None:
        self.assertEqual(safe_filename("../../week 1: notes.pdf"), "week_1_notes.pdf")

    def test_pdf_export_has_valid_signature(self) -> None:
        self.assertTrue(notes_pdf("Key idea\n- Review this", "Revision Notes").startswith(b"%PDF"))

    def test_hash_is_deterministic(self) -> None:
        self.assertEqual(file_sha256(b"same"), file_sha256(b"same"))
        self.assertNotEqual(file_sha256(b"same"), file_sha256(b"different"))

    def test_faiss_index_persists_without_pickle_and_filters_by_document(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            manager = VectorStoreManager(FakeEmbeddings(), directory=directory)
            manager.add_documents(
                [
                    Document(
                        page_content="Photosynthesis uses sunlight.",
                        metadata={"source": "biology.pdf", "page": 1, "document_id": "doc-a"},
                    ),
                    Document(
                        page_content="Gravity attracts objects.",
                        metadata={"source": "physics.pdf", "page": 2, "document_id": "doc-b"},
                    ),
                ]
            )
            self.assertFalse((directory / "study_materials.pkl").exists())
            loaded_manager = VectorStoreManager(FakeEmbeddings(), directory=directory)
            self.assertTrue(loaded_manager.load())
            results = loaded_manager.search("sunlight plants", k=1)
            self.assertEqual(results[0][0].metadata["document_id"], "doc-a")
            self.assertEqual(
                [doc.metadata["document_id"] for doc in loaded_manager.documents_for_source("doc-b")],
                ["doc-b"],
            )

    def test_document_and_query_embeddings_are_reused(self) -> None:
        embeddings = CountingEmbeddings()
        with tempfile.TemporaryDirectory() as temporary_directory:
            manager = VectorStoreManager(
                embeddings, directory=Path(temporary_directory)
            )
            text = "Photosynthesis uses sunlight."
            manager.add_documents(
                [
                    Document(page_content=text, metadata={"source": "a.pdf", "page": 1}),
                    Document(page_content=text, metadata={"source": "b.pdf", "page": 1}),
                ]
            )
            manager.add_documents(
                [Document(page_content=text, metadata={"source": "c.pdf", "page": 1})]
            )
            manager.search("sunlight plants", k=1)
            manager.search("sunlight plants", k=1)

        self.assertEqual(embeddings.document_calls, 1)
        self.assertEqual(embeddings.query_calls, 1)

    def test_incomplete_faiss_index_is_reported_instead_of_overwritten(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            manager = VectorStoreManager(FakeEmbeddings(), directory=directory)
            manager.add_documents(
                [Document(page_content="A study passage.", metadata={"source": "a.pdf"})]
            )
            manager.data_path.unlink()
            with self.assertRaises(RuntimeError):
                VectorStoreManager(FakeEmbeddings(), directory=directory).load()

    def test_rag_abstains_when_no_relevant_passages_exist(self) -> None:
        result = answer_question("What is photosynthesis?", EmptySearch(), "unused")
        self.assertEqual(result["answer"], NOT_FOUND_ANSWER)
        self.assertEqual(result["sources"], [])
        self.assertEqual(result["citations"], [])

    def test_rag_uses_recent_conversation_and_returns_page_passages_in_telugu(self) -> None:
        document = Document(
            page_content="Photosynthesis converts light energy into chemical energy.",
            metadata={"source": "biology.pdf", "page": 3},
        )
        history = [
            {"question": "What is photosynthesis?", "answer": "It is a plant process."}
        ]
        with patch("rag_pipeline.ChatGoogleGenerativeAI") as model:
            model.return_value.invoke.return_value = SimpleNamespace(
                content="కాంతి శక్తి రసాయన శక్తిగా మారుతుంది."
            )
            result = answer_question(
                "Explain that process.",
                FixedSearch([document]),
                "test-key",
                conversation_history=history,
                language="Telugu",
            )

        self.assertEqual(
            model.call_args.kwargs["timeout"],
            30,
        )
        self.assertEqual(model.call_args.kwargs["max_retries"], 0)
        prompt = model.return_value.invoke.call_args.args[0]
        self.assertIn("What is photosynthesis?", prompt)
        self.assertIn("Telugu", prompt)
        self.assertEqual(
            result["citations"],
            [
                {
                    "source": "biology.pdf",
                    "page": 3,
                    "passage": "Photosynthesis converts light energy into chemical energy.",
                }
            ],
        )
        self.assertTrue(result["grounded"])

    def test_rag_reports_gemini_timeout_and_quota_errors(self) -> None:
        document = Document(
            page_content="Photosynthesis converts light into chemical energy.",
            metadata={"source": "biology.pdf", "page": 1},
        )
        for error, expected_message in (
            (DeadlineExceeded("deadline"), "took too long"),
            (
                ResourceExhausted(
                    "429 quota exceeded", errors=[{"retryDelay": "27s"}]
                ),
                "Daily AI usage limit reached",
            ),
            (TooManyRequests("429 quota exceeded"), "Daily AI usage limit reached"),
            (Unauthenticated("unauthorized"), "rejected the API key"),
            (NotFound("missing model"), "was not found"),
        ):
            with self.subTest(error=type(error).__name__):
                with patch("rag_pipeline.ChatGoogleGenerativeAI") as model:
                    model.return_value.invoke.side_effect = error
                    with self.assertRaises(GeminiRequestError) as raised:
                        answer_question(
                            "What is photosynthesis?",
                            FixedSearch([document]),
                            "test-key",
                        )
                    self.assertRegex(str(raised.exception), expected_message)
                    self.assertEqual(model.return_value.invoke.call_count, 1)
                    if isinstance(error, (ResourceExhausted, TooManyRequests)):
                        self.assertEqual(
                            str(raised.exception),
                            "Daily AI usage limit reached. "
                            "Please try again after your quota resets.",
                        )
                    if isinstance(error, ResourceExhausted):
                        self.assertEqual(
                            raised.exception.retry_information,
                            "Google suggests trying again in about 27 seconds.",
                        )

    def test_rag_maps_quota_errors_from_embedding_wrappers(self) -> None:
        class QuotaSearch:
            def search(self, query: str, k: int) -> list:
                try:
                    raise ResourceExhausted("429 quota exceeded")
                except ResourceExhausted as exc:
                    raise RuntimeError("Embedding request failed") from exc

        with self.assertRaisesRegex(
            GeminiRequestError, "Daily AI usage limit reached"
        ):
            answer_question("A grounded question", QuotaSearch(), "test-key")

    def test_embedding_requests_have_finite_timeout_and_no_retries(self) -> None:
        class FakeGoogleService:
            def __init__(self) -> None:
                self.calls: list[dict] = []

            def embed_content(self, request: object, **kwargs: object) -> None:
                self.calls.append({"request": request, **kwargs})

            def batch_embed_contents(self, request: object, **kwargs: object) -> None:
                self.calls.append({"request": request, **kwargs})

        service = FakeGoogleService()
        with patch(
            "embeddings.GoogleGenerativeAIEmbeddings",
            return_value=SimpleNamespace(client=service),
        ):
            embeddings = create_embeddings("test-key")

        embeddings.client.embed_content("query")
        embeddings.client.batch_embed_contents("documents")
        self.assertEqual(
            service.calls,
            [
                {"request": "query", "retry": None, "timeout": 30},
                {"request": "documents", "retry": None, "timeout": 30},
            ],
        )

    def test_rag_abstains_in_selected_language(self) -> None:
        result = answer_question(
            "What is not in the file?",
            EmptySearch(),
            "unused",
            language="Telugu",
        )
        self.assertEqual(result["answer"], NOT_FOUND_ANSWER_TELUGU)
        self.assertFalse(result["grounded"])

    def test_quiz_evaluation_tracks_correct_and_incorrect_answers(self) -> None:
        questions = [
            {
                "question": "Which energy source is used?",
                "answer": "Light",
                "explanation": "Plants use light.",
                "source": "biology.pdf, page 1",
            },
            {
                "question": "Which gas is released?",
                "answer": "Oxygen",
                "explanation": "The material describes oxygen release.",
                "source": "biology.pdf, page 2",
            },
        ]

        result = evaluate_quiz(questions, ["Light", "Carbon dioxide"])

        self.assertEqual(result["score"], 1)
        self.assertEqual(result["total"], 2)
        self.assertEqual(result["percentage"], 50)
        self.assertEqual(
            [detail["correct"] for detail in result["details"]], [True, False]
        )
        self.assertEqual(result["details"][1]["selected"], "Carbon dioxide")

    def test_quiz_evaluation_rejects_mismatched_answer_count(self) -> None:
        with self.assertRaisesRegex(ValueError, "does not match"):
            evaluate_quiz([{"question": "Q", "answer": "A"}], [])

    def test_quiz_requires_sources_from_the_provided_material(self) -> None:
        document = Document(
            page_content="Plants use light energy.",
            metadata={"source": "biology.pdf", "page": 1},
        )
        valid_question = {
            "question": "What do plants use?",
            "options": ["Light energy", "Sound", "Metal", "Salt"],
            "answer": "Light energy",
            "explanation": "The material states that plants use light energy.",
            "source": "biology.pdf, page 1",
        }
        with patch("quiz_generator.ChatGoogleGenerativeAI") as model:
            model.return_value.invoke.return_value = SimpleNamespace(
                content=json.dumps({"questions": [valid_question]})
            )
            result = generate_quiz([document], "test-key", question_count=1)
            self.assertEqual(result[0]["source"], "biology.pdf, page 1")
            invalid_question = dict(valid_question, source="made-up.pdf, page 99")
            model.return_value.invoke.return_value = SimpleNamespace(
                content=json.dumps({"questions": [invalid_question]})
            )
            with self.assertRaises(QuizGenerationError):
                generate_quiz([document], "test-key", question_count=1)


if __name__ == "__main__":
    unittest.main()
