"""Tests for AI mock interview generation, evaluation, and persistence."""

import json
import os
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from google.api_core.exceptions import ResourceExhausted
from langchain_core.documents import Document
from streamlit.testing.v1 import AppTest

from gemini_errors import GeminiRequestError
from interview_engine import (
    InterviewGenerationError,
    build_interview_summary,
    evaluate_interview_answer,
    generate_interview_question,
)
from interview_pages import _persist_completed_interview, _retrieve_interview_documents
from learning_store import (
    initialize_learning_storage,
    list_interview_sessions,
    load_interview_session,
    save_interview_session,
)


class InterviewTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.database = Path(self.temporary_directory.name) / "history.sqlite3"
        initialize_learning_storage(self.database)

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    @staticmethod
    def _turns(count: int = 5) -> list[dict]:
        return [
            {
                "question": f"Question {index}",
                "topic": "Python basics",
                "answer": f"Candidate answer {index}",
                "sources": [{"source": "python.pdf", "page": 2}],
                "evaluation": {
                    "technical_correctness": 8,
                    "concept_understanding": 7,
                    "completeness": 6,
                    "clarity": 8,
                    "relevance": 9,
                    "score": 7.6,
                    "what_was_correct": "The core idea is correct.",
                    "what_was_missing": "Add an edge case.",
                    "improved_sample_answer": "A concise improved response.",
                    "suggestions": ["Mention an edge case."],
                    "follow_up_question": None,
                },
            }
            for index in range(1, count + 1)
        ]

    def test_questions_cover_domains_difficulties_and_interview_types(self) -> None:
        scenarios = [
            ("Python", "Beginner", "Technical"),
            ("SQL", "Intermediate", "Mixed"),
            ("General Technical", "Advanced", "HR"),
        ]
        for index, (domain, difficulty, interview_type) in enumerate(scenarios, start=1):
            response = json.dumps(
                {
                    "question": f"Question {index}?",
                    "topic": f"{domain} fundamentals",
                    "answer": "This field must not reach the candidate.",
                }
            )
            fake_model = SimpleNamespace(
                invoke=lambda prompt, content=response: SimpleNamespace(content=content)
            )
            with patch("interview_engine.ChatGoogleGenerativeAI", return_value=fake_model):
                question = generate_interview_question(
                    "test-key",
                    domain,
                    difficulty,
                    interview_type,
                    1,
                    5,
                )
            self.assertEqual(set(question), {"question", "topic"})
            self.assertNotIn("answer", question)
            self.assertEqual(question["question"], f"Question {index}?")

    def test_pdf_retrieval_only_returns_selected_documents_and_real_page_metadata(self) -> None:
        selected = Document(
            page_content="Python lists store ordered values.",
            metadata={"document_id": "python-id", "source": "python.pdf", "page": 3},
        )
        unrelated = Document(
            page_content="SQL groups table rows.",
            metadata={"document_id": "sql-id", "source": "sql.pdf", "page": 7},
        )

        class FakeManager:
            def search(self, query: str, k: int) -> list:
                return [(unrelated, 0.99), (selected, 0.8)]

        documents = _retrieve_interview_documents(
            FakeManager(), ["python-id"], "Python lists"
        )

        self.assertEqual(documents, [selected])
        self.assertEqual(
            [{"source": "python.pdf", "page": 3}],
            [
                {"source": item.metadata["source"], "page": item.metadata["page"]}
                for item in documents
            ],
        )

    def test_pdf_retrieval_reports_no_selected_relevant_passages(self) -> None:
        document = Document(
            page_content="SQL content",
            metadata={"document_id": "sql-id", "source": "sql.pdf", "page": 1},
        )

        class FakeManager:
            def search(self, query: str, k: int) -> list:
                return [(document, 0.9)]

        with self.assertRaisesRegex(InterviewGenerationError, "did not return relevant"):
            _retrieve_interview_documents(FakeManager(), ["python-id"], "Python")

    def test_answer_evaluation_scores_all_dimensions_and_follow_up(self) -> None:
        document = Document(
            page_content="A Python list is an ordered, mutable collection.",
            metadata={"source": "python.pdf", "page": 4},
        )
        evaluation = {
            "technical_correctness": 8,
            "concept_understanding": 7,
            "completeness": 6,
            "clarity": 9,
            "relevance": 8,
            "what_was_correct": "You described ordering and mutability correctly.",
            "what_was_missing": "A brief example would make it clearer.",
            "improved_sample_answer": "A list is an ordered, mutable collection.",
            "suggestions": ["Add a short example."],
            "follow_up_question": "How would you update one element?",
        }
        fake_model = SimpleNamespace(
            invoke=lambda prompt: (
                self.assertIn("python.pdf", prompt)
                or self.assertIn("page 4", prompt)
                or SimpleNamespace(content=json.dumps(evaluation))
            )
        )
        with patch("interview_engine.ChatGoogleGenerativeAI", return_value=fake_model):
            result = evaluate_interview_answer(
                "test-key",
                "Python",
                "Beginner",
                "Technical",
                "What is a list?",
                "Python lists",
                "An ordered mutable collection.",
                [document],
                allow_follow_up=True,
            )

        self.assertEqual(result["score"], 7.6)
        self.assertEqual(result["technical_correctness"], 8)
        self.assertEqual(result["follow_up_question"], "How would you update one element?")

    def test_gemini_quota_error_uses_existing_user_facing_mapping(self) -> None:
        fake_model = SimpleNamespace(
            invoke=lambda prompt: (_ for _ in ()).throw(ResourceExhausted("quota"))
        )
        with (
            patch("interview_engine.ChatGoogleGenerativeAI", return_value=fake_model),
            self.assertRaises(GeminiRequestError) as raised,
        ):
            generate_interview_question(
                "test-key", "SQL", "Beginner", "Technical", 1, 5
            )
        self.assertIn("usage limit", str(raised.exception))

    def test_interview_history_persists_and_duplicate_save_is_idempotent(self) -> None:
        turns = self._turns()
        summary = build_interview_summary(turns)
        timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
        session = {
            "session_id": "interview-session-1",
            "domain": "Python",
            "difficulty": "Beginner",
            "question_count": 5,
            "interview_type": "Technical",
            "document_ids": ["python-id"],
            "started_at": timestamp,
            "completed_at": timestamp,
            "turns": turns,
            "summary": summary,
        }

        save_interview_session(session, self.database)
        session["turns"][0]["answer"] = "A changed duplicate must be ignored."
        save_interview_session(session, self.database)
        initialize_learning_storage(self.database)

        saved = load_interview_session("interview-session-1", self.database)
        self.assertEqual(len(list_interview_sessions(self.database)), 1)
        self.assertEqual(saved["domain"], "Python")
        self.assertEqual(saved["turns"][0]["answer"], "Candidate answer 1")
        self.assertEqual(saved["turns"][0]["sources"], [{"source": "python.pdf", "page": 2}])
        self.assertEqual(saved["summary"]["average_score"], 7.6)

    def test_completed_pdf_interview_persists_references_not_vector_documents(self) -> None:
        turns = self._turns()
        turns[0]["_source_documents"] = [
            Document(
                page_content="A Python list is ordered and mutable.",
                metadata={"source": "python.pdf", "page": 4},
            )
        ]
        timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
        active = {
            "session_id": "pdf-interview-session",
            "started_at": timestamp,
            "config": {
                "domain": "Python",
                "difficulty": "Beginner",
                "question_count": 5,
                "interview_type": "Technical",
                "document_ids": ["python-id"],
            },
            "turns": turns,
            "summary": build_interview_summary(turns),
            "saved": False,
        }

        with patch(
            "interview_pages.save_interview_session",
            side_effect=lambda session: save_interview_session(session, self.database),
        ):
            _persist_completed_interview(active)

        saved = load_interview_session("pdf-interview-session", self.database)
        self.assertTrue(active["saved"])
        self.assertEqual(
            saved["turns"][0]["sources"], [{"source": "python.pdf", "page": 2}]
        )
        self.assertNotIn("_source_documents", saved["turns"][0])
        self.assertNotIn(
            "_source_documents", saved["summary"]["correct_answers"][0]
        )

    def test_summary_identifies_strong_and_weak_topics(self) -> None:
        turns = self._turns(2)
        turns[0]["topic"] = "Python lists"
        turns[1]["topic"] = "Python generators"
        turns[1]["evaluation"].update(
            {
                "technical_correctness": 3,
                "concept_understanding": 4,
                "completeness": 3,
                "clarity": 5,
                "relevance": 4,
                "score": 3.8,
            }
        )

        summary = build_interview_summary(turns)

        self.assertEqual(summary["topic_performance"]["Python lists"], 7.6)
        self.assertEqual(summary["topic_performance"]["Python generators"], 3.8)
        self.assertEqual(len(summary["weak_answers"]), 1)
        self.assertIn("Python generators", summary["recommendations"][0])

    def test_streamlit_interview_completes_and_saves_without_live_gemini(self) -> None:
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        question_number = iter(range(1, 6))

        def fake_question(*args: object, **kwargs: object) -> dict[str, str]:
            return {"question": f"Mock question {next(question_number)}?", "topic": "SQL"}

        def fake_evaluation(*args: object, **kwargs: object) -> dict[str, object]:
            return {
                "technical_correctness": 8,
                "concept_understanding": 8,
                "completeness": 7,
                "clarity": 8,
                "relevance": 9,
                "score": 8,
                "what_was_correct": "A clear answer.",
                "what_was_missing": "A further example.",
                "improved_sample_answer": "The improved response.",
                "suggestions": ["Give a concrete example."],
                "follow_up_question": None,
            }

        class FakeManager:
            def get_manifest(self) -> list[dict]:
                return []

        with (
            patch("history_store.HISTORY_DB_PATH", self.database),
            patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}),
            patch("interview_pages.generate_interview_question", side_effect=fake_question),
            patch("interview_pages.evaluate_interview_answer", side_effect=fake_evaluation),
        ):
            app = AppTest.from_file(str(app_path), default_timeout=30).run()
            app.session_state["vector_manager"] = FakeManager()
            app.radio[0].set_value("AI Mock Interview").run()
            app.selectbox[2].set_value(5)
            app.selectbox[3].set_value("HR")
            app.button[0].click().run()
            self.assertIn("Mock question 1?", "\n".join(str(item.value) for item in app.markdown))

            for index in range(5):
                answer = next(
                    item
                    for item in app.text_area
                    if item.label == "Your answer"
                )
                answer.set_value(f"Candidate response {index + 1}.")
                next(item for item in app.button if item.label == "Submit Answer").click().run()
                if index < 4:
                    next(item for item in app.button if item.label == "Next Question").click().run()

            self.assertFalse(app.exception)
            saved_sessions = list_interview_sessions(self.database)
            self.assertEqual(len(saved_sessions), 1)
            self.assertEqual(saved_sessions[0]["interview_type"], "HR")
            self.assertEqual(saved_sessions[0]["question_count"], 5)
            saved = load_interview_session(saved_sessions[0]["session_id"], self.database)
            self.assertEqual(len(saved["turns"]), 5)
            self.assertEqual(saved["summary"]["average_score"], 8.0)


if __name__ == "__main__":
    unittest.main()
