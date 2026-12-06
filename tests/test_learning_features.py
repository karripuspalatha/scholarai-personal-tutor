"""Tests for language modes and persistent learner history."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from langchain_core.documents import Document
from streamlit.testing.v1 import AppTest

from history_store import (
    clear_chat_sessions,
    create_chat_session,
    initialize_history_storage,
    list_chat_sessions,
    load_chat_exchanges,
    load_quiz_attempts,
    save_chat_exchange,
    save_quiz_attempt,
)
from quiz_generator import evaluate_quiz, generate_quiz
from rag_pipeline import NOT_FOUND_ANSWER_TANGLISH, answer_question
from study_notes import generate_notes


class FixedSearch:
    def __init__(self, documents: list[Document]) -> None:
        self.documents = documents

    def search(self, query: str, k: int) -> list:
        return [(document, 0.9) for document in self.documents[:k]]


class EmptySearch:
    def search(self, query: str, k: int) -> list:
        return []


class LearningFeatureTests(unittest.TestCase):
    def test_chat_sessions_and_exchanges_persist_separately(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            database = Path(temporary_directory) / "history.sqlite3"
            initialize_history_storage(database)
            first = create_chat_session("Photosynthesis", "Telugu", database)
            second = create_chat_session("Cell structure", "Simple English", database)
            exchange = {
                "question": "What is it?",
                "answer": "A process.",
                "sources": ["biology.pdf"],
                "citations": [{"source": "biology.pdf", "page": 2}],
                "language": "Telugu",
                "timestamp": "2026-12-06T09:00+05:30",
            }
            save_chat_exchange(first["session_id"], exchange, database)

            sessions = list_chat_sessions(database)

            self.assertEqual(len(sessions), 2)
            first_session = next(
                session
                for session in sessions
                if session["session_id"] == first["session_id"]
            )
            second_session = next(
                session
                for session in sessions
                if session["session_id"] == second["session_id"]
            )
            self.assertTrue(first_session["created_at"])
            self.assertEqual(first_session["exchange_count"], 1)
            self.assertEqual(second_session["exchange_count"], 0)
            self.assertEqual(
                load_chat_exchanges(first["session_id"], database), [exchange]
            )
            self.assertEqual(load_chat_exchanges(second["session_id"], database), [])

    def test_quiz_attempts_and_retake_data_persist(self) -> None:
        questions = [
            {
                "question": "What do plants use?",
                "options": ["Light", "Sound", "Metal", "Salt"],
                "answer": "Light",
                "explanation": "Plants use light energy.",
                "source": "biology.pdf, page 1",
                "topic": "Photosynthesis",
            }
        ]
        result = evaluate_quiz(questions, ["Sound"])
        self.assertEqual(result["score"], 0)
        self.assertEqual(result["details"][0]["topic"], "Photosynthesis")
        self.assertEqual(result["details"][0]["options"], questions[0]["options"])

        with tempfile.TemporaryDirectory() as temporary_directory:
            database = Path(temporary_directory) / "history.sqlite3"
            initialize_history_storage(database)
            attempt = {
                "timestamp": "2026-12-06T09:00+05:30",
                "source": "biology.pdf",
                "document_id": "biology-hash",
                **result,
            }
            save_quiz_attempt(attempt, database)

            saved_attempts = load_quiz_attempts(database)

            self.assertEqual(len(saved_attempts), 1)
            self.assertEqual(saved_attempts[0]["percentage"], 0)
            self.assertEqual(saved_attempts[0]["language"], "Simple English")
            self.assertEqual(
                saved_attempts[0]["details"][0]["options"], questions[0]["options"]
            )

    def test_clear_chat_history_does_not_clear_quiz_scores(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            database = Path(temporary_directory) / "history.sqlite3"
            initialize_history_storage(database)
            session = create_chat_session(path=database)
            save_chat_exchange(
                session["session_id"],
                {"question": "Q", "answer": "A", "timestamp": "now"},
                database,
            )
            save_quiz_attempt(
                {
                    "timestamp": "now",
                    "source": "biology.pdf",
                    "document_id": "bio",
                    "score": 1,
                    "total": 1,
                    "percentage": 100,
                    "details": [],
                },
                database,
            )

            clear_chat_sessions(database)

            self.assertEqual(list_chat_sessions(database), [])
            self.assertEqual(len(load_quiz_attempts(database)), 1)

    def test_tanglish_mode_and_not_found_reply(self) -> None:
        missing = answer_question(
            "What is absent?",
            EmptySearch(),
            "unused",
            language="Telugu + English (Tanglish)",
        )
        self.assertEqual(missing["answer"], NOT_FOUND_ANSWER_TANGLISH)

        document = Document(
            page_content="Photosynthesis converts light energy into chemical energy.",
            metadata={"source": "biology.pdf", "page": 1},
        )
        with patch("rag_pipeline.ChatGoogleGenerativeAI") as model:
            model.return_value.invoke.return_value = SimpleNamespace(
                content="Photosynthesis ante plants food tayaru chesukune process."
            )
            answer_question(
                "Explain photosynthesis.",
                FixedSearch([document]),
                "test-key",
                language="Telugu + English (Tanglish)",
            )
            prompt = model.return_value.invoke.call_args.args[0]
        self.assertIn("Telugu written using English letters", prompt)
        self.assertIn("beginner-friendly", prompt)

    def test_notes_and_quiz_prompts_use_the_selected_language(self) -> None:
        document = Document(
            page_content="Photosynthesis uses light.",
            metadata={"source": "biology.pdf", "page": 1},
        )
        with patch("study_notes.ChatGoogleGenerativeAI") as notes_model:
            notes_model.return_value.invoke.return_value = SimpleNamespace(
                content="Mukhyamaina points"
            )
            generate_notes(
                [document], "test-key", "Revision notes", language="Telugu"
            )
            notes_prompt = notes_model.return_value.invoke.call_args.args[0]
        self.assertIn("beginner-friendly Telugu", notes_prompt)

        question = {
            "question": "Plants use?",
            "options": ["Light", "Sound", "Metal", "Salt"],
            "answer": "Light",
            "topic": "Photosynthesis",
            "explanation": "The material says plants use light.",
            "source": "biology.pdf, page 1",
        }
        with patch("quiz_generator.ChatGoogleGenerativeAI") as quiz_model:
            quiz_model.return_value.invoke.return_value = SimpleNamespace(
                content=json.dumps({"questions": [question]})
            )
            generated = generate_quiz(
                [document],
                "test-key",
                question_count=1,
                language="Telugu + English (Tanglish)",
            )
            quiz_prompt = quiz_model.return_value.invoke.call_args.args[0]
        self.assertEqual(generated[0]["topic"], "Photosynthesis")
        self.assertIn("Tanglish", quiz_prompt)
        self.assertIn("simple examples", quiz_prompt)

    def test_six_navigation_pages_and_chat_language_selector(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            database = Path(temporary_directory) / "history.sqlite3"
            with patch("history_store.HISTORY_DB_PATH", database):
                initialize_history_storage()
                save_quiz_attempt(
                    {
                        "timestamp": "2026-12-06T09:00+05:30",
                        "source": "biology.pdf",
                        "document_id": "biology-hash",
                        "score": 1,
                        "total": 2,
                        "percentage": 50,
                        "details": [
                            {
                                "question": "What do plants use?",
                                "selected": "Sound",
                                "answer": "Light",
                                "correct": False,
                                "explanation": "Plants use light.",
                                "source": "biology.pdf, page 1",
                                "topic": "Photosynthesis",
                                "options": ["Light", "Sound", "Metal", "Salt"],
                            },
                            {
                                "question": "Which gas is released?",
                                "selected": "Oxygen",
                                "answer": "Oxygen",
                                "correct": True,
                                "explanation": "The material mentions oxygen.",
                                "source": "biology.pdf, page 2",
                                "topic": "Photosynthesis",
                                "options": [
                                    "Oxygen",
                                    "Carbon dioxide",
                                    "Nitrogen",
                                    "Hydrogen",
                                ],
                            },
                        ],
                    }
                )
                app = AppTest.from_file(
                    str(Path(__file__).resolve().parents[1] / "app.py"),
                    default_timeout=20,
                ).run()
                for page in (
                    "Dashboard",
                    "Upload Documents",
                    "AI Chat Tutor",
                    "Quiz Generator",
                    "Study Notes",
                    "Chat History",
                ):
                    app.radio[0].set_value(page).run()
                    self.assertFalse(app.exception, f"{page} raised an app error")
                    if page == "Quiz Generator":
                        self.assertTrue(
                            any(
                                item.value == "Topics to review"
                                for item in app.caption
                            )
                        )
                app.radio[0].set_value("Quiz Generator").run()
                next(
                    button
                    for button in app.button
                    if button.label == "Retake this quiz"
                ).click().run()
                self.assertIn(
                    "What do plants use?",
                    "\n".join(str(item.value) for item in app.markdown),
                )
                self.assertFalse(app.exception)

                next(
                    widget for widget in app.radio if widget.label == "Navigation"
                ).set_value("AI Chat Tutor").run()
                language_selector = next(
                    selector
                    for selector in app.selectbox
                    if selector.label == "Answer language"
                )
                self.assertIn("Telugu + English (Tanglish)", language_selector.options)
                language_selector.set_value("Telugu + English (Tanglish)").run()
                self.assertEqual(
                    app.session_state["tutor_language"],
                    "Telugu + English (Tanglish)",
                )

    def test_chat_history_reopens_another_session_and_starts_a_new_chat(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            database = Path(temporary_directory) / "history.sqlite3"
            with patch("history_store.HISTORY_DB_PATH", database):
                initialize_history_storage()
                old_session = create_chat_session(
                    "Older biology chat", "Telugu", database
                )
                save_chat_exchange(
                    old_session["session_id"],
                    {
                        "question": "What is a cell?",
                        "answer": "A cell is a basic unit.",
                        "sources": ["biology.pdf"],
                        "citations": [{"source": "biology.pdf", "page": 2}],
                        "timestamp": "2026-12-05T12:00+05:30",
                    },
                )
                recent_session = create_chat_session(
                    "Recent chemistry chat", "Simple English", database
                )
                save_chat_exchange(
                    recent_session["session_id"],
                    {
                        "question": "What is an atom?",
                        "answer": "An atom is a tiny unit of matter.",
                        "sources": ["chemistry.pdf"],
                        "citations": [{"source": "chemistry.pdf", "page": 4}],
                        "timestamp": "2026-12-06T09:00+05:30",
                    },
                )
                app = AppTest.from_file(
                    str(Path(__file__).resolve().parents[1] / "app.py"),
                    default_timeout=20,
                ).run()
                app.radio[0].set_value("Chat History").run()
                conversation_selector = next(
                    selector
                    for selector in app.selectbox
                    if selector.label == "Previous conversations"
                )
                older_label = next(
                    label for label in conversation_selector.options
                    if label.startswith("Older biology chat")
                )
                conversation_selector.set_value(older_label).run()
                next(button for button in app.button if button.label == "Open conversation").click().run()
                self.assertIn(
                    "What is a cell?",
                    "\n".join(str(item.value) for item in app.markdown),
                )
                self.assertFalse(app.exception)

                app.radio[0].set_value("AI Chat Tutor").run()
                language_selector = next(
                    selector
                    for selector in app.selectbox
                    if selector.label == "Answer language"
                )
                self.assertEqual(language_selector.value, "Telugu")

                app.radio[0].set_value("Chat History").run()
                conversation_selector = next(
                    selector
                    for selector in app.selectbox
                    if selector.label == "Previous conversations"
                )
                recent_label = next(
                    label for label in conversation_selector.options
                    if label.startswith("Recent chemistry chat")
                )
                conversation_selector.set_value(recent_label).run()
                next(
                    button
                    for button in app.button
                    if button.label == "Open conversation"
                ).click().run()
                app.radio[0].set_value("AI Chat Tutor").run()
                language_selector = next(
                    selector
                    for selector in app.selectbox
                    if selector.label == "Answer language"
                )
                self.assertEqual(language_selector.value, "Simple English")
                self.assertFalse(app.exception)

                next(button for button in app.button if button.label == "＋ New chat").click().run()
                self.assertEqual(len(list_chat_sessions()), 3)
                self.assertEqual(app.session_state["history"], [])

                next(
                    widget for widget in app.radio if widget.label == "Navigation"
                ).set_value("Chat History").run()
                next(
                    button
                    for button in app.button
                    if button.label == "Clear chat history"
                ).click().run()
                next(
                    button
                    for button in app.button
                    if button.label == "Confirm clear history"
                ).click().run()
                self.assertEqual(list_chat_sessions(), [])

    def test_first_question_creates_chat_without_changing_instantiated_language_widget(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            database = Path(temporary_directory) / "history.sqlite3"
            with (
                patch("history_store.HISTORY_DB_PATH", database),
                patch("config.GEMINI_API_KEY", ""),
                patch.dict("os.environ", {"GEMINI_API_KEY": ""}),
            ):
                initialize_history_storage(database)
                app = AppTest.from_file(
                    str(Path(__file__).resolve().parents[1] / "app.py"),
                    default_timeout=20,
                ).run()
                app.radio[0].set_value("AI Chat Tutor").run()
                language_selector = next(
                    selector
                    for selector in app.selectbox
                    if selector.label == "Answer language"
                )
                language_selector.set_value("Telugu").run()
                app.chat_input[0].set_value("What is photosynthesis?").run()

                sessions = list_chat_sessions(database)
                self.assertEqual(len(sessions), 1)
                self.assertEqual(sessions[0]["language"], "Telugu")
                self.assertEqual(app.session_state["tutor_language"], "Telugu")
                self.assertEqual(
                    app.session_state["pending_chat_question"]["language"],
                    "Telugu",
                )
                self.assertIn(
                    "Add your Gemini API key",
                    app.session_state["pending_chat_error"]["message"],
                )
                self.assertFalse(app.exception)

    def test_quiz_ui_shows_one_question_and_advances_with_progress(self) -> None:
        class FakeManager:
            def get_manifest(self) -> list[dict]:
                return [
                    {
                        "name": "biology.pdf",
                        "sha256": "biology-hash",
                    }
                ]

            def documents_for_source(self, document_id: str) -> list[Document]:
                return [
                    Document(
                        page_content="Plants use light.",
                        metadata={"source": "biology.pdf", "page": 1},
                    )
                ]

        questions = [
            {
                "question": f"Question {index}",
                "options": ["A", "B", "C", "D"],
                "answer": "A",
                "explanation": "The material supports A.",
                "source": "biology.pdf, page 1",
                "topic": "Photosynthesis",
            }
            for index in range(1, 4)
        ]
        with tempfile.TemporaryDirectory() as temporary_directory:
            database = Path(temporary_directory) / "history.sqlite3"
            with (
                patch("history_store.HISTORY_DB_PATH", database),
                patch("config.GEMINI_API_KEY", "test-key"),
                patch("quiz_generator.generate_quiz", return_value=questions),
            ):
                app = AppTest.from_file(
                    str(Path(__file__).resolve().parents[1] / "app.py"),
                    default_timeout=20,
                ).run()
                app.session_state["vector_manager"] = FakeManager()
                app.radio[0].set_value("Quiz Generator").run()
                next(button for button in app.button if button.label == "Generate quiz").click().run()

                visible_markdown = "\n".join(str(item.value) for item in app.markdown)
                self.assertIn("Question 1", visible_markdown)
                self.assertNotIn("Question 2", visible_markdown)
                self.assertTrue(app.get("progress"))
                self.assertIn("Next question", [button.label for button in app.button])
                self.assertFalse(app.exception)
                answer_radio = next(widget for widget in app.radio if "A" in widget.options)
                answer_radio.set_value("A")
                next(button for button in app.button if button.label == "Next question").click().run()
                next_markdown = "\n".join(str(item.value) for item in app.markdown)
                self.assertIn("Question 2", next_markdown)
                self.assertNotIn("Question 3", next_markdown)
                self.assertFalse(app.exception)
                answer_radio = next(widget for widget in app.radio if "A" in widget.options)
                answer_radio.set_value("A")
                next(button for button in app.button if button.label == "Next question").click().run()
                self.assertIn(
                    "Question 3",
                    "\n".join(str(item.value) for item in app.markdown),
                )
                answer_radio = next(widget for widget in app.radio if "A" in widget.options)
                answer_radio.set_value("A")
                next(button for button in app.button if button.label == "Submit quiz").click().run()
                self.assertEqual(app.session_state["quiz_result"]["score"], 3)
                self.assertEqual(app.session_state["quiz_result"]["percentage"], 100)
                self.assertEqual(len(load_quiz_attempts()), 1)


if __name__ == "__main__":
    unittest.main()
