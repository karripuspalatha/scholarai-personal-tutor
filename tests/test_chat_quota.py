import unittest
from pathlib import Path
import tempfile
from unittest.mock import patch

from gemini_errors import GeminiRequestError
from streamlit.testing.v1 import AppTest


class ChatQuotaTests(unittest.TestCase):
    def test_quota_preserves_question_and_history_until_explicit_retry(self) -> None:
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        history_path_patch = patch(
            "history_store.HISTORY_DB_PATH",
            Path(temporary_directory.name) / "history.sqlite3",
        )
        history_path_patch.start()
        self.addCleanup(history_path_patch.stop)
        app = AppTest.from_file(
            str(Path(__file__).resolve().parents[1] / "app.py"),
            default_timeout=20,
        ).run()
        previous_exchange = {
            "question": "Earlier question",
            "answer": "Earlier answer",
            "sources": [],
            "citations": [],
            "timestamp": "2026-12-05T23:00+05:30",
        }
        app.session_state["history"] = [previous_exchange]
        app.session_state["vector_manager"] = object()
        app.radio[0].set_value("AI Chat Tutor").run()

        with patch(
            "rag_pipeline.answer_question",
            side_effect=[
                GeminiRequestError(
                    "Daily AI usage limit reached. Please try again after your quota resets.",
                    "Google suggests trying again in about 27 seconds.",
                ),
                {
                    "answer": "Answer after retry.",
                    "sources": [],
                    "citations": [],
                    "grounded": True,
                },
            ],
        ) as answer_question:
            app.chat_input[0].set_value("Question held for retry").run()

            self.assertEqual(answer_question.call_count, 1)
            self.assertEqual(
                app.session_state["pending_chat_question"]["question"],
                "Question held for retry",
            )
            self.assertEqual(app.session_state["history"], [previous_exchange])
            self.assertTrue(
                any(
                    "Daily AI usage limit reached" in str(item.value)
                    for item in app.error
                )
            )
            self.assertTrue(
                any("27 seconds" in str(item.value) for item in app.caption)
            )
            rendered_text = [
                str(item.value)
                for element_type in ("markdown", "caption", "error", "info", "warning")
                for item in app.get(element_type)
            ]
            self.assertFalse(
                any(
                    "Searching your materials and preparing an answer" in text
                    for text in rendered_text
                )
            )

            app.radio[0].set_value("Dashboard").run()
            app.radio[0].set_value("AI Chat Tutor").run()
            self.assertEqual(answer_question.call_count, 1)

            next(button for button in app.button if button.label == "Retry").click().run()

            self.assertEqual(answer_question.call_count, 2)
            self.assertIsNone(app.session_state["pending_chat_question"])
            self.assertEqual(app.session_state["history"][0], previous_exchange)
            self.assertEqual(
                app.session_state["history"][-1]["question"],
                "Question held for retry",
            )
            self.assertEqual(
                app.session_state["history"][-1]["answer"],
                "Answer after retry.",
            )
            self.assertFalse(app.exception)


if __name__ == "__main__":
    unittest.main()
