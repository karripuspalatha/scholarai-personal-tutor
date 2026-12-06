"""Tests for AI coding challenges and isolated SQL execution."""

import json
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from coding_practice import (
    CodingProblemError,
    evaluate_coding_solution,
    generate_coding_problem,
    run_sql_solution,
    sql_execution_available,
    validate_coding_problem,
)
from coding_sql_worker import UnsafeQueryError, _prepare_query
from coding_pages import _solution_status
from learning_store import (
    initialize_learning_storage,
    list_coding_attempts,
    save_coding_attempt,
)


def _python_problem() -> dict:
    return {
        "title": "Count positive values",
        "description": "Return the number of positive integers.",
        "examples": [{"input": "[1, -2, 3]", "output": "2"}],
        "constraints": ["The input contains at most 100 values."],
        "starter_code": "def count_positive(values):\n    pass",
        "hints": ["Try a loop and a counter."],
        "sql_tables": [],
        "sample_data": {},
        "test_cases": [],
    }


def _sql_problem() -> dict:
    rows = [
        [1, "Asha", "Engineering"],
        [2, "Bo", "Engineering"],
        [3, "Chen", "Sales"],
    ]
    return {
        "title": "Count employees by department",
        "description": "Return each department and its employee count.",
        "examples": [
            {
                "input": "employees table",
                "output": "Engineering | 2; Sales | 1",
            }
        ],
        "constraints": ["Return one row per department."],
        "starter_code": "-- Write a read-only SELECT query.",
        "hints": ["GROUP BY collects rows with the same department."],
        "sql_tables": [
            {
                "name": "employees",
                "columns": [
                    {"name": "id", "type": "INTEGER"},
                    {"name": "name", "type": "TEXT"},
                    {"name": "department", "type": "TEXT"},
                ],
            }
        ],
        "sample_data": {"employees": rows},
        "test_cases": [
            {
                "name": "standard departments",
                "data": {"employees": rows},
                "expected_output": [["Engineering", 2], ["Sales", 1]],
            },
            {
                "name": "empty table",
                "data": {"employees": []},
                "expected_output": [],
            },
        ],
    }


def _coding_review(score: float = 80) -> dict:
    return {
        "correctness": 18,
        "logic": 17,
        "readability": 16,
        "efficiency": 15,
        "edge_cases": 14,
        "score": score,
        "feedback": "The solution has a clear approach.",
        "mistakes": "Consider empty input.",
        "optimized_solution": "def count_positive(values):\n    return sum(v > 0 for v in values)",
        "suggestions": ["Check empty input explicitly."],
        "execution_results": None,
    }


class CodingPracticeTests(unittest.TestCase):
    def test_generated_sql_problem_is_validated_and_contains_private_test_cases(self) -> None:
        expected = _sql_problem()
        prompts = []

        class FakeModel:
            def invoke(self, prompt: str) -> object:
                prompts.append(prompt)
                return type("Response", (), {"content": json.dumps(expected)})()

        fake_model = FakeModel()
        with patch("coding_practice.ChatGoogleGenerativeAI", return_value=fake_model):
            problem = generate_coding_problem(
                "test-key", "SQL", "Medium", "SQL Queries"
            )
        self.assertEqual(len(problem["test_cases"]), 2)
        self.assertIn("read-only SELECT", prompts[0])
        self.assertEqual(problem["sql_tables"][0]["name"], "employees")

    def test_non_sql_problem_generation_clears_sql_only_fields(self) -> None:
        payload = _python_problem()
        payload["sql_tables"] = [{"untrusted": "ignored"}]
        normalized = validate_coding_problem(
            payload, "Python", "Easy", "Arrays"
        )
        self.assertEqual(normalized["sql_tables"], [])
        self.assertEqual(normalized["test_cases"], [])

    def test_sql_runner_passes_and_reports_each_in_memory_test_case(self) -> None:
        problem = validate_coding_problem(
            _sql_problem(), "SQL", "Easy", "SQL Queries"
        )
        result = run_sql_solution(
            problem,
            "SELECT department, COUNT(*) FROM employees "
            "GROUP BY department ORDER BY department;",
        )
        if not sql_execution_available():
            self.assertFalse(result["executed"])
            self.assertIn("resource limits", result["error"])
            return
        self.assertTrue(result["executed"], result.get("error"))
        self.assertEqual(result["passed_count"], 2)
        self.assertEqual(result["total_count"], 2)
        self.assertEqual(
            result["test_cases"][0]["actual_output"],
            [["Engineering", 2], ["Sales", 1]],
        )

    def test_sql_runner_rejects_writes_multiple_statements_and_unsafe_functions(self) -> None:
        with self.assertRaisesRegex(UnsafeQueryError, "SELECT queries"):
            _prepare_query("DELETE FROM employees")
        with self.assertRaisesRegex(UnsafeQueryError, "one SQL statement"):
            _prepare_query("SELECT * FROM employees; DROP TABLE employees")
        if not sql_execution_available():
            self.skipTest("SQLite query execution is disabled without resource-limit support.")
        problem = validate_coding_problem(_sql_problem(), "SQL", "Easy", "SQL Queries")
        extension_result = run_sql_solution(problem, "SELECT load_extension('not-available')")
        self.assertTrue(extension_result["executed"])
        self.assertEqual(extension_result["passed_count"], 0)
        self.assertTrue(extension_result["test_cases"][0]["error"])

    def test_sql_runner_limits_recursive_queries(self) -> None:
        if not sql_execution_available():
            self.skipTest("SQLite query execution is disabled without resource-limit support.")
        problem = validate_coding_problem(
            _sql_problem(), "SQL", "Easy", "SQL Queries"
        )
        result = run_sql_solution(
            problem,
            "WITH RECURSIVE valueset(n) AS (SELECT 1 UNION ALL "
            "SELECT n + 1 FROM valueset) SELECT max(n) FROM valueset",
        )
        self.assertTrue(result["executed"])
        self.assertEqual(result["passed_count"], 0)
        self.assertTrue(result["test_cases"][0]["error"])

    def test_code_review_scores_solution_without_claiming_unavailable_execution(self) -> None:
        evaluation = {
            "correctness": 18,
            "logic": 17,
            "readability": 16,
            "efficiency": 15,
            "edge_cases": 14,
            "feedback": "The approach is clear.",
            "mistakes": "Consider empty input.",
            "optimized_solution": "def count_positive(values):\n    return sum(v > 0 for v in values)",
            "suggestions": ["Check empty input explicitly."],
        }
        prompts = []

        class FakeModel:
            def invoke(self, prompt: str) -> object:
                prompts.append(prompt)
                return type("Response", (), {"content": json.dumps(evaluation)})()

        with patch("coding_practice.ChatGoogleGenerativeAI", return_value=FakeModel()):
            result = evaluate_coding_solution(
                "test-key", _python_problem(), "Python", "def count_positive(v): return 0"
            )
        self.assertEqual(result["score"], 80)
        self.assertIsNone(result["execution_results"])
        self.assertIn("No code was executed", prompts[0])

    def test_coding_attempts_persist_with_idempotency_and_incrementing_attempt_numbers(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            database = Path(temporary_directory) / "history.sqlite3"
            initialize_learning_storage(database)
            problem = _python_problem()
            review = _coding_review()

            first = save_coding_attempt(
                "submission-1", "challenge-1", problem, "Python", "Easy",
                "Arrays", "def count_positive(values): return 1", review,
                "attempted", database,
            )
            duplicate = save_coding_attempt(
                "submission-1", "challenge-1", problem, "Python", "Easy",
                "Arrays", "def count_positive(values): return 1", review,
                "attempted", database,
            )
            with self.assertRaisesRegex(ValueError, "different coding attempt"):
                save_coding_attempt(
                    "submission-1", "challenge-1", problem, "Python", "Easy",
                    "Arrays", "def count_positive(values): return 0", review,
                    "attempted", database,
                )
            second = save_coding_attempt(
                "submission-2", "challenge-1", problem, "Python", "Easy",
                "Arrays", "def count_positive(values): return 0",
                _coding_review(60), "attempted", database,
            )

            initialize_learning_storage(database)
            attempts = list_coding_attempts(database)

        self.assertEqual(first["attempt_id"], duplicate["attempt_id"])
        self.assertEqual(first["attempt_number"], 1)
        self.assertEqual(second["attempt_number"], 2)
        self.assertEqual(len(attempts), 2)
        self.assertEqual([attempt["attempt_number"] for attempt in attempts], [2, 1])
        self.assertEqual(attempts[0]["submitted_code"], "def count_positive(values): return 0")
        self.assertEqual(attempts[0]["evaluation"]["score"], 60)
        self.assertEqual(attempts[0]["status"], "attempted")
        self.assertTrue(attempts[0]["created_at"])

    def test_solved_status_requires_all_execution_tests_to_pass(self) -> None:
        self.assertEqual(
            _solution_status(
                {"executed": True, "passed_count": 2, "total_count": 2}
            ),
            "solved",
        )
        self.assertEqual(
            _solution_status(
                {"executed": True, "passed_count": 1, "total_count": 2}
            ),
            "attempted",
        )
        self.assertEqual(
            _solution_status(
                {"executed": False, "passed_count": 0, "total_count": 2}
            ),
            "attempted",
        )

    def test_app_saves_and_reloads_coding_attempt_history(self) -> None:
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        problem = _python_problem()
        problem["challenge_id"] = "coding-history-test"
        with tempfile.TemporaryDirectory() as temporary_directory:
            database = Path(temporary_directory) / "history.sqlite3"
            with (
                patch("history_store.HISTORY_DB_PATH", database),
                patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}),
                patch("coding_pages.generate_coding_problem", return_value=problem),
                patch("coding_pages.evaluate_coding_solution", return_value=_coding_review()),
            ):
                app = AppTest.from_file(str(app_path), default_timeout=30).run()
                app.radio[0].set_value("AI Coding Practice").run()
                next(
                    button for button in app.button
                    if button.label == "Generate new problem"
                ).click().run()
                next(item for item in app.text_area if item.label == "Your code").set_value(
                    "def count_positive(values): return 1"
                ).run()
                next(
                    button for button in app.button
                    if button.label == "Submit Solution"
                ).click().run()

                saved = list_coding_attempts(database)
                self.assertEqual(len(saved), 1)
                self.assertEqual(saved[0]["submitted_code"], "def count_positive(values): return 1")
                self.assertTrue(
                    any("saved to history" in str(item.value).lower() for item in app.success)
                )

                restarted_app = AppTest.from_file(
                    str(app_path), default_timeout=30
                ).run()
                restarted_app.radio[0].set_value("AI Coding Practice").run()
                self.assertTrue(
                    any(
                        "Count positive values" in item.label
                        for item in restarted_app.expander
                    )
                )
                self.assertTrue(
                    any(
                        "def count_positive(values): return 1" in item.value
                        for item in restarted_app.code
                    )
                )
                self.assertFalse(restarted_app.exception)

    def test_database_errors_show_visible_coding_history_message(self) -> None:
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        with tempfile.TemporaryDirectory() as temporary_directory:
            database = Path(temporary_directory) / "history.sqlite3"
            with (
                patch("history_store.HISTORY_DB_PATH", database),
                patch(
                    "coding_pages.list_coding_attempts",
                    side_effect=sqlite3.OperationalError("database is unavailable"),
                ),
            ):
                app = AppTest.from_file(str(app_path), default_timeout=30).run()
                app.radio[0].set_value("AI Coding Practice").run()
                self.assertTrue(
                    any(
                        "could not load coding attempt history" in str(item.value).lower()
                        for item in app.error
                    )
                )
                self.assertFalse(app.exception)

    def test_quota_errors_use_shared_gemini_error_handling(self) -> None:
        from google.api_core.exceptions import ResourceExhausted

        class FakeModel:
            def invoke(self, prompt: str) -> object:
                raise ResourceExhausted("quota")

        with (
            patch("coding_practice.ChatGoogleGenerativeAI", return_value=FakeModel()),
            self.assertRaises(RuntimeError) as raised,
        ):
            generate_coding_problem("test-key", "Python", "Easy", "Arrays")
        self.assertIn("usage limit", str(raised.exception))

    def test_editor_draft_survives_sidebar_navigation_and_python_is_not_executed(self) -> None:
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        problem = _python_problem()
        problem["challenge_id"] = "coding-test-id"
        with (
            patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}),
            patch("coding_pages.generate_coding_problem", return_value=problem),
            patch("coding_pages.run_sql_solution") as sql_runner,
        ):
            app = AppTest.from_file(str(app_path), default_timeout=30).run()
            app.radio[0].set_value("AI Coding Practice").run()
            app.selectbox[0].set_value("Python")
            next(
                button
                for button in app.button
                if button.label == "Generate new problem"
            ).click().run()
            editor = next(item for item in app.text_area if item.label == "Your code")
            editor.set_value("def count_positive(values):\n    return 3").run()
            app.radio[0].set_value("AI Chat Tutor").run()
            app.radio[0].set_value("AI Coding Practice").run()
            restored = next(item for item in app.text_area if item.label == "Your code")
            self.assertIn("return 3", restored.value)
            next(button for button in app.button if button.label == "Run Code").click().run()
            self.assertTrue(
                any(
                    "code was not executed" in str(item.value).lower()
                    for item in app.info
                )
            )
            self.assertFalse(sql_runner.called)
            self.assertFalse(app.exception)


if __name__ == "__main__":
    unittest.main()
