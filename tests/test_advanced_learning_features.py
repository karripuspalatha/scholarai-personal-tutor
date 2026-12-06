"""Tests for persisted flashcards, study plans, and progress pages."""

import json
import os
import sqlite3
import tempfile
import unittest
from datetime import date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from langchain_core.documents import Document
from streamlit.testing.v1 import AppTest

from flashcard_generator import FlashcardGenerationError, generate_flashcards
from history_store import (
    create_chat_session,
    load_chat_exchanges,
    load_quiz_attempts,
    save_chat_exchange,
    save_quiz_attempt,
)
from learning_store import (
    get_learning_metrics,
    initialize_learning_storage,
    list_flashcard_sets,
    load_flashcard_set,
    load_latest_study_plan,
    save_flashcard_set,
    save_study_plan,
    set_flashcard_status,
    set_study_task_completed,
)
from study_planner import (
    StudyPlanGenerationError,
    extract_topic_options,
    generate_study_plan,
)
from vector_store import VectorStoreManager


class CountingEmbeddings:
    def __init__(self) -> None:
        self.query_calls = 0

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, float(index + 1)] for index in range(len(texts))]

    def embed_query(self, text: str) -> list[float]:
        self.query_calls += 1
        raise AssertionError(f"Local topic extraction embedded a query: {text!r}.")


class FakeManager:
    def __init__(self) -> None:
        self.documents = [
            Document(
                page_content="Chapter 1: SQL basics\nSELECT retrieves rows.",
                metadata={
                    "document_id": "sql-hash",
                    "source": "sql.pdf",
                    "page": 1,
                },
            )
        ]

    def get_manifest(self) -> list[dict]:
        return [{"name": "sql.pdf", "sha256": "sql-hash"}]

    def stored_documents_for_source(self, document_id: str) -> list[Document]:
        return [
            document
            for document in self.documents
            if document.metadata.get("document_id") == document_id
        ]


class AdvancedLearningFeatureTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.database = Path(self.temporary_directory.name) / "history.sqlite3"
        initialize_learning_storage(self.database)

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    @staticmethod
    def _planner_documents() -> list[Document]:
        return [
            Document(
                page_content=(
                    "SQL Aggregate Functions\n"
                    "Definition\n"
                    "Aggregate functions process several rows and return one result.\n"
                    "Employee Table Used for Examples\n"
                    "id name salary\n"
                    "1 Ravi 40000\n"
                    "SUM()\n"
                    "Definition: SUM totals numeric values.\n"
                    "Example:\n"
                    "SUM totals each salary.\n"
                    "Execution Order:\n"
                    "WHERE filters rows before grouping.\n"
                    "GROUP BY creates groups.\n"
                    "HAVING filters groups.\n"
                    "ORDER BY sorts output.\n"
                    "LIMIT restricts output."
                ),
                metadata={
                    "source": "SQL_Aggregate_Functions_Notes.pdf",
                    "document_id": "aggregate-id",
                    "page": 1,
                },
            ),
            Document(
                page_content=(
                    "SQL Clauses\n"
                    "Definition\n"
                    "SQL clauses structure a query.\n"
                    "WHERE Clause\n"
                    "WHERE filters rows by a condition.\n"
                    "ORDER BY Clause\n"
                    "ORDER BY sorts rows by a selected column.\n"
                    "LIMIT Clause\n"
                    "LIMIT restricts the number of returned rows."
                ),
                metadata={
                    "source": "SQL_Clauses_Notes.pdf",
                    "document_id": "clauses-id",
                    "page": 2,
                },
            ),
        ]

    @staticmethod
    def _planner_tasks(
        topics: list[str], target_date: date
    ) -> list[dict[str, object]]:
        today = date.today()
        schedule = [
            (today, "09:00", "Study"),
            (target_date, "09:00", "Revision"),
            (target_date, "10:00", "Practice Quiz"),
        ]
        return [
            {
                "date": scheduled_date.isoformat(),
                "start_time": start_time,
                "duration_minutes": 30,
                "type": task_type,
                "topic": topics[index % len(topics)],
                "description": "Work with the selected PDF material.",
            }
            for index, (scheduled_date, start_time, task_type) in enumerate(schedule)
        ]

    def test_learning_storage_preserves_existing_chat_and_quiz_data(self) -> None:
        session = create_chat_session("Existing chat", path=self.database)
        exchange = {
            "question": "What is SQL?",
            "answer": "A query language.",
            "timestamp": "2026-12-06T09:00+05:30",
        }
        save_chat_exchange(session["session_id"], exchange, self.database)
        attempt = {
            "timestamp": "2026-12-06T09:01+05:30",
            "source": "sql.pdf",
            "document_id": "sql-hash",
            "score": 1,
            "total": 2,
            "percentage": 50,
            "details": [],
        }
        save_quiz_attempt(attempt, self.database)

        initialize_learning_storage(self.database)

        self.assertEqual(
            load_chat_exchanges(session["session_id"], self.database), [exchange]
        )
        self.assertEqual(load_quiz_attempts(self.database)[0]["percentage"], 50)

    def test_legacy_plan_migration_preserves_tasks_and_completion(self) -> None:
        legacy_database = Path(self.temporary_directory.name) / "legacy.sqlite3"
        target = date.today() + timedelta(days=1)
        with sqlite3.connect(legacy_database) as connection:
            connection.executescript(
                """
                CREATE TABLE study_plans (
                    plan_id TEXT PRIMARY KEY,
                    goal TEXT NOT NULL,
                    target_date TEXT NOT NULL,
                    daily_hours REAL NOT NULL,
                    topics TEXT NOT NULL,
                    document_ids TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE study_plan_tasks (
                    task_id TEXT PRIMARY KEY,
                    plan_id TEXT NOT NULL,
                    scheduled_date TEXT NOT NULL,
                    start_time TEXT NOT NULL,
                    duration_minutes INTEGER NOT NULL,
                    task_type TEXT NOT NULL,
                    topic TEXT NOT NULL,
                    description TEXT NOT NULL,
                    completed INTEGER NOT NULL DEFAULT 0
                );
                """
            )
            connection.execute(
                """
                INSERT INTO study_plans
                    (plan_id, goal, target_date, daily_hours, topics, document_ids,
                     created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "legacy-plan",
                    "Learn SQL fundamentals",
                    target.isoformat(),
                    1.0,
                    json.dumps(["SQL basics · sql.pdf"]),
                    json.dumps(["sql-hash"]),
                    "2026-12-01T10:00:00+05:30",
                    "2026-12-01T10:00:00+05:30",
                ),
            )
            connection.executemany(
                """
                INSERT INTO study_plan_tasks
                    (task_id, plan_id, scheduled_date, start_time, duration_minutes,
                     task_type, topic, description, completed)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        "completed-task",
                        "legacy-plan",
                        date.today().isoformat(),
                        "09:00",
                        30,
                        "Study",
                        "SQL basics · sql.pdf",
                        "Review SQL basics.",
                        1,
                    ),
                    (
                        "pending-task",
                        "legacy-plan",
                        target.isoformat(),
                        "09:00",
                        30,
                        "Revision",
                        "SQL basics · sql.pdf",
                        "Revise SQL basics.",
                        0,
                    ),
                ],
            )

        initialize_learning_storage(legacy_database)
        plan = load_latest_study_plan(legacy_database)

        self.assertIsNotNone(plan)
        self.assertEqual(len(plan["tasks"]), 2)
        self.assertEqual(
            {task["task_id"]: task["completed"] for task in plan["tasks"]},
            {"completed-task": 1, "pending-task": 0},
        )
        self.assertEqual(
            [task["source_pages"] for task in plan["tasks"]], [[], []]
        )

    def test_source_citations_round_trip_without_resetting_plan_progress(self) -> None:
        target = date.today() + timedelta(days=1)
        topic = "WHERE Clause · SQL_Clauses_Notes.pdf"
        task = {
            "date": date.today().isoformat(),
            "start_time": "09:00",
            "duration_minutes": 30,
            "type": "Study",
            "topic": topic,
            "description": "Review the selected clause.",
            "source_name": "SQL_Clauses_Notes.pdf",
            "source_document_id": "clauses-id",
            "source_pages": [2, 3],
        }
        plan_id = save_study_plan(
            "Learn SQL clauses",
            target,
            1.0,
            [topic],
            ["clauses-id"],
            [task],
            path=self.database,
        )
        plan = load_latest_study_plan(self.database)
        set_study_task_completed(plan["tasks"][0]["task_id"], True, self.database)

        initialize_learning_storage(self.database)
        reloaded = load_latest_study_plan(self.database)

        self.assertEqual(reloaded["plan_id"], plan_id)
        self.assertTrue(reloaded["tasks"][0]["completed"])
        self.assertEqual(reloaded["tasks"][0]["source_name"], "SQL_Clauses_Notes.pdf")
        self.assertEqual(reloaded["tasks"][0]["source_document_id"], "clauses-id")
        self.assertEqual(reloaded["tasks"][0]["source_pages"], [2, 3])

    def test_flashcard_sets_and_review_status_persist_and_drive_metrics(self) -> None:
        session = create_chat_session("SQL chat", path=self.database)
        save_chat_exchange(
            session["session_id"],
            {
                "question": "What does SELECT do?",
                "answer": "It retrieves data.",
                "timestamp": "2026-12-06T09:00+05:30",
            },
            self.database,
        )
        save_quiz_attempt(
            {
                "timestamp": "2026-12-06T09:01+05:30",
                "source": "sql.pdf",
                "document_id": "sql-hash",
                "score": 1,
                "total": 2,
                "percentage": 50,
                "details": [
                    {
                        "question": "What joins matching rows?",
                        "selected": "UNION",
                        "answer": "JOIN",
                        "correct": False,
                        "explanation": "JOIN combines related rows.",
                        "source": "sql.pdf, page 1",
                        "topic": "SQL joins",
                        "options": ["JOIN", "UNION", "GROUP BY", "ORDER BY"],
                    },
                    {
                        "question": "Which clause filters rows?",
                        "selected": "WHERE",
                        "answer": "WHERE",
                        "correct": True,
                        "explanation": "WHERE filters matching rows.",
                        "source": "sql.pdf, page 2",
                        "topic": "SQL basics",
                        "options": ["WHERE", "SELECT", "FROM", "JOIN"],
                    },
                ],
            },
            self.database,
        )
        set_id = save_flashcard_set(
            "SQL basics",
            "sql.pdf",
            "sql-hash",
            "Easy",
            "Simple English",
            [
                {
                    "question": "What does SELECT do?",
                    "answer": "It retrieves data.",
                    "topic": "SQL basics",
                    "source": "sql.pdf",
                    "page": 1,
                },
                {
                    "question": "What is GROUP BY for?",
                    "answer": "It groups matching rows.",
                    "topic": "SQL grouping",
                    "source": "sql.pdf",
                    "page": 2,
                },
            ],
            self.database,
        )
        cards = load_flashcard_set(set_id, self.database)["cards"]
        set_flashcard_status(cards[0]["card_id"], "known", self.database)
        set_flashcard_status(cards[1]["card_id"], "practice", self.database)
        set_flashcard_status(cards[1]["card_id"], "practice", self.database)

        reloaded = load_flashcard_set(set_id, self.database)
        metrics = get_learning_metrics(document_count=3, path=self.database)

        self.assertEqual([card["status"] for card in reloaded["cards"]], ["known", "practice"])
        self.assertEqual(len(list_flashcard_sets(self.database)), 1)
        self.assertEqual(metrics["documents"], 3)
        self.assertEqual(metrics["questions"], 1)
        self.assertEqual(metrics["quiz_attempts"], 1)
        self.assertEqual(metrics["average_quiz_score"], 50.0)
        self.assertEqual(metrics["flashcards_reviewed"], 2)
        self.assertEqual(metrics["known_flashcards"], 1)
        self.assertEqual(
            {item["topic"] for item in metrics["weak_topics"]},
            {"SQL joins", "SQL grouping"},
        )
        self.assertEqual(len(metrics["daily_activity"]), 14)

    def test_study_plan_and_completed_tasks_persist_across_reload(self) -> None:
        tomorrow = date.today() + timedelta(days=1)
        plan_id = save_study_plan(
            "Learn SQL fundamentals",
            tomorrow,
            1.5,
            ["SQL basics"],
            ["sql-hash"],
            [
                {
                    "date": date.today().isoformat(),
                    "start_time": "09:00",
                    "duration_minutes": 30,
                    "type": "Study",
                    "topic": "SQL basics",
                    "description": "Read the SELECT section.",
                },
                {
                    "date": tomorrow.isoformat(),
                    "start_time": "09:00",
                    "duration_minutes": 30,
                    "type": "Practice Quiz",
                    "topic": "SQL basics",
                    "description": "Practice retrieving rows.",
                },
            ],
            path=self.database,
        )
        saved = load_latest_study_plan(self.database)
        task_id = saved["tasks"][0]["task_id"]
        set_study_task_completed(task_id, True, self.database)
        set_study_task_completed(task_id, True, self.database)

        reloaded = load_latest_study_plan(self.database)
        metrics = get_learning_metrics(path=self.database)

        self.assertEqual(reloaded["plan_id"], plan_id)
        self.assertTrue(reloaded["tasks"][0]["completed"])
        self.assertFalse(reloaded["tasks"][1]["completed"])
        self.assertEqual(metrics["plan_completion"], 50.0)
        self.assertEqual(metrics["completed_plan_tasks"], 1)

    def test_flashcard_generation_uses_selected_language_and_citations(self) -> None:
        document = Document(
            page_content="SELECT retrieves rows from a table.",
            metadata={"source": "sql.pdf", "page": 2},
        )
        response = {
            "cards": [
                {
                    "question": "What does SELECT retrieve?",
                    "answer": "Rows from a table.",
                    "topic": "SELECT",
                    "source": "sql.pdf, page 2",
                }
            ]
        }
        with patch("flashcard_generator.ChatGoogleGenerativeAI") as model:
            model.return_value.invoke.return_value = SimpleNamespace(
                content=json.dumps(response)
            )
            cards = generate_flashcards(
                [document],
                "test-key",
                card_count=1,
                difficulty="Easy",
                language="Telugu + English (Tanglish)",
            )
            prompt = model.return_value.invoke.call_args.args[0]

        self.assertEqual(cards[0]["source"], "sql.pdf")
        self.assertEqual(cards[0]["page"], 2)
        self.assertIn("Tanglish", prompt)
        self.assertIn("sql.pdf, page 2", prompt)

    def test_flashcard_generation_rejects_non_source_citations(self) -> None:
        document = Document(
            page_content="SELECT retrieves rows.",
            metadata={"source": "sql.pdf", "page": 1},
        )
        response = {
            "cards": [
                {
                    "question": "What does SELECT do?",
                    "answer": "It retrieves rows.",
                    "topic": "SELECT",
                    "source": "other.pdf, page 99",
                }
            ]
        }
        with patch("flashcard_generator.ChatGoogleGenerativeAI") as model:
            model.return_value.invoke.return_value = SimpleNamespace(
                content=json.dumps(response)
            )
            with self.assertRaises(FlashcardGenerationError):
                generate_flashcards(
                    [document], "test-key", card_count=1, difficulty="Easy"
                )

    def test_study_plan_generation_validates_daily_schedule(self) -> None:
        today = date.today()
        tomorrow = today + timedelta(days=1)
        topic = "SQL basics · sql.pdf"
        tasks = [
            {
                "date": today.isoformat(),
                "start_time": "09:00",
                "duration_minutes": 30,
                "type": "Study",
                "topic": topic,
                "description": "Review SELECT and FROM.",
            },
            {
                "date": today.isoformat(),
                "start_time": "10:00",
                "duration_minutes": 20,
                "type": "Revision",
                "topic": topic,
                "description": "Recall the SELECT clause.",
            },
            {
                "date": tomorrow.isoformat(),
                "start_time": "09:00",
                "duration_minutes": 30,
                "type": "Practice Quiz",
                "topic": topic,
                "description": "Answer a short SQL quiz.",
            },
        ]
        document = Document(
            page_content="Chapter 1: SQL basics\nSELECT retrieves rows.",
            metadata={"source": "sql.pdf", "page": 1},
        )
        with patch("study_planner.ChatGoogleGenerativeAI") as model:
            model.return_value.invoke.return_value = SimpleNamespace(
                content=json.dumps({"tasks": tasks})
            )
            result = generate_study_plan(
                [document],
                "test-key",
                "Learn SQL fundamentals",
                tomorrow,
                1.0,
                [topic],
            )
            prompt = model.return_value.invoke.call_args.args[0]

        self.assertEqual(len(result), 3)
        self.assertEqual({task["type"] for task in result}, {"Study", "Revision", "Practice Quiz"})
        self.assertIn("every day", prompt)
        self.assertIn("SELECT retrieves rows", prompt)

    def test_planner_topics_keep_source_identity_and_exclude_table_rows(self) -> None:
        topics = extract_topic_options(self._planner_documents())

        self.assertIn("Definition · SQL_Aggregate_Functions_Notes.pdf", topics)
        self.assertIn("SUM() · SQL_Aggregate_Functions_Notes.pdf", topics)
        self.assertIn("WHERE Clause · SQL_Clauses_Notes.pdf", topics)
        self.assertIn("ORDER BY Clause · SQL_Clauses_Notes.pdf", topics)
        self.assertNotIn(
            "1 Ravi 40000 · SQL_Aggregate_Functions_Notes.pdf", topics
        )

    def test_planner_sends_only_selected_aggregate_topic_sections(self) -> None:
        documents = self._planner_documents()
        topics = [
            "Definition · SQL_Aggregate_Functions_Notes.pdf",
            "Main concepts · SQL_Aggregate_Functions_Notes.pdf",
        ]
        tomorrow = date.today() + timedelta(days=1)
        response_tasks = self._planner_tasks(topics, tomorrow)
        with patch("study_planner.ChatGoogleGenerativeAI") as model:
            model.return_value.invoke.return_value = SimpleNamespace(
                content=json.dumps({"tasks": response_tasks})
            )
            result = generate_study_plan(
                documents,
                "test-key",
                "Learn aggregate functions",
                tomorrow,
                1.0,
                topics,
            )
            prompt = model.return_value.invoke.call_args.args[0]

        self.assertIn(
            "Aggregate functions process several rows and return one result.",
            prompt,
        )
        self.assertNotIn("WHERE filters rows by a condition", prompt)
        self.assertNotIn("Execution Order", prompt)
        self.assertNotIn("SUM totals numeric values", prompt)
        self.assertEqual(
            {task["source_name"] for task in result},
            {"SQL_Aggregate_Functions_Notes.pdf"},
        )
        self.assertEqual({task["source_document_id"] for task in result}, {"aggregate-id"})
        self.assertEqual({tuple(task["source_pages"]) for task in result}, {(1,)})

    def test_planner_clause_topics_are_scoped_to_their_pdf_sections(self) -> None:
        documents = self._planner_documents()
        topics = [
            "WHERE Clause · SQL_Clauses_Notes.pdf",
            "ORDER BY Clause · SQL_Clauses_Notes.pdf",
        ]
        tomorrow = date.today() + timedelta(days=1)
        response_tasks = self._planner_tasks(topics, tomorrow)
        with patch("study_planner.ChatGoogleGenerativeAI") as model:
            model.return_value.invoke.return_value = SimpleNamespace(
                content=json.dumps({"tasks": response_tasks})
            )
            result = generate_study_plan(
                documents,
                "test-key",
                "Learn SQL clauses",
                tomorrow,
                1.0,
                topics,
            )
            prompt = model.return_value.invoke.call_args.args[0]

        self.assertIn("WHERE filters rows by a condition.", prompt)
        self.assertIn("ORDER BY sorts rows by a selected column.", prompt)
        self.assertNotIn("Aggregate functions process several rows", prompt)
        self.assertNotIn("LIMIT restricts the number of returned rows.", prompt)
        self.assertTrue(
            all(task["source_name"] == "SQL_Clauses_Notes.pdf" for task in result)
        )
        self.assertTrue(
            all(task["source_document_id"] == "clauses-id" for task in result)
        )
        self.assertEqual({tuple(task["source_pages"]) for task in result}, {(2,)})

    def test_planner_mixed_topics_keep_per_task_pdf_and_page_attribution(self) -> None:
        documents = self._planner_documents()
        topics = [
            "SUM() · SQL_Aggregate_Functions_Notes.pdf",
            "WHERE Clause · SQL_Clauses_Notes.pdf",
        ]
        tomorrow = date.today() + timedelta(days=1)
        response_tasks = self._planner_tasks(topics, tomorrow)
        with patch("study_planner.ChatGoogleGenerativeAI") as model:
            model.return_value.invoke.return_value = SimpleNamespace(
                content=json.dumps({"tasks": response_tasks})
            )
            result = generate_study_plan(
                documents,
                "test-key",
                "Learn selected SQL topics",
                tomorrow,
                1.0,
                topics,
            )
            prompt = model.return_value.invoke.call_args.args[0]

        self.assertIn("SUM totals numeric values.", prompt)
        self.assertIn("WHERE filters rows by a condition.", prompt)
        self.assertNotIn("Execution Order", prompt)
        self.assertNotIn("ORDER BY sorts rows by a selected column.", prompt)
        task_sources = {
            task["topic"]: (
                task["source_name"],
                task["source_document_id"],
                tuple(task["source_pages"]),
            )
            for task in result
        }
        self.assertEqual(
            task_sources,
            {
                topics[0]: ("SQL_Aggregate_Functions_Notes.pdf", "aggregate-id", (1,)),
                topics[1]: ("SQL_Clauses_Notes.pdf", "clauses-id", (2,)),
            },
        )

    def test_study_plan_generation_rejects_overlapping_or_overlong_days(self) -> None:
        today = date.today()
        tomorrow = today + timedelta(days=1)
        topic = "SQL basics · sql.pdf"
        tasks = [
            {
                "date": today.isoformat(),
                "start_time": "09:00",
                "duration_minutes": 40,
                "type": "Study",
                "topic": topic,
                "description": "Study.",
            },
            {
                "date": today.isoformat(),
                "start_time": "09:30",
                "duration_minutes": 30,
                "type": "Revision",
                "topic": topic,
                "description": "Revise.",
            },
            {
                "date": tomorrow.isoformat(),
                "start_time": "09:00",
                "duration_minutes": 30,
                "type": "Practice Quiz",
                "topic": topic,
                "description": "Practice.",
            },
        ]
        document = Document(
            page_content="Chapter 1: SQL basics\nSELECT retrieves rows.",
            metadata={"source": "sql.pdf", "page": 1},
        )
        with patch("study_planner.ChatGoogleGenerativeAI") as model:
            model.return_value.invoke.return_value = SimpleNamespace(
                content=json.dumps({"tasks": tasks})
            )
            with self.assertRaises(StudyPlanGenerationError):
                generate_study_plan(
                    [document],
                    "test-key",
                    "Learn SQL fundamentals",
                    tomorrow,
                    1.0,
                    [topic],
                )

    def test_local_faiss_topic_source_does_not_make_query_embedding_request(self) -> None:
        directory = Path(self.temporary_directory.name) / "faiss"
        embeddings = CountingEmbeddings()
        manager = VectorStoreManager(embeddings, directory)
        manager.add_documents(
            [
                Document(
                    page_content=f"SQL section {index}",
                    metadata={"document_id": "sql-hash", "page": index},
                )
                for index in range(1, 4)
            ]
            + [
                Document(
                    page_content="Unrelated topic",
                    metadata={"document_id": "other-hash", "page": 1},
                )
            ]
        )
        reloaded = VectorStoreManager(embeddings, directory)
        self.assertTrue(reloaded.load())

        documents = reloaded.stored_documents_for_source("sql-hash", limit=2)

        self.assertEqual(len(documents), 2)
        self.assertTrue(
            all(item.metadata["document_id"] == "sql-hash" for item in documents)
        )
        self.assertEqual(embeddings.query_calls, 0)

    def test_all_eleven_navigation_pages_render_without_live_gemini_calls(self) -> None:
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        save_quiz_attempt(
            {
                "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
                "source": "sql.pdf",
                "document_id": "sql-hash",
                "score": 1,
                "total": 2,
                "percentage": 50,
                "details": [
                    {
                        "question": "What joins matching rows?",
                        "selected": "UNION",
                        "answer": "JOIN",
                        "correct": False,
                        "explanation": "JOIN combines related rows.",
                        "source": "sql.pdf, page 1",
                        "topic": "SQL joins",
                        "options": ["JOIN", "UNION", "GROUP BY", "ORDER BY"],
                    },
                    {
                        "question": "Which clause filters rows?",
                        "selected": "WHERE",
                        "answer": "WHERE",
                        "correct": True,
                        "explanation": "WHERE filters matching rows.",
                        "source": "sql.pdf, page 2",
                        "topic": "SQL basics",
                        "options": ["WHERE", "SELECT", "FROM", "JOIN"],
                    },
                ],
            },
            self.database,
        )
        with (
            patch("history_store.HISTORY_DB_PATH", self.database),
            patch.dict(os.environ, {"GEMINI_API_KEY": ""}),
        ):
            app = AppTest.from_file(str(app_path), default_timeout=20).run()
            for page in (
                "Dashboard",
                "Upload Documents",
                "AI Chat Tutor",
                "Quiz Generator",
                "Study Notes",
                "Chat History",
                "AI Flashcards",
                "My Learning Progress",
                "AI Study Planner",
                "AI Mock Interview",
                "AI Coding Practice",
            ):
                app.radio[0].set_value(page).run()
                self.assertFalse(app.exception, f"{page} raised an app error")
            app.radio[0].set_value("My Learning Progress").run()
            self.assertIn(
                "Daily study activity",
                "\n".join(str(item.value) for item in app.subheader),
            )
            self.assertGreaterEqual(len(app.get("vega_lite_chart")), 3)

    def test_flashcard_page_generate_flip_next_and_review_are_functional(self) -> None:
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        cards = [
            {
                "question": f"Question {index}",
                "answer": f"Answer {index}",
                "topic": "SQL basics",
                "source": "sql.pdf",
                "page": index,
            }
            for index in range(1, 4)
        ]
        fake_manager = FakeManager()
        with (
            patch("history_store.HISTORY_DB_PATH", self.database),
            patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}),
            patch("learning_pages.generate_flashcards", return_value=cards) as generation,
            patch(
                "learning_pages.random.shuffle",
                side_effect=lambda values: values.reverse(),
            ),
        ):
            app = AppTest.from_file(str(app_path), default_timeout=20).run()
            app.session_state["vector_manager"] = fake_manager
            app.radio[0].set_value("AI Flashcards").run()
            next(button for button in app.button if button.label == "Generate flashcards").click().run()

            self.assertIn(
                "Question 1",
                "\n".join(
                    [
                        str(item.value)
                        for item in list(app.markdown) + list(app.subheader)
                    ]
                ),
            )
            self.assertEqual(generation.call_args.args[0], fake_manager.documents)
            next(button for button in app.button if button.label == "Flip Card").click().run()
            self.assertIn(
                "Answer 1",
                "\n".join(str(item.value) for item in app.markdown),
            )
            next(button for button in app.button if button.label == "Next Card").click().run()
            self.assertIn(
                "Question 2",
                "\n".join(
                    [
                        str(item.value)
                        for item in list(app.markdown) + list(app.subheader)
                    ]
                ),
            )
            next(button for button in app.button if button.label == "Previous Card").click().run()
            self.assertIn(
                "Question 1",
                "\n".join(
                    [
                        str(item.value)
                        for item in list(app.markdown) + list(app.subheader)
                    ]
                ),
            )
            next(button for button in app.button if button.label == "Shuffle Cards").click().run()
            self.assertIn(
                "Question 3",
                "\n".join(
                    [
                        str(item.value)
                        for item in list(app.markdown) + list(app.subheader)
                    ]
                ),
            )
            next(button for button in app.button if button.label == "Next Card").click().run()
            self.assertIn(
                "Question 2",
                "\n".join(
                    [
                        str(item.value)
                        for item in list(app.markdown) + list(app.subheader)
                    ]
                ),
            )
            next(button for button in app.button if button.label == "Known").click().run()
            next(button for button in app.button if button.label == "Previous Card").click().run()
            next(button for button in app.button if button.label == "Need Practice").click().run()

            saved_set = list_flashcard_sets(self.database)[0]
            saved_cards = load_flashcard_set(saved_set["set_id"], self.database)["cards"]
            self.assertEqual(saved_cards[1]["status"], "known")
            self.assertEqual(saved_cards[2]["status"], "practice")
            self.assertFalse(app.exception)

    def test_study_planner_page_saves_and_reloads_completed_tasks(self) -> None:
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        fake_manager = FakeManager()

        def fake_generate(
            documents: list[Document],
            api_key: str,
            goal: str,
            target_date: date,
            daily_hours: float,
            topics: list[str],
            language: str,
        ) -> list[dict]:
            self.assertTrue(documents)
            self.assertTrue(api_key)
            self.assertGreater(daily_hours, 0)
            self.assertEqual(language, "Simple English")
            return [
                {
                    "date": (date.today() + timedelta(days=offset)).isoformat(),
                    "start_time": "09:00",
                    "duration_minutes": 30,
                    "type": ["Study", "Revision", "Practice Quiz"][offset % 3],
                    "topic": topics[0],
                    "description": f"Work toward: {goal}",
                }
                for offset in range((target_date - date.today()).days + 1)
            ]

        with (
            patch("history_store.HISTORY_DB_PATH", self.database),
            patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}),
            patch("learning_pages.generate_study_plan", side_effect=fake_generate),
        ):
            app = AppTest.from_file(str(app_path), default_timeout=20).run()
            app.session_state["vector_manager"] = fake_manager
            app.radio[0].set_value("AI Study Planner").run()
            material_selector = next(
                item for item in app.multiselect if item.label == "Uploaded PDFs"
            )
            material_selector.set_value([material_selector.options[0]]).run()
            topic_selector = next(
                item for item in app.multiselect if item.label == "Topics from your PDFs"
            )
            topic_selector.set_value([topic_selector.options[0]]).run()
            next(
                item for item in app.text_area if item.label == "Learning goal"
            ).set_value("Learn SQL fundamentals")
            next(
                button
                for button in app.button
                if button.label == "Generate / update study plan"
            ).click().run()

            saved_plan = load_latest_study_plan(self.database)
            self.assertIsNotNone(saved_plan)
            self.assertTrue(saved_plan["tasks"])
            app.checkbox[0].set_value(True).run()

            persisted_plan = load_latest_study_plan(self.database)
            metrics = get_learning_metrics(path=self.database)
            self.assertTrue(persisted_plan["tasks"][0]["completed"])
            self.assertEqual(metrics["completed_plan_tasks"], 1)
            self.assertFalse(app.exception)

    def test_telugu_flashcards_keep_a_text_export_without_a_broken_pdf(self) -> None:
        save_flashcard_set(
            "Telugu cards",
            "sql.pdf",
            "sql-hash",
            "Easy",
            "Telugu",
            [
                {
                    "question": "ప్రశ్న",
                    "answer": "సమాధానం",
                    "topic": "SQL",
                    "source": "sql.pdf",
                    "page": 1,
                }
            ],
            self.database,
        )
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        with (
            patch("history_store.HISTORY_DB_PATH", self.database),
            patch.dict(os.environ, {"GEMINI_API_KEY": ""}),
        ):
            app = AppTest.from_file(str(app_path), default_timeout=20).run()
            app.radio[0].set_value("AI Flashcards").run()

            self.assertTrue(
                any(
                    "Download the TXT file" in str(item.value)
                    for item in app.info
                )
            )
            self.assertFalse(app.exception)


if __name__ == "__main__":
    unittest.main()
