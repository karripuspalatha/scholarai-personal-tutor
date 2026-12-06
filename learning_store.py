"""SQLite persistence for flashcards, study plans, and learning activity."""

import json
import sqlite3
import uuid
from collections import Counter
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import history_store
from history_store import initialize_history_storage

FLASHCARD_DIFFICULTIES = {"Easy", "Medium", "Hard"}
FLASHCARD_STATUSES = {"new", "known", "practice"}
STUDY_TASK_TYPES = {"Study", "Revision", "Practice Quiz"}
SUPPORTED_LANGUAGES = {
    "Simple English",
    "Telugu",
    "Telugu + English (Tanglish)",
}


def _database_path(path: Path | None = None) -> Path:
    return path or history_store.HISTORY_DB_PATH


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def initialize_learning_storage(path: Path | None = None) -> None:
    database = _database_path(path)
    initialize_history_storage(database)
    with sqlite3.connect(database) as connection:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS flashcard_sets (
                set_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                source_name TEXT NOT NULL,
                document_id TEXT NOT NULL,
                difficulty TEXT NOT NULL,
                language TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS flashcards (
                card_id TEXT PRIMARY KEY,
                set_id TEXT NOT NULL,
                ordinal INTEGER NOT NULL,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                topic TEXT NOT NULL,
                source_name TEXT NOT NULL,
                page INTEGER,
                status TEXT NOT NULL DEFAULT 'new',
                UNIQUE(set_id, ordinal),
                FOREIGN KEY (set_id) REFERENCES flashcard_sets(set_id)
                    ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS flashcard_reviews (
                review_id INTEGER PRIMARY KEY AUTOINCREMENT,
                card_id TEXT NOT NULL,
                status TEXT NOT NULL,
                reviewed_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS interview_sessions (
                session_id TEXT PRIMARY KEY,
                domain TEXT NOT NULL,
                difficulty TEXT NOT NULL,
                question_count INTEGER NOT NULL,
                interview_type TEXT NOT NULL,
                document_ids TEXT NOT NULL,
                started_at TEXT NOT NULL,
                completed_at TEXT NOT NULL,
                total_score REAL NOT NULL,
                average_score REAL NOT NULL,
                results TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS coding_attempts (
                attempt_id TEXT PRIMARY KEY,
                submission_id TEXT NOT NULL UNIQUE,
                challenge_id TEXT NOT NULL,
                attempt_number INTEGER NOT NULL,
                problem_title TEXT NOT NULL,
                problem_description TEXT NOT NULL,
                language TEXT NOT NULL,
                difficulty TEXT NOT NULL,
                category TEXT NOT NULL,
                submitted_code TEXT NOT NULL,
                score REAL NOT NULL,
                feedback TEXT NOT NULL,
                evaluation TEXT NOT NULL,
                status TEXT NOT NULL CHECK(status IN ('attempted', 'solved')),
                created_at TEXT NOT NULL,
                UNIQUE(challenge_id, attempt_number)
            );
            CREATE TABLE IF NOT EXISTS study_plans (
                plan_id TEXT PRIMARY KEY,
                goal TEXT NOT NULL,
                target_date TEXT NOT NULL,
                daily_hours REAL NOT NULL,
                topics TEXT NOT NULL,
                document_ids TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS study_plan_tasks (
                task_id TEXT PRIMARY KEY,
                plan_id TEXT NOT NULL,
                scheduled_date TEXT NOT NULL,
                start_time TEXT NOT NULL,
                duration_minutes INTEGER NOT NULL,
                task_type TEXT NOT NULL,
                topic TEXT NOT NULL,
                description TEXT NOT NULL,
                source_name TEXT,
                source_document_id TEXT,
                source_pages TEXT,
                completed INTEGER NOT NULL DEFAULT 0,
                FOREIGN KEY (plan_id) REFERENCES study_plans(plan_id)
                    ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS study_task_events (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                task_id TEXT NOT NULL,
                plan_id TEXT NOT NULL,
                event_type TEXT NOT NULL,
                occurred_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_flashcard_sets_created
                ON flashcard_sets(created_at);
            CREATE INDEX IF NOT EXISTS idx_flashcard_reviews_date
                ON flashcard_reviews(reviewed_at);
            CREATE INDEX IF NOT EXISTS idx_interview_sessions_completed
                ON interview_sessions(completed_at);
            CREATE INDEX IF NOT EXISTS idx_coding_attempts_created
                ON coding_attempts(created_at);
            CREATE INDEX IF NOT EXISTS idx_study_tasks_plan_date
                ON study_plan_tasks(plan_id, scheduled_date, start_time);
            CREATE INDEX IF NOT EXISTS idx_study_task_events_date
                ON study_task_events(occurred_at);
            """
        )
        task_columns = {
                row[1] for row in connection.execute("PRAGMA table_info(study_plan_tasks)")
        }
        for column in ("source_name", "source_document_id", "source_pages"):
                if column not in task_columns:
                    connection.execute(
                        f"ALTER TABLE study_plan_tasks ADD COLUMN {column} TEXT"
                    )


def save_flashcard_set(
    title: str,
    source_name: str,
    document_id: str,
    difficulty: str,
    language: str,
    cards: list[dict[str, Any]],
    path: Path | None = None,
) -> str:
    if difficulty not in FLASHCARD_DIFFICULTIES:
        raise ValueError("Choose Easy, Medium, or Hard difficulty.")
    if language not in SUPPORTED_LANGUAGES:
        raise ValueError("Choose English, Telugu, or Telugu + English (Tanglish).")
    if not title.strip() or not source_name.strip() or not document_id.strip():
        raise ValueError("A flashcard set needs a title and source PDF.")
    if not cards:
        raise ValueError("A flashcard set must contain at least one card.")
    normalized_cards = []
    for ordinal, card in enumerate(cards):
        question = card.get("question")
        answer = card.get("answer")
        page = card.get("page")
        if (
            not isinstance(question, str)
            or not question.strip()
            or not isinstance(answer, str)
            or not answer.strip()
        ):
            raise ValueError(f"Flashcard {ordinal + 1} needs a question and answer.")
        if page is not None and (
            isinstance(page, bool) or not isinstance(page, int) or page < 1
        ):
            raise ValueError(f"Flashcard {ordinal + 1} has an invalid source page.")
        normalized_cards.append(
            (
                str(uuid.uuid4()),
                ordinal,
                question.strip(),
                answer.strip(),
                str(card.get("topic") or "General").strip(),
                str(card.get("source") or source_name).strip(),
                page,
            )
        )
    database = _database_path(path)
    set_id = str(uuid.uuid4())
    timestamp = _now()
    with sqlite3.connect(database) as connection:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute(
            """
            INSERT INTO flashcard_sets
                (set_id, title, source_name, document_id, difficulty, language, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                set_id,
                title.strip() or source_name,
                source_name,
                document_id,
                difficulty,
                language,
                timestamp,
            ),
        )
        connection.executemany(
            """
            INSERT INTO flashcards
                (card_id, set_id, ordinal, question, answer, topic, source_name, page)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    normalized_card[0],
                    set_id,
                    *normalized_card[1:],
                )
                for normalized_card in normalized_cards
            ],
        )
    return set_id


def list_flashcard_sets(path: Path | None = None) -> list[dict[str, Any]]:
    with sqlite3.connect(_database_path(path)) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            """
            SELECT s.*, COUNT(c.card_id) AS card_count,
                   SUM(CASE WHEN c.status = 'known' THEN 1 ELSE 0 END) AS known_count
            FROM flashcard_sets AS s
            LEFT JOIN flashcards AS c ON c.set_id = s.set_id
            GROUP BY s.set_id
            ORDER BY s.created_at DESC
            """
        ).fetchall()
    return [dict(row) for row in rows]


def load_flashcard_set(
    set_id: str, path: Path | None = None
) -> dict[str, Any] | None:
    with sqlite3.connect(_database_path(path)) as connection:
        connection.row_factory = sqlite3.Row
        set_row = connection.execute(
            "SELECT * FROM flashcard_sets WHERE set_id = ?", (set_id,)
        ).fetchone()
        if set_row is None:
            return None
        cards = connection.execute(
            "SELECT * FROM flashcards WHERE set_id = ? ORDER BY ordinal",
            (set_id,),
        ).fetchall()
    result = dict(set_row)
    result["cards"] = [dict(card) for card in cards]
    return result


def save_interview_session(
    session: dict[str, Any], path: Path | None = None
) -> str:
    required = (
        "session_id",
        "domain",
        "difficulty",
        "question_count",
        "interview_type",
        "document_ids",
        "started_at",
        "completed_at",
        "turns",
        "summary",
    )
    if not isinstance(session, dict) or any(key not in session for key in required):
        raise ValueError("A completed interview is missing required session data.")
    session_id = session["session_id"]
    question_count = session["question_count"]
    document_ids = session["document_ids"]
    turns = session["turns"]
    summary = session["summary"]
    if not isinstance(session_id, str) or not session_id.strip():
        raise ValueError("A completed interview needs a session ID.")
    for field in ("domain", "difficulty", "interview_type"):
        if not isinstance(session[field], str) or not session[field].strip():
            raise ValueError(f"A completed interview needs a valid {field.replace('_', ' ')}.")
    if (
        isinstance(question_count, bool)
        or not isinstance(question_count, int)
        or question_count not in {5, 10, 15}
        or not isinstance(turns, list)
        or len(turns) != question_count
    ):
        raise ValueError("Only a complete 5, 10, or 15 question interview can be saved.")
    if not isinstance(document_ids, list) or any(
        not isinstance(item, str) or not item.strip() for item in document_ids
    ):
        raise ValueError("Interview PDF source IDs are invalid.")
    for field in ("started_at", "completed_at"):
        try:
            datetime.fromisoformat(str(session[field]))
        except ValueError as exc:
            raise ValueError(f"Interview {field.replace('_', ' ')} is invalid.") from exc
    for turn_number, turn in enumerate(turns, start=1):
        evaluation = turn.get("evaluation") if isinstance(turn, dict) else None
        score = evaluation.get("score") if isinstance(evaluation, dict) else None
        if (
            not isinstance(turn, dict)
            or not isinstance(turn.get("question"), str)
            or not turn["question"].strip()
            or not isinstance(turn.get("answer"), str)
            or not turn["answer"].strip()
            or isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not 0 <= score <= 10
        ):
            raise ValueError(f"Interview answer {turn_number} is incomplete or invalid.")
    if not isinstance(summary, dict):
        raise ValueError("Interview results are invalid.")
    try:
        total_score = float(summary["total_score"])
        average_score = float(summary["average_score"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Interview scores are missing or invalid.") from exc
    if not 0 <= average_score <= 10 or not 0 <= total_score <= question_count * 10:
        raise ValueError("Interview scores are outside the valid range.")

    database = _database_path(path)
    initialize_learning_storage(database)
    with sqlite3.connect(database) as connection:
        connection.execute(
            """
            INSERT OR IGNORE INTO interview_sessions
                (session_id, domain, difficulty, question_count, interview_type,
                 document_ids, started_at, completed_at, total_score, average_score,
                 results)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                session_id.strip(),
                session["domain"].strip(),
                session["difficulty"].strip(),
                question_count,
                session["interview_type"].strip(),
                json.dumps(document_ids),
                str(session["started_at"]),
                str(session["completed_at"]),
                total_score,
                average_score,
                json.dumps(
                    {"turns": turns, "summary": summary},
                    ensure_ascii=False,
                ),
            ),
        )
    return session_id.strip()


def list_interview_sessions(path: Path | None = None) -> list[dict[str, Any]]:
    database = _database_path(path)
    initialize_learning_storage(database)
    with sqlite3.connect(database) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            """
            SELECT session_id, domain, difficulty, question_count, interview_type,
                   document_ids, started_at, completed_at, total_score, average_score
            FROM interview_sessions
            ORDER BY completed_at DESC, session_id DESC
            """
        ).fetchall()
    sessions = []
    for row in rows:
        session = dict(row)
        try:
            session["document_ids"] = json.loads(session["document_ids"])
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"Interview session {session['session_id']} has invalid source data."
            ) from exc
        if not isinstance(session["document_ids"], list):
            raise RuntimeError(
                f"Interview session {session['session_id']} has invalid source data."
            )
        sessions.append(session)
    return sessions


def load_interview_session(
    session_id: str, path: Path | None = None
) -> dict[str, Any] | None:
    database = _database_path(path)
    initialize_learning_storage(database)
    with sqlite3.connect(database) as connection:
        connection.row_factory = sqlite3.Row
        row = connection.execute(
            "SELECT * FROM interview_sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()
    if row is None:
        return None
    session = dict(row)
    try:
        session["document_ids"] = json.loads(session["document_ids"])
        results = json.loads(session["results"])
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"Interview session {session_id} contains invalid saved results."
        ) from exc
    if (
        not isinstance(session["document_ids"], list)
        or not isinstance(results, dict)
        or not isinstance(results.get("turns"), list)
        or not isinstance(results.get("summary"), dict)
    ):
        raise RuntimeError(f"Interview session {session_id} contains invalid saved results.")
    session["turns"] = results["turns"]
    session["summary"] = results["summary"]
    return session


def _coding_attempt_from_row(row: sqlite3.Row) -> dict[str, Any]:
    attempt = dict(row)
    try:
        evaluation = json.loads(attempt["evaluation"])
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"Coding attempt {attempt['attempt_id']} has invalid saved evaluation data."
        ) from exc
    if not isinstance(evaluation, dict):
        raise RuntimeError(
            f"Coding attempt {attempt['attempt_id']} has invalid saved evaluation data."
        )
    attempt["evaluation"] = evaluation
    return attempt


def save_coding_attempt(
    submission_id: str,
    challenge_id: str,
    problem: dict[str, Any],
    language: str,
    difficulty: str,
    category: str,
    submitted_code: str,
    evaluation: dict[str, Any],
    status: str,
    path: Path | None = None,
) -> dict[str, Any]:
    if not isinstance(submission_id, str) or not submission_id.strip():
        raise ValueError("A coding attempt needs a submission ID.")
    if not isinstance(challenge_id, str) or not challenge_id.strip():
        raise ValueError("A coding attempt needs a challenge ID.")
    if not isinstance(problem, dict):
        raise ValueError("Coding problem details are missing.")
    title = problem.get("title")
    description = problem.get("description")
    if not isinstance(title, str) or not title.strip():
        raise ValueError("A coding attempt needs a problem title.")
    if not isinstance(description, str) or not description.strip():
        raise ValueError("A coding attempt needs a problem description.")
    for label, value in (
        ("language", language),
        ("difficulty", difficulty),
        ("category", category),
    ):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"A coding attempt needs a valid {label}.")
    if not isinstance(submitted_code, str) or not submitted_code.strip():
        raise ValueError("Submit code before saving a coding attempt.")
    if len(submitted_code) > 20_000:
        raise ValueError("Submitted code exceeds the editor's size limit.")
    if not isinstance(evaluation, dict):
        raise ValueError("Coding evaluation data is missing.")
    score = evaluation.get("score")
    feedback = evaluation.get("feedback")
    if (
        isinstance(score, bool)
        or not isinstance(score, (int, float))
        or not 0 <= score <= 100
        or not isinstance(feedback, str)
        or not feedback.strip()
    ):
        raise ValueError("Coding evaluation score or feedback is invalid.")
    if not isinstance(status, str) or status not in {"attempted", "solved"}:
        raise ValueError("Coding attempt status must be attempted or solved.")
    try:
        evaluation_json = json.dumps(
            evaluation, ensure_ascii=False, sort_keys=True
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("Coding evaluation data cannot be saved.") from exc

    values = {
        "submission_id": submission_id.strip(),
        "challenge_id": challenge_id.strip(),
        "problem_title": title.strip(),
        "problem_description": description.strip(),
        "language": language.strip(),
        "difficulty": difficulty.strip(),
        "category": category.strip(),
        "submitted_code": submitted_code,
        "score": float(score),
        "feedback": feedback.strip(),
        "evaluation": evaluation_json,
        "status": status,
    }
    database = _database_path(path)
    initialize_learning_storage(database)
    with sqlite3.connect(database) as connection:
        connection.row_factory = sqlite3.Row
        connection.execute("BEGIN IMMEDIATE")
        existing = connection.execute(
            "SELECT * FROM coding_attempts WHERE submission_id = ?",
            (values["submission_id"],),
        ).fetchone()
        if existing is not None:
            if any(existing[key] != value for key, value in values.items()):
                raise ValueError(
                    "This submission ID already belongs to a different coding attempt."
                )
            return _coding_attempt_from_row(existing)

        attempt_number = connection.execute(
            """
            SELECT COALESCE(MAX(attempt_number), 0) + 1
            FROM coding_attempts WHERE challenge_id = ?
            """,
            (values["challenge_id"],),
        ).fetchone()[0]
        attempt_id = str(uuid.uuid4())
        timestamp = _now()
        connection.execute(
            """
            INSERT INTO coding_attempts (
                attempt_id, submission_id, challenge_id, attempt_number,
                problem_title, problem_description, language, difficulty, category,
                submitted_code, score, feedback, evaluation, status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                attempt_id,
                values["submission_id"],
                values["challenge_id"],
                attempt_number,
                values["problem_title"],
                values["problem_description"],
                values["language"],
                values["difficulty"],
                values["category"],
                values["submitted_code"],
                values["score"],
                values["feedback"],
                values["evaluation"],
                values["status"],
                timestamp,
            ),
        )
        saved = connection.execute(
            "SELECT * FROM coding_attempts WHERE attempt_id = ?", (attempt_id,)
        ).fetchone()
    if saved is None:
        raise RuntimeError("The saved coding attempt could not be reloaded.")
    return _coding_attempt_from_row(saved)


def list_coding_attempts(
    path: Path | None = None, limit: int = 100
) -> list[dict[str, Any]]:
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 500:
        raise ValueError("Coding attempt history limit must be between 1 and 500.")
    database = _database_path(path)
    initialize_learning_storage(database)
    with sqlite3.connect(database) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            """
            SELECT * FROM coding_attempts
            ORDER BY created_at DESC, attempt_id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [_coding_attempt_from_row(row) for row in rows]


def set_flashcard_status(
    card_id: str, status: str, path: Path | None = None
) -> None:
    if status not in FLASHCARD_STATUSES - {"new"}:
        raise ValueError("A reviewed card must be Known or Need Practice.")
    with sqlite3.connect(_database_path(path)) as connection:
        connection.execute("PRAGMA foreign_keys = ON")
        row = connection.execute(
            "SELECT status FROM flashcards WHERE card_id = ?", (card_id,)
        ).fetchone()
        if row is None:
            raise ValueError("This flashcard is no longer available.")
        if row[0] == status:
            return
        cursor = connection.execute(
            "UPDATE flashcards SET status = ? WHERE card_id = ?",
            (status, card_id),
        )
        if cursor.rowcount:
            connection.execute(
                """
                INSERT INTO flashcard_reviews (card_id, status, reviewed_at)
                SELECT card_id, ?, ? FROM flashcards WHERE card_id = ?
                """,
                (status, _now(), card_id),
            )


def save_study_plan(
    goal: str,
    target_date: date,
    daily_hours: float,
    topics: list[str],
    document_ids: list[str],
    tasks: list[dict[str, Any]],
    plan_id: str | None = None,
    path: Path | None = None,
) -> str:
    if not isinstance(goal, str) or not 8 <= len(goal.strip()) <= 500:
        raise ValueError("Describe a learning goal using 8 to 500 characters.")
    if not isinstance(target_date, date) or isinstance(target_date, datetime):
        raise ValueError("Choose a valid target completion date.")
    if target_date <= date.today():
        raise ValueError("Choose a future target completion date.")
    if isinstance(daily_hours, bool) or not 0.5 <= daily_hours <= 12:
        raise ValueError("Choose between 0.5 and 12 available study hours per day.")
    if (
        not topics
        or any(not isinstance(topic, str) or not topic.strip() for topic in topics)
        or not document_ids
        or any(
            not isinstance(document_id, str) or not document_id.strip()
            for document_id in document_ids
        )
        or not tasks
    ):
        raise ValueError("A study plan needs a goal, selected topics, and tasks.")
    for index, task in enumerate(tasks, start=1):
        duration = task.get("duration_minutes")
        if (
            task.get("type") not in STUDY_TASK_TYPES
            or not str(task.get("topic") or "").strip()
            or not str(task.get("description") or "").strip()
            or isinstance(duration, bool)
            or not isinstance(duration, int)
            or not 10 <= duration <= 240
        ):
            raise ValueError(f"Study task {index} is incomplete or invalid.")
        source_name = task.get("source_name")
        source_document_id = task.get("source_document_id")
        source_pages = task.get("source_pages", [])
        if source_name is not None and (
            not isinstance(source_name, str) or not source_name.strip()
        ):
            raise ValueError(f"Study task {index} has an invalid source filename.")
        if source_document_id is not None and (
            not isinstance(source_document_id, str) or not source_document_id.strip()
        ):
            raise ValueError(f"Study task {index} has an invalid source document ID.")
        if not isinstance(source_pages, list) or any(
            type(page) is not int or page < 1 for page in source_pages
        ):
            raise ValueError(f"Study task {index} has invalid source page numbers.")
        try:
            task_date = date.fromisoformat(str(task.get("date", "")))
        except ValueError as exc:
            raise ValueError(f"Study task {index} has an invalid date.") from exc
        if task_date > target_date:
            raise ValueError(f"Study task {index} is after the target date.")
    database = _database_path(path)
    saved_id = plan_id or str(uuid.uuid4())
    timestamp = _now()
    with sqlite3.connect(database) as connection:
        connection.execute("PRAGMA foreign_keys = ON")
        existing = connection.execute(
            "SELECT created_at FROM study_plans WHERE plan_id = ?", (saved_id,)
        ).fetchone()
        created_at = existing[0] if existing else timestamp
        connection.execute(
            """
            INSERT INTO study_plans
                (plan_id, goal, target_date, daily_hours, topics, document_ids,
                 created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(plan_id) DO UPDATE SET
                goal = excluded.goal,
                target_date = excluded.target_date,
                daily_hours = excluded.daily_hours,
                topics = excluded.topics,
                document_ids = excluded.document_ids,
                updated_at = excluded.updated_at
            """,
            (
                saved_id,
                goal.strip(),
                target_date.isoformat(),
                daily_hours,
                json.dumps(topics, ensure_ascii=False),
                json.dumps(document_ids),
                created_at,
                timestamp,
            ),
        )
        connection.execute(
            "DELETE FROM study_plan_tasks WHERE plan_id = ?", (saved_id,)
        )
        connection.executemany(
            """
            INSERT INTO study_plan_tasks
                (task_id, plan_id, scheduled_date, start_time, duration_minutes,
                 task_type, topic, description, source_name, source_document_id,
                 source_pages, completed)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
            """,
            [
                (
                    str(uuid.uuid4()),
                    saved_id,
                    task["date"],
                    task["start_time"],
                    task["duration_minutes"],
                    task["type"],
                    task["topic"],
                    task["description"],
                    task.get("source_name"),
                    task.get("source_document_id"),
                    json.dumps(task.get("source_pages", [])),
                )
                for task in tasks
            ],
        )
    return saved_id


def load_latest_study_plan(path: Path | None = None) -> dict[str, Any] | None:
    with sqlite3.connect(_database_path(path)) as connection:
        connection.row_factory = sqlite3.Row
        plan_row = connection.execute(
            "SELECT * FROM study_plans ORDER BY updated_at DESC LIMIT 1"
        ).fetchone()
        if plan_row is None:
            return None
        tasks = connection.execute(
            """
            SELECT * FROM study_plan_tasks
            WHERE plan_id = ?
            ORDER BY scheduled_date, start_time, task_id
            """,
            (plan_row["plan_id"],),
        ).fetchall()
    result = dict(plan_row)
    result["topics"] = json.loads(result["topics"])
    result["document_ids"] = json.loads(result["document_ids"])
    result["tasks"] = []
    for row in tasks:
        task = dict(row)
        raw_pages = task.get("source_pages")
        if raw_pages:
            try:
                source_pages = json.loads(raw_pages)
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"Study task {task['task_id']} has invalid source page data."
                ) from exc
            if not isinstance(source_pages, list) or any(
                type(page) is not int or page < 1 for page in source_pages
            ):
                raise RuntimeError(
                    f"Study task {task['task_id']} has invalid source page data."
                )
            task["source_pages"] = source_pages
        else:
            task["source_pages"] = []
        result["tasks"].append(task)
    return result


def set_study_task_completed(
    task_id: str, completed: bool, path: Path | None = None
) -> None:
    database = _database_path(path)
    with sqlite3.connect(database) as connection:
        connection.execute("PRAGMA foreign_keys = ON")
        row = connection.execute(
            "SELECT plan_id, completed FROM study_plan_tasks WHERE task_id = ?",
            (task_id,),
        ).fetchone()
        if row is None:
            raise ValueError("This study task is no longer available.")
        is_completed = int(completed)
        if row[1] == is_completed:
            return
        connection.execute(
            "UPDATE study_plan_tasks SET completed = ? WHERE task_id = ?",
            (is_completed, task_id),
        )
        if completed:
            connection.execute(
                """
                INSERT INTO study_task_events
                    (task_id, plan_id, event_type, occurred_at)
                VALUES (?, ?, 'completed', ?)
                """,
                (task_id, row[0], _now()),
            )


def get_learning_metrics(
    document_count: int = 0, path: Path | None = None, days: int = 14
) -> dict[str, Any]:
    if days < 1:
        raise ValueError("The activity window must include at least one day.")
    database = _database_path(path)
    with sqlite3.connect(database) as connection:
        connection.row_factory = sqlite3.Row
        chat_row = connection.execute(
            "SELECT COUNT(*) AS count FROM chat_exchanges"
        ).fetchone()
        quiz_row = connection.execute(
            """
            SELECT COUNT(*) AS count, AVG(percentage) AS average
            FROM quiz_attempts
            """
        ).fetchone()
        attempts = connection.execute(
            """
            SELECT timestamp, source, score, total, percentage
            FROM quiz_attempts ORDER BY attempt_id
            """
        ).fetchall()
        card_row = connection.execute(
            """
            SELECT COUNT(DISTINCT CASE WHEN status != 'new' THEN card_id END) AS reviewed,
                   SUM(CASE WHEN status = 'known' THEN 1 ELSE 0 END) AS known
            FROM flashcards
            """
        ).fetchone()
        practice_rows = connection.execute(
            """
            SELECT c.topic, COUNT(*) AS count
            FROM flashcards AS c
            WHERE c.status = 'practice'
            GROUP BY c.topic
            """
        ).fetchall()
        plan_row = connection.execute(
            """
            SELECT p.plan_id, COUNT(t.task_id) AS task_count,
                   SUM(CASE WHEN t.completed = 1 THEN 1 ELSE 0 END) AS completed_count
            FROM study_plans AS p
            LEFT JOIN study_plan_tasks AS t ON t.plan_id = p.plan_id
            GROUP BY p.plan_id
            ORDER BY p.updated_at DESC LIMIT 1
            """
        ).fetchone()
        incorrect_rows = connection.execute(
            "SELECT details FROM quiz_attempts"
        ).fetchall()
        activity_rows = connection.execute(
            """
            SELECT substr(activity_at, 1, 10) AS activity_date, COUNT(*) AS count
            FROM (
                SELECT timestamp AS activity_at FROM chat_exchanges
                UNION ALL
                SELECT timestamp FROM quiz_attempts
                UNION ALL
                SELECT reviewed_at FROM flashcard_reviews
                UNION ALL
                SELECT occurred_at FROM study_task_events
                WHERE event_type = 'completed'
            )
            WHERE substr(activity_at, 1, 10) >= ?
            GROUP BY substr(activity_at, 1, 10)
            """,
            ((date.today() - timedelta(days=days - 1)).isoformat(),),
        ).fetchall()

    weak_topics: Counter[str] = Counter(
        {str(row["topic"]): int(row["count"]) for row in practice_rows}
    )
    for row in incorrect_rows:
        for detail in json.loads(row["details"]):
            if not detail.get("correct"):
                weak_topics[str(detail.get("topic") or "General")] += 1
    activity_by_date = {
        str(row["activity_date"]): int(row["count"]) for row in activity_rows
    }
    today = date.today()
    daily_activity = [
        {
            "date": (today - timedelta(days=days - offset - 1)).isoformat(),
            "activity": activity_by_date.get(
                (today - timedelta(days=days - offset - 1)).isoformat(), 0
            ),
        }
        for offset in range(days)
    ]
    task_count = int(plan_row["task_count"] or 0) if plan_row else 0
    completed_count = int(plan_row["completed_count"] or 0) if plan_row else 0
    average_score = quiz_row["average"] if quiz_row else None
    return {
        "documents": document_count,
        "questions": int(chat_row["count"]),
        "quiz_attempts": int(quiz_row["count"]),
        "average_quiz_score": (
            round(float(average_score), 1) if average_score is not None else None
        ),
        "quiz_history": [dict(row) for row in attempts],
        "flashcards_reviewed": int(card_row["reviewed"] or 0),
        "known_flashcards": int(card_row["known"] or 0),
        "weak_topics": [
            {"topic": topic, "misses": count}
            for topic, count in weak_topics.most_common()
        ],
        "daily_activity": daily_activity,
        "plan_task_count": task_count,
        "completed_plan_tasks": completed_count,
        "plan_completion": (
            round(completed_count / task_count * 100, 1) if task_count else None
        ),
    }
