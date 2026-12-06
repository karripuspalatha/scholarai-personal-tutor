"""Streamlit page for AI coding problems and safe code review."""

import sqlite3
import uuid
from typing import Any

import streamlit as st

from coding_practice import (
    CODING_CATEGORIES,
    CODING_DIFFICULTIES,
    CODING_LANGUAGES,
    CodingProblemError,
    evaluate_coding_solution,
    generate_coding_problem,
    run_sql_solution,
    sql_execution_available,
)
from gemini_errors import as_gemini_request_error
from learning_store import list_coding_attempts, save_coding_attempt


_CATEGORY_OPTIONS = {
    "SQL": ("SQL Queries",),
    "Python": tuple(item for item in CODING_CATEGORIES if item != "SQL Queries"),
    "Java": tuple(item for item in CODING_CATEGORIES if item != "SQL Queries"),
    "JavaScript": tuple(item for item in CODING_CATEGORIES if item != "SQL Queries"),
}


def _show_error(prefix: str, error: BaseException) -> None:
    mapped_error = as_gemini_request_error(error)
    if mapped_error is None:
        st.error(f"{prefix}: {error}")
        return
    st.error(str(mapped_error))
    if mapped_error.retry_information:
        st.caption(mapped_error.retry_information)


def _save_draft(challenge_id: str) -> None:
    editor_key = f"coding_editor_{challenge_id}"
    st.session_state.setdefault("coding_drafts", {})[challenge_id] = (
        st.session_state.get(editor_key, "")
    )


def _reset_draft(challenge_id: str, starter_code: str) -> None:
    st.session_state.setdefault("coding_drafts", {})[challenge_id] = starter_code
    st.session_state[f"coding_editor_{challenge_id}"] = starter_code
    st.session_state[f"coding_review_{challenge_id}"] = None
    st.session_state[f"coding_run_{challenge_id}"] = None
    st.session_state[f"coding_hint_index_{challenge_id}"] = 0


def _render_problem(problem: dict[str, Any]) -> None:
    st.subheader(problem["title"])
    st.write(problem["description"])
    for index, example in enumerate(problem["examples"], start=1):
        with st.expander(f"Example {index}", expanded=index == 1):
            st.markdown("**Input**")
            st.code(example["input"])
            st.markdown("**Output**")
            st.code(example["output"])
            if example.get("explanation"):
                st.write(example["explanation"])
    st.markdown("**Constraints**")
    for constraint in problem["constraints"]:
        st.write(f"- {constraint}")
    if problem["sql_tables"]:
        st.markdown("**SQL sample tables**")
        for table in problem["sql_tables"]:
            with st.expander(f"Table: {table['name']}", expanded=True):
                st.write(
                    ", ".join(
                        f"{column['name']} ({column['type']})"
                        for column in table["columns"]
                    )
                )
                st.dataframe(
                    [
                        dict(zip(
                            [column["name"] for column in table["columns"]],
                            row,
                        ))
                        for row in problem["sample_data"][table["name"]]
                    ],
                    hide_index=True,
                    use_container_width=True,
                )


def _render_run_results(results: dict[str, Any]) -> None:
    if not results.get("executed"):
        st.warning(
            "The isolated runner did not execute this solution: "
            + str(results.get("error", "no result was accepted"))
        )
        return
    st.markdown(
        f"**Passed {results['passed_count']} of {results['total_count']} SQL test cases.**"
    )
    for case in results["test_cases"]:
        icon = "✅" if case["passed"] else "❌"
        with st.expander(f"{icon} {case['name']}"):
            if case.get("error"):
                st.error(case["error"])
            else:
                st.markdown("**Your query output**")
                st.json(case["actual_output"])


def _render_review(
    review: dict[str, Any], language: str, execution_results: dict[str, Any] | None
) -> None:
    if language == "SQL" and execution_results is not None:
        _render_run_results(execution_results)
    elif execution_results is None or not execution_results.get("executed"):
        st.info(
            f"No {language} code was executed. This is an AI code review only; "
            "it does not report test execution as successful."
        )
    st.markdown(f"### Code review · {review['score']:.0f} / 100")
    dimensions = (
        ("Correctness", "correctness"),
        ("Logic", "logic"),
        ("Readability", "readability"),
        ("Efficiency", "efficiency"),
        ("Edge cases", "edge_cases"),
    )
    columns = st.columns(len(dimensions))
    for column, (label, key) in zip(columns, dimensions):
        column.metric(label, f"{review[key]:.0f}/20")
    st.markdown("**Feedback**")
    st.write(review["feedback"])
    st.markdown("**Mistakes to address**")
    st.write(review["mistakes"])
    st.markdown("**Suggested optimized solution**")
    st.code(review["optimized_solution"], language=language.lower())
    st.markdown("**Suggestions**")
    for suggestion in review["suggestions"]:
        st.write(f"- {suggestion}")


def _render_coding_history() -> None:
    st.subheader("Previous coding attempts")
    try:
        attempts = list_coding_attempts()
    except (OSError, RuntimeError, sqlite3.Error, ValueError) as exc:
        st.error(f"Could not load coding attempt history: {exc}")
        return
    if not attempts:
        st.info("No coding attempts have been saved yet.")
        return

    for attempt in attempts:
        status = "Solved" if attempt["status"] == "solved" else "Attempted"
        label = (
            f"{attempt['problem_title']} · Attempt {attempt['attempt_number']} · "
            f"{attempt['score']:.0f}/100 · {status} · {attempt['created_at']}"
        )
        with st.expander(label):
            st.caption(
                f"{attempt['language']} · {attempt['difficulty']} · "
                f"{attempt['category']}"
            )
            st.write(attempt["problem_description"])
            st.markdown("**Submitted code**")
            st.code(attempt["submitted_code"], language=attempt["language"].lower())
            evaluation = attempt["evaluation"]
            st.markdown("**Feedback**")
            st.write(attempt["feedback"])
            st.markdown("**Mistakes to address**")
            st.write(evaluation.get("mistakes", "No specific mistakes recorded."))
            optimized_solution = evaluation.get("optimized_solution")
            if optimized_solution:
                st.markdown("**Suggested optimized solution**")
                st.code(optimized_solution, language=attempt["language"].lower())
            suggestions = evaluation.get("suggestions", [])
            if suggestions:
                st.markdown("**Suggestions**")
                for suggestion in suggestions:
                    st.write(f"- {suggestion}")


def _solution_status(execution_results: dict[str, Any] | None) -> str:
    if (
        execution_results
        and execution_results.get("executed") is True
        and execution_results.get("total_count", 0) > 0
        and execution_results.get("passed_count")
        == execution_results.get("total_count")
    ):
        return "solved"
    return "attempted"


def render_ai_coding_practice(api_key: str) -> None:
    st.markdown('<p class="eyebrow">PRACTICE BY BUILDING</p>', unsafe_allow_html=True)
    st.title("AI Coding Practice")
    st.caption(
        "Work through AI-generated problems, reveal hints progressively, and get "
        "clear feedback on your solution."
    )
    language = st.selectbox("Programming language", CODING_LANGUAGES, key="coding_language")
    categories = _CATEGORY_OPTIONS[language]
    if st.session_state.get("coding_category") not in categories:
        st.session_state["coding_category"] = categories[0]
    first_row = st.columns(2)
    difficulty = first_row[0].selectbox(
        "Difficulty", CODING_DIFFICULTIES, key="coding_difficulty"
    )
    category = first_row[1].selectbox(
        "Category", categories, key="coding_category"
    )
    if st.button(
        "Generate new problem",
        type="primary",
        disabled=not api_key,
        key="coding_generate_problem",
    ):
        try:
            with st.spinner("Creating a coding challenge…"):
                problem = generate_coding_problem(
                    api_key, language, difficulty, category
                )
            problem["challenge_id"] = str(uuid.uuid4())
            st.session_state["coding_practice_problem"] = problem
            st.session_state["coding_practice_config"] = {
                "language": language,
                "difficulty": difficulty,
                "category": category,
            }
            st.session_state.setdefault("coding_drafts", {})[
                problem["challenge_id"]
            ] = problem["starter_code"]
            st.session_state[f"coding_hint_index_{problem['challenge_id']}"] = 0
            st.session_state[f"coding_review_{problem['challenge_id']}"] = None
            st.session_state[f"coding_run_{problem['challenge_id']}"] = None
        except Exception as exc:
            _show_error("Could not generate a coding problem", exc)
    elif not api_key:
        st.warning(
            "Add your Gemini API key to `.env` as `GEMINI_API_KEY=...` to create "
            "problems and request AI code reviews."
        )

    problem = st.session_state.get("coding_practice_problem")
    config = st.session_state.get("coding_practice_config")
    if not problem or not config:
        st.info("Choose a language, difficulty, and category to generate your first problem.")
        _render_coding_history()
        return

    language = config["language"]
    _render_problem(problem)
    if language == "SQL":
        if sql_execution_available():
            st.info(
                "SQL queries run in a separate, time-limited process against an "
                "in-memory SQLite database. Only read-only SELECT queries are allowed."
            )
        else:
            st.warning(
                "SQL execution is unavailable on this Python/SQLite runtime because "
                "per-query resource limits are missing. No SQL code will be executed; "
                "Submit Solution still provides AI code review."
            )
    else:
        st.info(
            f"Secure isolated execution for {language} is not configured in this "
            "deployment. Run Code will not execute your code; use Submit Solution "
            "for an AI review."
        )
    st.caption(
        "The editor is plain text in this Streamlit deployment; syntax highlighting "
        "is not available."
    )

    challenge_id = problem["challenge_id"]
    editor_key = f"coding_editor_{challenge_id}"
    drafts = st.session_state.setdefault("coding_drafts", {})
    if editor_key not in st.session_state:
        st.session_state[editor_key] = drafts.get(
            challenge_id, problem["starter_code"]
        )
    st.text_area(
        "Your code",
        key=editor_key,
        height=320,
        max_chars=20_000,
        on_change=_save_draft,
        args=(challenge_id,),
    )
    st.markdown(
        "<style>textarea[aria-label='Your code'] {"
        "font-family: Consolas, 'Cascadia Code', monospace !important;"
        "}</style>",
        unsafe_allow_html=True,
    )
    controls = st.columns(4)
    run_clicked = controls[0].button(
        "Run Code", key=f"coding_run_button_{challenge_id}"
    )
    submit_clicked = controls[1].button(
        "Submit Solution",
        type="primary",
        key=f"coding_submit_{challenge_id}",
        disabled=not api_key,
    )
    controls[2].button(
        "Reset Code",
        key=f"coding_reset_{challenge_id}",
        on_click=_reset_draft,
        args=(challenge_id, problem["starter_code"]),
    )
    hint_clicked = controls[3].button(
        "Show Hint", key=f"coding_hint_{challenge_id}"
    )

    if hint_clicked:
        hint_key = f"coding_hint_index_{challenge_id}"
        next_hint = min(
            st.session_state.get(hint_key, 0) + 1,
            len(problem["hints"]),
        )
        st.session_state[hint_key] = next_hint
    hint_index = st.session_state.get(f"coding_hint_index_{challenge_id}", 0)
    if hint_index:
        with st.container(border=True):
            st.markdown("**Hints**")
            for hint in problem["hints"][:hint_index]:
                st.write(f"- {hint}")
            if hint_index >= len(problem["hints"]):
                st.caption("You have revealed all available hints.")

    if run_clicked:
        if language != "SQL":
            st.session_state[f"coding_run_{challenge_id}"] = {
                "executed": False,
                "error": (
                    f"Secure isolated execution for {language} is unavailable; "
                    "the code was not executed."
                ),
            }
        else:
            st.session_state[f"coding_run_{challenge_id}"] = run_sql_solution(
                problem, st.session_state.get(editor_key, "")
            )
    run_results = st.session_state.get(f"coding_run_{challenge_id}")
    if run_results is not None:
        with st.container(border=True):
            st.subheader("Execution status")
            if language == "SQL":
                _render_run_results(run_results)
            else:
                st.info(run_results["error"])

    if submit_clicked:
        code = st.session_state.get(editor_key, "")
        submission_key = f"coding_submission_id_{challenge_id}"
        submission_id = st.session_state.setdefault(
            submission_key, str(uuid.uuid4())
        )
        execution_results = (
            run_sql_solution(problem, code) if language == "SQL" else None
        )
        try:
            with st.spinner("Reviewing your solution…"):
                review = evaluate_coding_solution(
                    api_key,
                    problem,
                    language,
                    code,
                    execution_results,
                )
            st.session_state[f"coding_review_{challenge_id}"] = review
            st.session_state[f"coding_run_{challenge_id}"] = execution_results
        except Exception as exc:
            _show_error("Could not review your solution", exc)
        else:
            try:
                saved_attempt = save_coding_attempt(
                    submission_id,
                    challenge_id,
                    problem,
                    language,
                    config["difficulty"],
                    config["category"],
                    code,
                    review,
                    _solution_status(execution_results),
                )
            except (OSError, RuntimeError, sqlite3.Error, ValueError) as exc:
                st.error(
                    "Your review is ready, but the coding attempt could not be "
                    f"saved: {exc}"
                )
            else:
                st.session_state.pop(submission_key, None)
                st.success(
                    f"Attempt {saved_attempt['attempt_number']} saved to history."
                )

    review = st.session_state.get(f"coding_review_{challenge_id}")
    if review is not None:
        with st.container(border=True):
            _render_review(
                review,
                language,
                st.session_state.get(f"coding_run_{challenge_id}"),
            )
    _render_coding_history()
