"""Streamlit page for AI mock interviews and saved interview reviews."""

import uuid
from datetime import datetime
from typing import Any

import streamlit as st
from langchain_core.documents import Document

from config import RELEVANCE_THRESHOLD
from gemini_errors import as_gemini_request_error
from interview_engine import (
    INTERVIEW_DIFFICULTIES,
    INTERVIEW_DOMAINS,
    INTERVIEW_TYPES,
    QUESTION_COUNTS,
    InterviewGenerationError,
    build_interview_summary,
    evaluate_interview_answer,
    generate_interview_question,
    source_references,
)
from learning_store import (
    list_interview_sessions,
    load_interview_session,
    save_interview_session,
)
from vector_store import VectorStoreManager


def _heading(eyebrow: str, title: str, description: str) -> None:
    st.markdown(f'<p class="eyebrow">{eyebrow}</p>', unsafe_allow_html=True)
    st.title(title)
    st.caption(description)


def _show_error(prefix: str, error: BaseException) -> None:
    mapped_error = as_gemini_request_error(error)
    if mapped_error is None:
        st.error(f"{prefix}: {error}")
        return
    st.error(str(mapped_error))
    if mapped_error.retry_information:
        st.caption(mapped_error.retry_information)


def _document_options(
    documents: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    return {
        f"{item['name']} · {item['sha256'][:8]}": item
        for item in documents
        if isinstance(item, dict)
        and isinstance(item.get("name"), str)
        and isinstance(item.get("sha256"), str)
    }


def _retrieve_interview_documents(
    manager: VectorStoreManager | None,
    document_ids: list[str],
    query: str,
) -> list[Document]:
    if not document_ids:
        return []
    if manager is None:
        raise ValueError("The local PDF index is unavailable. Try again after reloading it.")
    allowed_ids = set(document_ids)
    matches = manager.search(query, k=24)
    retrieved = [
        document
        for document, score in matches
        if document.metadata.get("document_id") in allowed_ids
        and score >= RELEVANCE_THRESHOLD
    ]
    if not retrieved:
        raise InterviewGenerationError(
            "The selected PDFs did not return relevant passages for this question. "
            "Choose different sources or continue without PDF grounding."
        )
    return retrieved[:8]


def _question_query(active: dict[str, Any]) -> str:
    config = active["config"]
    query_parts = [
        config["domain"],
        config["difficulty"],
        config["interview_type"],
        "interview concepts and examples",
    ]
    if active["turns"]:
        previous = active["turns"][-1]
        query_parts.extend(
            [
                previous.get("topic", ""),
                previous.get("question", ""),
                previous.get("answer", "")[:400],
            ]
        )
    return " ".join(part for part in query_parts if part)


def _generate_question(
    api_key: str,
    manager: VectorStoreManager | None,
    active: dict[str, Any],
) -> dict[str, Any]:
    config = active["config"]
    question_number = len(active["turns"]) + 1
    documents = _retrieve_interview_documents(
        manager, config["document_ids"], _question_query(active)
    )
    question = generate_interview_question(
        api_key,
        config["domain"],
        config["difficulty"],
        config["interview_type"],
        question_number,
        config["question_count"],
        previous_turns=active["turns"],
        source_documents=documents,
    )
    return {
        **question,
        "sources": source_references(documents),
        "source_documents": documents,
        "is_follow_up": False,
    }


def _turn_for_storage(turn: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in turn.items()
        if key != "_source_documents"
    }


def _summary_for_storage(summary: dict[str, Any]) -> dict[str, Any]:
    stored_summary = dict(summary)
    for key in ("correct_answers", "weak_answers"):
        stored_summary[key] = [
            _turn_for_storage(turn) for turn in summary.get(key, [])
        ]
    return stored_summary


def _persist_completed_interview(active: dict[str, Any]) -> None:
    if active.get("saved"):
        return
    summary = active.get("summary") or build_interview_summary(active["turns"])
    active["summary"] = summary
    active["completed_at"] = active.get("completed_at") or datetime.now().astimezone().isoformat(
        timespec="seconds"
    )
    save_interview_session(
        {
            "session_id": active["session_id"],
            "domain": active["config"]["domain"],
            "difficulty": active["config"]["difficulty"],
            "question_count": active["config"]["question_count"],
            "interview_type": active["config"]["interview_type"],
            "document_ids": active["config"]["document_ids"],
            "started_at": active["started_at"],
            "completed_at": active["completed_at"],
            "turns": [_turn_for_storage(turn) for turn in active["turns"]],
            "summary": _summary_for_storage(summary),
        }
    )
    active["saved"] = True


def _source_caption(sources: list[dict[str, Any]]) -> None:
    if not sources:
        return
    labels = [
        f"{item['source']} · page {item['page']}"
        if item.get("page") is not None
        else item["source"]
        for item in sources
    ]
    st.caption("PDF sources: " + " · ".join(labels))


def _render_evaluation(turn: dict[str, Any]) -> None:
    evaluation = turn["evaluation"]
    st.markdown(f"**Your score: {evaluation['score']:.1f} / 10**")
    dimensions = (
        ("Technical correctness", "technical_correctness"),
        ("Concept understanding", "concept_understanding"),
        ("Completeness", "completeness"),
        ("Clarity", "clarity"),
        ("Relevance", "relevance"),
    )
    columns = st.columns(len(dimensions))
    for column, (label, key) in zip(columns, dimensions):
        column.metric(label, f"{evaluation[key]:.1f}/10")
    st.markdown("**What was correct**")
    st.write(evaluation["what_was_correct"])
    st.markdown("**What was missing**")
    st.write(evaluation["what_was_missing"])
    st.markdown("**Improved sample answer**")
    st.write(evaluation["improved_sample_answer"])
    st.markdown("**Suggestions**")
    for suggestion in evaluation["suggestions"]:
        st.write(f"- {suggestion}")


def _render_results(
    turns: list[dict[str, Any]], summary: dict[str, Any], title: str = "Interview results"
) -> None:
    st.subheader(title)
    score_columns = st.columns(2)
    score_columns[0].metric(
        "Total score",
        f"{summary['total_score']:g} / {summary['maximum_score']}",
    )
    score_columns[1].metric(
        "Average score",
        f"{summary['average_score']:.1f} / 10",
    )
    st.progress(
        min(summary["average_score"] / 10, 1.0),
        text=f"Average performance · {summary['average_score']:.1f} / 10",
    )
    topic_scores = summary["topic_performance"]
    if topic_scores:
        st.markdown("**Topic-wise performance**")
        st.bar_chart(topic_scores, y_label="Average score / 10")
    left, right = st.columns(2)
    with left:
        st.markdown("**Strengths**")
        for strength in summary["strengths"]:
            st.write(f"- {strength}")
    with right:
        st.markdown("**Areas to improve**")
        for area in summary["areas_to_improve"]:
            st.write(f"- {area}")
    st.markdown("**Personalized recommendations**")
    for recommendation in summary["recommendations"]:
        st.write(f"- {recommendation}")
    result_columns = st.columns(2)
    with result_columns[0]:
        st.markdown(f"**Strong answers ({len(summary['correct_answers'])})**")
        for turn in summary["correct_answers"]:
            st.write(
                f"- {turn['topic']} · {turn['evaluation']['score']:.1f}/10 — "
                f"{turn['question']}"
            )
    with result_columns[1]:
        st.markdown(f"**Answers to revisit ({len(summary['weak_answers'])})**")
        for turn in summary["weak_answers"]:
            st.write(
                f"- {turn['topic']} · {turn['evaluation']['score']:.1f}/10 — "
                f"{turn['question']}"
            )
    with st.expander("Review all questions, answers, and feedback"):
        for index, turn in enumerate(turns, start=1):
            with st.container(border=True):
                st.markdown(f"**Question {index} · {turn['topic']}**")
                st.write(turn["question"])
                st.markdown("**Your answer**")
                st.write(turn["answer"])
                _source_caption(turn.get("sources", []))
                _render_evaluation(turn)


def _render_history() -> None:
    st.markdown("---")
    st.subheader("Interview history")
    try:
        sessions = list_interview_sessions()
    except Exception as exc:
        _show_error("Could not load interview history", exc)
        return
    if not sessions:
        st.info("Completed mock interviews will be saved here for review.")
        return
    labels = {
        session["session_id"]: (
            f"{session['domain']} · {session['interview_type']} · "
            f"{session['average_score']:.1f}/10 · {session['completed_at']}"
        )
        for session in sessions
    }
    selected_id = st.selectbox(
        "Completed sessions",
        list(labels),
        format_func=lambda session_id: labels[session_id],
        key="interview_history_selection",
    )
    try:
        saved = load_interview_session(selected_id)
        if saved is None:
            st.warning("That interview session is no longer available.")
            return
        st.caption(
            f"{saved['difficulty']} · {saved['question_count']} questions · "
            f"Completed {saved['completed_at']}"
        )
        _render_results(saved["turns"], saved["summary"], "Saved interview review")
    except Exception as exc:
        _show_error("Could not open the saved interview", exc)


def _render_active_interview(
    api_key: str, manager: VectorStoreManager | None, active: dict[str, Any]
) -> None:
    config = active["config"]
    st.markdown(
        f"**{config['domain']} · {config['difficulty']} · "
        f"{config['interview_type']}**"
    )
    st.progress(
        min(len(active["turns"]) / config["question_count"], 1.0),
        text=(
            f"{min(len(active['turns']) + (active['current_question'] is not None), config['question_count'])} "
            f"of {config['question_count']} questions"
        ),
    )

    if active.get("status") == "complete":
        _render_results(active["turns"], active["summary"])
        if not active.get("saved"):
            st.warning("The completed interview could not be saved yet.")
            if st.button("Retry saving interview results", type="primary"):
                try:
                    _persist_completed_interview(active)
                    st.success("Interview results saved.")
                    st.rerun()
                except Exception as exc:
                    _show_error("Could not save interview results", exc)
        else:
            st.success("Interview completed and saved to your history.")
        if st.button("Start another interview"):
            st.session_state["active_mock_interview"] = None
            st.rerun()
        return

    current = active.get("current_question")
    if current is None and active["turns"]:
        previous_turn = active["turns"][-1]
        st.markdown("### Feedback on your previous answer")
        with st.container(border=True):
            _render_evaluation(previous_turn)
            _source_caption(previous_turn.get("sources", []))
        if st.button(
            "Next Question",
            type="primary",
            key=f"interview_next_{active['session_id']}_{len(active['turns'])}",
            disabled=len(active["turns"]) >= config["question_count"],
        ):
            try:
                follow_up = previous_turn["evaluation"].get("follow_up_question")
                if follow_up:
                    active["current_question"] = {
                        "question": follow_up,
                        "topic": previous_turn["topic"],
                        "sources": previous_turn.get("sources", []),
                        "source_documents": previous_turn.get("_source_documents", []),
                        "is_follow_up": True,
                    }
                else:
                    active["current_question"] = _generate_question(
                        api_key, manager, active
                    )
                st.rerun()
            except Exception as exc:
                _show_error("Could not generate the next interview question", exc)
        return

    if current is None:
        st.info("Start an interview to get your first question.")
        return

    question_number = len(active["turns"]) + 1
    with st.container(border=True):
        st.markdown(
            f"### {'Follow-up · ' if current.get('is_follow_up') else ''}"
            f"Question {question_number} · {current['topic']}"
        )
        st.write(current["question"])
        _source_caption(current.get("sources", []))
        with st.form(f"interview_answer_form_{active['session_id']}_{question_number}"):
            answer = st.text_area(
                "Your answer",
                max_chars=5000,
                placeholder="Explain your approach in your own words.",
                key=f"interview_answer_{active['session_id']}_{question_number}",
            )
            submitted = st.form_submit_button("Submit Answer", type="primary")
    if submitted:
        try:
            evaluation = evaluate_interview_answer(
                api_key,
                config["domain"],
                config["difficulty"],
                config["interview_type"],
                current["question"],
                current["topic"],
                answer,
                source_documents=current.get("source_documents", []),
                allow_follow_up=(
                    len(active["turns"]) + 1 < config["question_count"]
                ),
            )
            turn = {
                "question": current["question"],
                "topic": current["topic"],
                "answer": answer.strip(),
                "evaluation": evaluation,
                "sources": current.get("sources", []),
                "_source_documents": current.get("source_documents", []),
                "is_follow_up": current.get("is_follow_up", False),
            }
            active["turns"].append(turn)
            active["current_question"] = None
            if len(active["turns"]) >= config["question_count"]:
                active["status"] = "complete"
                active["summary"] = build_interview_summary(active["turns"])
                try:
                    _persist_completed_interview(active)
                except Exception as exc:
                    _show_error("Interview completed, but saving failed", exc)
            st.rerun()
        except Exception as exc:
            _show_error("Could not evaluate your answer", exc)


def render_ai_mock_interview(
    api_key: str,
    manager: VectorStoreManager | None,
    documents: list[dict[str, Any]],
) -> None:
    _heading(
        "PRACTICE WITH CONFIDENCE",
        "AI Mock Interview",
        "Practice one question at a time, get structured feedback, and track your progress.",
    )
    active = st.session_state.get("active_mock_interview")
    if active:
        _render_active_interview(api_key, manager, active)
        _render_history()
        return

    options = _document_options(documents)
    with st.form("mock_interview_setup"):
        first_row = st.columns(2)
        domain = first_row[0].selectbox("Interview domain", INTERVIEW_DOMAINS)
        difficulty = first_row[1].selectbox(
            "Difficulty", INTERVIEW_DIFFICULTIES
        )
        second_row = st.columns(2)
        question_count = second_row[0].selectbox(
            "Number of questions", QUESTION_COUNTS, index=0
        )
        interview_type = second_row[1].selectbox(
            "Interview type", INTERVIEW_TYPES
        )
        selected_labels = st.multiselect(
            "Optional PDF knowledge sources",
            list(options),
            help="Questions and evaluations will use passages retrieved only from selected PDFs.",
        )
        start = st.form_submit_button(
            "Start Interview",
            type="primary",
            disabled=not api_key,
        )
    if not api_key:
        st.warning(
            "Add your Gemini API key to `.env` as `GEMINI_API_KEY=...` to start an interview."
        )
    if selected_labels and manager is None:
        st.info("Reload the local document index before selecting PDF sources.")
    if start:
        selected_ids = [options[label]["sha256"] for label in selected_labels]
        active = {
            "session_id": str(uuid.uuid4()),
            "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "config": {
                "domain": domain,
                "difficulty": difficulty,
                "question_count": question_count,
                "interview_type": interview_type,
                "document_ids": selected_ids,
            },
            "turns": [],
            "current_question": None,
            "status": "in_progress",
            "saved": False,
        }
        try:
            active["current_question"] = _generate_question(api_key, manager, active)
            st.session_state["active_mock_interview"] = active
            st.rerun()
        except Exception as exc:
            _show_error("Could not start the interview", exc)
    _render_history()
