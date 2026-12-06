"""Streamlit pages for flashcards, learning progress, and study planning."""

import random
from collections import defaultdict
from datetime import date, datetime, timedelta
from typing import Any

import streamlit as st
from langchain_core.documents import Document

from flashcard_generator import generate_flashcards
from gemini_errors import as_gemini_request_error
from learning_store import (
    get_learning_metrics,
    list_flashcard_sets,
    load_flashcard_set,
    load_latest_study_plan,
    save_flashcard_set,
    save_study_plan,
    set_flashcard_status,
    set_study_task_completed,
)
from study_notes import notes_pdf
from study_planner import extract_topic_options, generate_study_plan
from vector_store import VectorStoreManager


def _heading(eyebrow: str, title: str, description: str) -> None:
    st.markdown(f'<p class="eyebrow">{eyebrow}</p>', unsafe_allow_html=True)
    st.title(title)
    st.caption(description)


def _show_key_warning() -> None:
    st.warning(
        "Add your Gemini API key to `.env` as `GEMINI_API_KEY=...` to enable "
        "document processing and AI features. The key stays on this server."
    )


def _show_error(prefix: str, error: BaseException) -> None:
    mapped_error = as_gemini_request_error(error)
    if mapped_error is None:
        st.error(f"{prefix}: {error}")
        return
    st.error(str(mapped_error))
    if mapped_error.retry_information:
        st.caption(mapped_error.retry_information)


def _document_options(documents: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {
        f"{item['name']} · {item['sha256'][:8]}": item
        for item in documents
        if isinstance(item, dict)
        and isinstance(item.get("name"), str)
        and isinstance(item.get("sha256"), str)
    }


def _load_source_documents(
    manager: VectorStoreManager | None, document_ids: list[str]
) -> list[Document]:
    if manager is None:
        return []
    documents: list[Document] = []
    for document_id in document_ids:
        documents.extend(manager.stored_documents_for_source(document_id))
    return documents


def render_flashcards(
    api_key: str,
    manager: VectorStoreManager | None,
    documents: list[dict[str, Any]],
) -> None:
    _heading(
        "ACTIVE RECALL",
        "AI Flashcards",
        "Create and revisit document-grounded cards, one at a time.",
    )
    options = _document_options(documents)
    if options:
        selected_label = st.selectbox(
            "Source PDF", list(options), key="flashcard_source_document"
        )
        selected_document = options[selected_label]
        control_columns = st.columns(2)
        difficulty = control_columns[0].selectbox(
            "Difficulty", ["Easy", "Medium", "Hard"], key="flashcard_difficulty"
        )
        card_count = control_columns[1].slider(
            "Number of cards", min_value=3, max_value=20, value=10,
            key="flashcard_card_count",
        )
        if st.button(
            "Generate flashcards",
            type="primary",
            disabled=not api_key or manager is None,
        ):
            try:
                source_documents = _load_source_documents(
                    manager, [selected_document["sha256"]]
                )
                with st.spinner("Creating cards from the selected PDF…"):
                    cards = generate_flashcards(
                        source_documents,
                        api_key,
                        card_count,
                        difficulty,
                        language=st.session_state.get(
                            "tutor_language", "Simple English"
                        ),
                    )
                created_at = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M")
                set_id = save_flashcard_set(
                    f"{selected_document['name']} · {difficulty} · {created_at}",
                    selected_document["name"],
                    selected_document["sha256"],
                    difficulty,
                    st.session_state.get("tutor_language", "Simple English"),
                    cards,
                )
                st.session_state["flashcard_set_selection"] = set_id
                st.session_state["flashcard_active_set_id"] = set_id
                st.session_state["flashcard_position"] = 0
                st.session_state["flashcard_order"] = []
                st.session_state["flashcard_flipped"] = False
                st.success("Flashcards saved. You can reopen this set later.")
            except Exception as exc:
                _show_error("Flashcard generation failed", exc)
    else:
        st.info("Upload and process a PDF before generating flashcards.")
    if not api_key:
        _show_key_warning()

    saved_sets = list_flashcard_sets()
    if not saved_sets:
        st.info("Your saved flashcard sets will appear here.")
        return
    set_by_id = {item["set_id"]: item for item in saved_sets}
    previous_set_id = st.session_state.get("flashcard_set_selection")
    if previous_set_id not in set_by_id:
        previous_set_id = saved_sets[0]["set_id"]
    selected_set_id = st.selectbox(
        "Saved flashcard sets",
        list(set_by_id),
        index=list(set_by_id).index(previous_set_id),
        format_func=lambda set_id: (
            f"{set_by_id[set_id]['title']} · "
            f"{set_by_id[set_id]['card_count']} cards"
        ),
        key="flashcard_set_selection",
    )
    if st.session_state.get("flashcard_active_set_id") != selected_set_id:
        st.session_state["flashcard_active_set_id"] = selected_set_id
        st.session_state["flashcard_position"] = 0
        st.session_state["flashcard_order"] = []
        st.session_state["flashcard_flipped"] = False
    flashcard_set = load_flashcard_set(selected_set_id)
    if flashcard_set is None:
        st.error("This saved flashcard set could not be found.")
        return
    cards = flashcard_set["cards"]
    if not cards:
        st.info("This flashcard set is empty.")
        return
    card_ids = [card["card_id"] for card in cards]
    order = st.session_state.get("flashcard_order", [])
    if len(order) != len(card_ids) or set(order) != set(card_ids):
        order = card_ids
        st.session_state["flashcard_order"] = order
    position = min(
        max(int(st.session_state.get("flashcard_position", 0)), 0),
        len(cards) - 1,
    )
    st.session_state["flashcard_position"] = position
    card_by_id = {card["card_id"]: card for card in cards}
    card = card_by_id[order[position]]

    reviewed = sum(item["status"] != "new" for item in cards)
    known = sum(item["status"] == "known" for item in cards)
    st.progress(
        (position + 1) / len(cards),
        text=f"Card {position + 1} of {len(cards)} · {reviewed} reviewed · {known} known",
    )
    with st.container(border=True):
        st.caption(f"{flashcard_set['difficulty']} · {card['topic']}")
        st.subheader(card["question"])
        if st.session_state.get("flashcard_flipped", False):
            st.markdown(card["answer"])
            source = card["source_name"]
            if card["page"] is not None:
                source += f" · page {card['page']}"
            st.caption(f"Source: {source}")
        else:
            st.caption("Flip the card to reveal the answer.")

    navigation_columns = st.columns(4)
    if navigation_columns[0].button(
        "Previous Card", disabled=position == 0, key="flashcard_previous"
    ):
        st.session_state["flashcard_position"] = position - 1
        st.session_state["flashcard_flipped"] = False
        st.rerun()
    if navigation_columns[1].button(
        "Flip Card" if not st.session_state.get("flashcard_flipped") else "Hide Answer",
        key="flashcard_flip",
    ):
        st.session_state["flashcard_flipped"] = not st.session_state.get(
            "flashcard_flipped", False
        )
        st.rerun()
    if navigation_columns[2].button(
        "Next Card",
        disabled=position == len(cards) - 1,
        key="flashcard_next",
    ):
        st.session_state["flashcard_position"] = position + 1
        st.session_state["flashcard_flipped"] = False
        st.rerun()
    if navigation_columns[3].button("Shuffle Cards", key="flashcard_shuffle"):
        shuffled_order = list(card_ids)
        random.shuffle(shuffled_order)
        st.session_state["flashcard_order"] = shuffled_order
        st.session_state["flashcard_position"] = 0
        st.session_state["flashcard_flipped"] = False
        st.rerun()

    review_columns = st.columns(2)
    if review_columns[0].button("Known", key=f"known_{card['card_id']}"):
        set_flashcard_status(card["card_id"], "known")
        st.rerun()
    if review_columns[1].button("Need Practice", key=f"practice_{card['card_id']}"):
        set_flashcard_status(card["card_id"], "practice")
        st.rerun()
    if card["status"] != "new":
        st.caption(
            "Marked as Known."
            if card["status"] == "known"
            else "Marked as Need Practice."
        )

    export_text = "\n\n".join(
        f"Question {index}: {item['question']}\nAnswer: {item['answer']}\n"
        f"Topic: {item['topic']}\nSource: {item['source_name']}"
        + (f", page {item['page']}" if item["page"] is not None else "")
        for index, item in enumerate(cards, start=1)
    )
    download_columns = st.columns(2)
    download_columns[0].download_button(
        "Download flashcards (.txt)",
        data=export_text.encode("utf-8"),
        file_name="scholarai-flashcards.txt",
        mime="text/plain",
        key=f"flashcard_txt_{selected_set_id}",
    )
    if flashcard_set["language"] == "Telugu":
        st.info(
            "Download the TXT file to preserve Telugu text. The installed PDF fonts "
            "do not render Telugu script correctly."
        )
    else:
        try:
            pdf_data = notes_pdf(
                export_text.replace("\n", "\n\n"),
                f"Flashcards · {flashcard_set['title']}",
            )
            download_columns[1].download_button(
                "Download flashcards (.pdf)",
                data=pdf_data,
                file_name="scholarai-flashcards.pdf",
                mime="application/pdf",
                key=f"flashcard_pdf_{selected_set_id}",
            )
        except Exception as exc:
            st.error(f"Could not prepare the PDF download: {exc}")


def render_learning_progress(documents: list[dict[str, Any]]) -> None:
    _heading(
        "YOUR STUDY JOURNEY",
        "My Learning Progress",
        "A view of your saved study activity, quiz results, and topics to revisit.",
    )
    metrics = get_learning_metrics(document_count=len(documents))
    metric_columns = st.columns(4)
    metric_columns[0].metric("Uploaded documents", metrics["documents"])
    metric_columns[1].metric("Questions asked", metrics["questions"])
    metric_columns[2].metric("Quizzes attempted", metrics["quiz_attempts"])
    metric_columns[3].metric(
        "Average quiz score",
        (
            f"{metrics['average_quiz_score']}%"
            if metrics["average_quiz_score"] is not None
            else "No attempts"
        ),
    )
    second_row = st.columns(3)
    second_row[0].metric("Flashcards reviewed", metrics["flashcards_reviewed"])
    second_row[1].metric("Known flashcards", metrics["known_flashcards"])
    second_row[2].metric(
        "Study plan completed",
        (
            f"{metrics['plan_completion']}%"
            if metrics["plan_completion"] is not None
            else "No plan yet"
        ),
    )

    if metrics["plan_completion"] is not None:
        st.progress(
            metrics["plan_completion"] / 100,
            text=f"Latest study plan · {metrics['completed_plan_tasks']} of "
            f"{metrics['plan_task_count']} tasks complete",
        )
    else:
        st.info("Create a study plan to track learning completion.")

    chart_columns = st.columns(2)
    with chart_columns[0]:
        st.subheader("Quiz performance history")
        quiz_history = metrics["quiz_history"]
        if quiz_history:
            chart_data = [
                {
                    "Attempt": f"{index} · {attempt['source']}",
                    "Score (%)": attempt["percentage"],
                }
                for index, attempt in enumerate(quiz_history, start=1)
            ]
            st.bar_chart(
                chart_data,
                x="Attempt",
                y="Score (%)",
                height=280,
            )
        else:
            st.info("Quiz scores will appear after your first attempt.")
    with chart_columns[1]:
        st.subheader("Daily study activity")
        st.line_chart(
            metrics["daily_activity"],
            x="date",
            y="activity",
            height=280,
        )

    st.subheader("Topics to improve")
    if metrics["weak_topics"]:
        topic_data = [
            {"Topic": item["topic"], "Incorrect / practice marks": item["misses"]}
            for item in metrics["weak_topics"]
        ]
        st.bar_chart(
            topic_data,
            x="Topic",
            y="Incorrect / practice marks",
            height=260,
        )
        st.dataframe(topic_data, hide_index=True, width="stretch")
    else:
        st.info("No weak topics recorded yet. Quiz mistakes and practice cards will show here.")


def render_study_planner(
    api_key: str,
    manager: VectorStoreManager | None,
    documents: list[dict[str, Any]],
) -> None:
    _heading(
        "PLAN WITH PURPOSE",
        "AI Study Planner",
        "Turn your goal, available time, and uploaded PDFs into a saved daily plan.",
    )
    options = _document_options(documents)
    plan = load_latest_study_plan()
    plan_document_ids = plan["document_ids"] if plan else []
    default_materials = [
        label
        for label, item in options.items()
        if item["sha256"] in plan_document_ids
    ]
    selected_material_labels = st.multiselect(
        "Uploaded PDFs",
        list(options),
        default=default_materials,
        key="planner_materials",
    )
    selected_items = [options[label] for label in selected_material_labels]
    selected_ids = [item["sha256"] for item in selected_items]
    source_documents = _load_source_documents(manager, selected_ids)
    topic_options = extract_topic_options(source_documents)
    if not options:
        st.info("Upload and process a PDF to choose study topics.")
    elif selected_material_labels and not source_documents:
        st.warning(
            "No indexed text was found for these PDFs. Reprocess the documents before "
            "generating a plan."
        )

    form_ready = bool(api_key and source_documents and topic_options)
    if topic_options:
        default_topics = [
            topic for topic in (plan["topics"] if plan else [])
            if topic in topic_options
        ]
        with st.form("study_plan_form"):
            goal = st.text_area(
                "Learning goal",
                value=plan["goal"] if plan else "",
                max_chars=500,
                placeholder="For example: Understand SQL queries and practice the core clauses.",
                key="planner_goal",
            )
            target_default = (
                date.fromisoformat(plan["target_date"])
                if plan
                else date.today() + timedelta(days=7)
            )
            if target_default <= date.today():
                target_default = date.today() + timedelta(days=1)
            if target_default > date.today() + timedelta(days=60):
                target_default = date.today() + timedelta(days=60)
            target = st.date_input(
                "Target completion date",
                value=target_default,
                min_value=date.today() + timedelta(days=1),
                max_value=date.today() + timedelta(days=60),
                key="planner_target_date",
            )
            daily_hours = st.number_input(
                "Available study hours per day",
                min_value=0.5,
                max_value=12.0,
                value=float(plan["daily_hours"]) if plan else 2.0,
                step=0.5,
                key="planner_daily_hours",
            )
            selected_topics = st.multiselect(
                "Topics from your PDFs",
                topic_options,
                default=default_topics or topic_options[:1],
                key="planner_topics",
            )
            submitted = st.form_submit_button(
                "Generate / update study plan",
                type="primary",
                disabled=not form_ready,
            )
        if submitted:
            try:
                with st.spinner("Building your personalized daily timetable…"):
                    tasks = generate_study_plan(
                        source_documents,
                        api_key,
                        goal,
                        target,
                        daily_hours,
                        selected_topics,
                        language=st.session_state.get(
                            "tutor_language", "Simple English"
                        ),
                    )
                save_study_plan(
                    goal,
                    target,
                    daily_hours,
                    selected_topics,
                    selected_ids,
                    tasks,
                    plan_id=plan["plan_id"] if plan else None,
                )
                st.success("Your study plan is saved.")
                st.rerun()
            except Exception as exc:
                _show_error("Study plan generation failed", exc)
    elif not api_key:
        _show_key_warning()
    elif selected_material_labels:
        st.info("Select PDFs that contain indexed text before planning.")
    if not plan:
        return

    st.subheader(f"Current plan · {plan['goal']}")
    st.caption(
        f"Target: {plan['target_date']} · {plan['daily_hours']:g} hours per day · "
        f"Topics: {', '.join(plan['topics'])}"
    )
    tasks_by_date: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for task in plan["tasks"]:
        tasks_by_date[task["scheduled_date"]].append(task)
    task_count = len(plan["tasks"])
    completed_count = sum(bool(task["completed"]) for task in plan["tasks"])
    if task_count:
        st.progress(
            completed_count / task_count,
            text=f"{completed_count} completed · {task_count - completed_count} pending",
        )
    else:
        st.info("This saved plan has no tasks.")
    for scheduled_date, tasks in sorted(tasks_by_date.items()):
        parsed_date = date.fromisoformat(scheduled_date)
        st.markdown(f"### {parsed_date.strftime('%A, %B %d')}")
        for task in tasks:
            label = (
                f"{task['start_time']} · {task['task_type']} · {task['topic']} · "
                f"{task['duration_minutes']} min — {task['description']}"
            )
            completed = st.checkbox(
                label,
                value=bool(task["completed"]),
                key=f"study_task_{task['task_id']}",
            )
            source_name = task.get("source_name")
            if not source_name and " · " in task["topic"]:
                source_name = task["topic"].rsplit(" · ", 1)[1]
            source_pages = task.get("source_pages", [])
            if source_name:
                source_reference = str(source_name)
                if source_pages:
                    page_label = "page" if len(source_pages) == 1 else "pages"
                    source_reference += (
                        f" · {page_label} {', '.join(map(str, source_pages))}"
                    )
                st.caption(f"Source: {source_reference}")
            if completed != bool(task["completed"]):
                set_study_task_completed(task["task_id"], completed)
                st.rerun()
