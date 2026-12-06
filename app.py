"""Streamlit interface for the AI Educational Tutor."""

import json
import os
import uuid
from collections import Counter
from datetime import datetime
import streamlit as st

from config import (
    ASSETS_DIR,
    GEMINI_API_KEY,
    UPLOAD_DIR,
    VECTORSTORE_DIR,
    ensure_directories,
)
from coding_pages import render_ai_coding_practice as render_ai_coding_practice_page
from document_management import delete_uploaded_document
from embeddings import create_embeddings
from gemini_errors import as_gemini_request_error
from interview_pages import render_ai_mock_interview as render_ai_mock_interview_page
from learning_pages import (
    render_flashcards as render_flashcards_page,
    render_learning_progress as render_learning_progress_page,
    render_study_planner as render_study_planner_page,
)
from learning_store import initialize_learning_storage
from pdf_processor import (
    PDFProcessingError,
    extract_pdf_pages,
    format_file_size,
    read_uploaded_pdf,
    split_pages,
)
from quiz_generator import QuizGenerationError, evaluate_quiz, generate_quiz
from rag_pipeline import answer_question
from study_notes import generate_notes, notes_pdf
from utils import file_sha256, safe_filename
from vector_store import VectorStoreManager
from chat_history import add_exchange, clear_history
from history_store import (
    clear_chat_sessions,
    create_chat_session,
    get_chat_session,
    list_chat_sessions,
    load_chat_exchanges,
    load_quiz_attempts,
    save_chat_exchange,
    save_quiz_attempt,
    update_chat_language,
)


st.set_page_config(
    page_title="ScholarAI · Your Study Tutor",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)
ensure_directories()

css_path = ASSETS_DIR / "style.css"
if css_path.exists():
    st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

if "history" not in st.session_state:
    st.session_state.history = []
if "tutor_language" not in st.session_state:
    st.session_state.tutor_language = "Simple English"
if "active_chat_id" not in st.session_state:
    st.session_state.active_chat_id = None
if "indexed_hashes" not in st.session_state:
    st.session_state.indexed_hashes = set()
if "pending_pdf_delete_id" not in st.session_state:
    st.session_state.pending_pdf_delete_id = None
if "quiz" not in st.session_state:
    st.session_state.quiz = None
if "quiz_result" not in st.session_state:
    st.session_state.quiz_result = None
if "quiz_history" not in st.session_state:
    st.session_state.quiz_history = []
if "notes" not in st.session_state:
    st.session_state.notes = ""
if "vector_manager" not in st.session_state:
    st.session_state.vector_manager = None
if "pending_chat_question" not in st.session_state:
    st.session_state.pending_chat_question = None
if "pending_chat_error" not in st.session_state:
    st.session_state.pending_chat_error = None
if "pending_chat_should_attempt" not in st.session_state:
    st.session_state.pending_chat_should_attempt = False
if "history_storage_initialized" not in st.session_state:
    initialize_learning_storage()
    legacy_history = st.session_state.history
    if legacy_history:
        legacy_language = legacy_history[-1].get("language", "Simple English")
        legacy_session = create_chat_session(
            legacy_history[0].get("question", "Previous conversation"),
            legacy_language,
        )
        for exchange in legacy_history:
            save_chat_exchange(legacy_session["session_id"], exchange)
        st.session_state.active_chat_id = legacy_session["session_id"]
    st.session_state.quiz_history = load_quiz_attempts()
    st.session_state.history_storage_initialized = True
    st.session_state.learning_storage_initialized = True
if "learning_storage_initialized" not in st.session_state:
    initialize_learning_storage()
    st.session_state.learning_storage_initialized = True
if st.session_state.quiz and not st.session_state.quiz.get("quiz_id"):
    st.session_state.quiz["quiz_id"] = str(uuid.uuid4())
    st.session_state.quiz_question_index = 0
    st.session_state.quiz_answers = [
        None
    ] * len(st.session_state.quiz.get("questions", []))
    st.session_state.quiz_attempt_id = str(uuid.uuid4())


def configured_api_key() -> str:
    return GEMINI_API_KEY or os.getenv("GEMINI_API_KEY", "").strip()


def manager_for_key(api_key: str) -> VectorStoreManager:
    manager = st.session_state.vector_manager
    if manager is None:
        manager = VectorStoreManager(create_embeddings(api_key))
        manager.load()
        st.session_state.vector_manager = manager
    return manager


def show_key_warning() -> None:
    if not configured_api_key():
        st.warning(
            "Add your Gemini API key to `.env` as `GEMINI_API_KEY=...` to enable "
            "document processing and AI features. The key stays on this server."
        )


def show_operation_error(prefix: str, error: BaseException) -> None:
    mapped_error = as_gemini_request_error(error)
    if mapped_error is None:
        st.error(f"{prefix}: {error}")
        return
    st.error(str(mapped_error))
    if mapped_error.retry_information:
        st.caption(mapped_error.retry_information)


def page_heading(eyebrow: str, title: str, description: str) -> None:
    st.markdown(f'<p class="eyebrow">{eyebrow}</p>', unsafe_allow_html=True)
    st.title(title)
    st.caption(description)


def render_citations(entry: dict) -> None:
    citations = entry.get("citations", [])
    if citations:
        st.markdown("**Sources**")
        for citation in citations:
            source = citation.get("source", "Uploaded document")
            page = citation.get("page")
            label = f"{source} · page {page}" if page is not None else source
            with st.expander(label):
                st.caption("Relevant passage")
                st.text(citation.get("passage", ""))
    elif entry.get("sources"):
        st.caption("Sources: " + " · ".join(entry["sources"]))


def activate_chat(session: dict, sync_language_widget: bool = True) -> None:
    session_id = session["session_id"]
    previous_session_id = st.session_state.get("active_chat_id")
    pending = st.session_state.get("pending_chat_question")
    if (
        previous_session_id
        and previous_session_id != session_id
        and pending
        and pending.get("session_id") != session_id
    ):
        st.session_state.pending_chat_question = None
        st.session_state.pending_chat_error = None
        st.session_state.pending_chat_should_attempt = False
    st.session_state.active_chat_id = session_id
    st.session_state.history = load_chat_exchanges(session_id)
    if sync_language_widget:
        st.session_state.tutor_language = session["language"]
    st.session_state.language_chat_id = session_id


def ensure_active_chat(
    create_if_needed: bool = False,
    sync_language_widget: bool = True,
) -> dict | None:
    session_id = st.session_state.active_chat_id
    if session_id:
        session = get_chat_session(session_id)
        if session:
            if st.session_state.get("language_chat_id") != session_id:
                activate_chat(session, sync_language_widget)
            return session

    legacy_history = st.session_state.history
    if legacy_history:
        language = legacy_history[-1].get("language", "Simple English")
        session = create_chat_session(
            legacy_history[0].get("question", "Previous conversation"),
            language,
        )
        for exchange in legacy_history:
            save_chat_exchange(session["session_id"], exchange)
        activate_chat(session, sync_language_widget)
        return session

    sessions = list_chat_sessions()
    if sessions:
        activate_chat(sessions[0], sync_language_widget)
        return sessions[0]
    if create_if_needed:
        session = create_chat_session(language=st.session_state.tutor_language)
        activate_chat(session, sync_language_widget)
        return session
    return None


def render_dashboard() -> None:
    page_heading("YOUR LEARNING SPACE", "Good to see you, learner.", "Your study materials, questions, and revision tools — all in one place.")
    manifest_path = VECTORSTORE_DIR / "documents.json"
    try:
        import json
        documents = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else []
    except (OSError, ValueError):
        documents = []
    col1, col2, col3 = st.columns(3)
    col1.metric("Study materials", len(documents), help="PDFs processed into your local FAISS library")
    col2.metric("Questions asked", len(st.session_state.history), help="Questions in this browser session")
    col3.metric("Ready to study", "Anytime", help="Ask questions grounded in your uploaded PDFs")
    st.markdown("<div class='section-gap'></div>", unsafe_allow_html=True)
    left, right = st.columns([1.2, 0.8], gap="large")
    with left:
        st.subheader("Pick up where you left off")
        if st.session_state.history:
            for entry in reversed(st.session_state.history[-3:]):
                with st.container(border=True):
                    st.markdown(f"**You asked:** {entry['question']}")
                    st.caption(entry["timestamp"])
                    st.write(entry["answer"])
        else:
            with st.container(border=True):
                st.markdown("### Your study space is ready")
                st.write("Upload a PDF to build your private study library, then ask your tutor anything about it.")
    with right:
        st.subheader("Your study toolkit")
        for icon, title, text in [
            ("📄", "Upload materials", "Build a searchable library from your PDFs."),
            ("💬", "Ask your tutor", "Get clear answers with page references."),
            ("🧠", "Practice & revise", "Generate quizzes and focused study notes."),
        ]:
            with st.container(border=True):
                st.markdown(f"**{icon}  {title}**")
                st.caption(text)
    if documents:
        st.subheader("Your document library")
        for item in reversed(documents[-5:]):
            with st.container(border=True):
                st.markdown(f"📄 **{item.get('name', 'Study material')}**")
                st.caption(
                    f"{item.get('pages', 0)} pages · "
                    f"{item.get('chunks', 0)} searchable sections · "
                    f"added {item.get('added_at', '')}"
                )
    show_key_warning()


def render_upload() -> None:
    page_heading("BUILD YOUR LIBRARY", "Upload study materials", "Add text-based PDFs. Your files and FAISS index are stored locally on this server.")
    deletion_notice = st.session_state.pop("pdf_deletion_success", None)
    if deletion_notice:
        st.success(deletion_notice)
    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        help="Multiple text-based PDFs are supported. Scanned image-only PDFs need OCR first.",
    )
    upload_payloads: list[bytes | None] = []
    if uploaded_files:
        st.caption("Upload size is measured from the bytes received by the app.")
        for uploaded in uploaded_files:
            try:
                data = read_uploaded_pdf(uploaded)
                st.caption(f"**{safe_filename(uploaded.name)}** · {format_file_size(len(data))}")
                if not data:
                    st.error(f"{safe_filename(uploaded.name)}: the uploaded file is empty (0 bytes).")
                    upload_payloads.append(None)
                elif not data.startswith(b"%PDF-"):
                    st.error(
                        f"{safe_filename(uploaded.name)}: invalid PDF signature; "
                        f"received {len(data):,} bytes, expected the file to start with %PDF-."
                    )
                    upload_payloads.append(None)
                else:
                    upload_payloads.append(data)
            except PDFProcessingError as exc:
                st.error(f"{safe_filename(uploaded.name)}: {exc}")
                upload_payloads.append(None)

    if uploaded_files and st.button("Process PDFs", type="primary"):
        api_key = configured_api_key()
        if not api_key:
            show_key_warning()
            return
        progress = st.progress(0, text="Preparing documents…")
        successes = 0
        try:
            manager = manager_for_key(api_key)
            existing_hashes = {
                item.get("sha256") for item in manager.get_manifest()
            }
            for index, (uploaded, data) in enumerate(zip(uploaded_files, upload_payloads)):
                if data is None:
                    progress.progress((index + 1) / len(uploaded_files), text="Checking documents…")
                    continue
                digest = file_sha256(data)
                if digest in existing_hashes or digest in st.session_state.indexed_hashes:
                    st.info(f"{safe_filename(uploaded.name)} is already in your study library.")
                    progress.progress((index + 1) / len(uploaded_files), text="Checking documents…")
                    continue
                try:
                    pages = extract_pdf_pages(data, uploaded.name, digest)
                    chunks = split_pages(pages)
                    manager.add_documents(chunks)
                    stored_name = f"{digest[:12]}_{safe_filename(uploaded.name)}"
                    (UPLOAD_DIR / stored_name).write_bytes(data)
                    manager.record_document(
                        {
                            "sha256": digest,
                            "name": safe_filename(uploaded.name),
                            "stored_name": stored_name,
                            "pages": len(pages),
                            "chunks": len(chunks),
                            "added_at": datetime.now().astimezone().strftime("%Y-%m-%d %H:%M"),
                        }
                    )
                    st.session_state.indexed_hashes.add(digest)
                    existing_hashes.add(digest)
                    successes += 1
                    st.success(f"Indexed {safe_filename(uploaded.name)} — {len(pages)} pages, {len(chunks)} text chunks.")
                except PDFProcessingError as exc:
                    st.error(f"{safe_filename(uploaded.name)}: {exc}")
                progress.progress((index + 1) / len(uploaded_files), text="Processing PDFs…")
            if successes:
                st.toast(f"Added {successes} PDF(s) to your study library.")
        except Exception as exc:
            show_operation_error("Document processing failed", exc)
        finally:
            progress.empty()
    try:
        import json
        records = json.loads((VECTORSTORE_DIR / "documents.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        records = []
    except (OSError, ValueError) as exc:
        st.error(f"Could not load your document list: {exc}")
        records = []
    if not isinstance(records, list) or any(
        not isinstance(item, dict) for item in records
    ):
        st.error("The document manifest has an invalid format.")
        records = []
    if records:
        st.subheader("Indexed documents")
        for record_index, item in enumerate(reversed(records)):
            document_id = item.get("sha256")
            document_name = item.get("name") or "Study material"
            with st.container(border=True):
                details, action = st.columns([5, 1])
                details.markdown(f"📄 **{document_name}**")
                details.caption(
                    f"{item.get('pages', 0)} pages · "
                    f"{item.get('chunks', 0)} searchable sections · "
                    f"added {item.get('added_at', '')}"
                )
                if not isinstance(document_id, str) or not document_id:
                    action.button(
                        "Delete",
                        key=f"delete_pdf_invalid_{record_index}",
                        disabled=True,
                        use_container_width=True,
                    )
                    st.error("This document has no valid ID and cannot be deleted safely.")
                    continue
                if action.button(
                    "Delete",
                    key=f"delete_pdf_{document_id}",
                    use_container_width=True,
                ):
                    st.session_state.pending_pdf_delete_id = document_id
                if st.session_state.pending_pdf_delete_id == document_id:
                    st.warning(
                        f"Delete **{document_name}** and its indexed content? "
                        "This action cannot be undone."
                    )
                    confirm_column, cancel_column = st.columns(2)
                    if confirm_column.button(
                        "Confirm delete",
                        key=f"confirm_delete_pdf_{document_id}",
                        type="primary",
                    ):
                        try:
                            manager = st.session_state.vector_manager
                            if manager is None:
                                api_key = configured_api_key()
                                if not api_key:
                                    raise RuntimeError(
                                        "Configure the Gemini API key before modifying "
                                        "the indexed document library."
                                    )
                                manager = manager_for_key(api_key)
                            removed_chunks = delete_uploaded_document(
                                manager,
                                document_id,
                                item.get("stored_name", ""),
                                UPLOAD_DIR,
                            )
                            st.session_state.indexed_hashes.discard(document_id)
                            st.session_state.pending_pdf_delete_id = None
                            st.session_state.pdf_deletion_success = (
                                f"Deleted {document_name} and removed "
                                f"{removed_chunks} indexed text chunk(s)."
                            )
                            st.rerun()
                        except Exception as exc:
                            show_operation_error("Could not delete the PDF", exc)
                    if cancel_column.button(
                        "Cancel",
                        key=f"cancel_delete_pdf_{document_id}",
                    ):
                        st.session_state.pending_pdf_delete_id = None
    show_key_warning()


def render_chat() -> None:
    page_heading("ASK, UNDERSTAND, LEARN", "AI chat tutor", "Ask a question about your uploaded materials. Answers are grounded in retrieved passages and include source pages.")
    active_session = ensure_active_chat()
    if active_session:
        st.caption(
            f"Conversation: {active_session['title']} · "
            f"started {active_session['created_at']}"
        )
    if st.button("＋ New chat", key="start_new_chat"):
        session = create_chat_session(language=st.session_state.tutor_language)
        activate_chat(session)
        st.session_state.pending_chat_question = None
        st.session_state.pending_chat_error = None
        st.session_state.pending_chat_should_attempt = False
        st.rerun()

    language = st.selectbox(
        "Answer language",
        ["Simple English", "Telugu", "Telugu + English (Tanglish)"],
        key="tutor_language",
        help="The selected language is used for this conversation, study notes, and quiz explanations.",
    )
    if active_session:
        update_chat_language(active_session["session_id"], language)
    if st.session_state.history:
        for entry in st.session_state.history:
            with st.chat_message("user"):
                st.write(entry["question"])
            with st.chat_message("assistant"):
                st.markdown(entry["answer"])
                render_citations(entry)

    pending = st.session_state.pending_chat_question
    question = st.chat_input(
        "Ask about a concept in your study materials…",
        disabled=pending is not None,
    )
    if question:
        if active_session is None:
            active_session = ensure_active_chat(
                create_if_needed=True,
                sync_language_widget=False,
            )
        if active_session:
            update_chat_language(active_session["session_id"], language)
        pending = {
            "question": question,
            "language": language,
            "session_id": st.session_state.active_chat_id,
        }
        st.session_state.pending_chat_question = pending
        st.session_state.pending_chat_error = None
        st.session_state.pending_chat_should_attempt = True

    pending = st.session_state.pending_chat_question
    if pending:
        with st.chat_message("user"):
            st.write(pending["question"])

        pending_error = st.session_state.pending_chat_error
        if pending_error:
            st.error(pending_error["message"])
            if pending_error.get("retry_information"):
                st.caption(pending_error["retry_information"])
            if st.button("Retry", key="retry_pending_chat"):
                st.session_state.pending_chat_error = None
                st.session_state.pending_chat_should_attempt = True
                st.rerun()

    if pending and st.session_state.pending_chat_should_attempt:
        st.session_state.pending_chat_should_attempt = False
        api_key = configured_api_key()
        if not api_key:
            st.session_state.pending_chat_error = {
                "message": (
                    "Add your Gemini API key to `.env` as `GEMINI_API_KEY=...` "
                    "before retrying."
                ),
                "retry_information": None,
            }
            st.rerun()
        try:
            with st.spinner("Searching your materials and preparing an answer…"):
                result = answer_question(
                    pending["question"],
                    manager_for_key(api_key),
                    api_key,
                    conversation_history=st.session_state.history,
                    language=pending["language"],
                )
            st.session_state.history = add_exchange(
                st.session_state.history,
                pending["question"],
                result["answer"],
                sources=result.get("sources", []),
                citations=result.get("citations", []),
                language=pending["language"],
            )
            save_chat_exchange(
                pending.get("session_id", st.session_state.active_chat_id),
                st.session_state.history[-1],
            )
            st.session_state.pending_chat_question = None
            st.session_state.pending_chat_error = None
            st.rerun()
        except Exception as exc:
            mapped_error = as_gemini_request_error(exc)
            st.session_state.pending_chat_error = {
                "message": (
                    str(mapped_error)
                    if mapped_error
                    else f"Couldn't answer that question: {exc}"
                ),
                "retry_information": (
                    mapped_error.retry_information if mapped_error else None
                ),
            }
            st.rerun()
    show_key_warning()


def available_documents(
    manager: VectorStoreManager | None, include_local: bool = False
) -> list[dict]:
    if manager is not None:
        return manager.get_manifest()
    if not include_local:
        return []
    manifest_path = VECTORSTORE_DIR / "documents.json"
    try:
        documents = json.loads(manifest_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    except (OSError, json.JSONDecodeError) as exc:
        st.error(f"Could not read the document manifest: {exc}")
        return []
    if not isinstance(documents, list) or any(
        not isinstance(document, dict) for document in documents
    ):
        st.error("The document manifest has an invalid format.")
        return []
    return documents


def learning_page_manager(api_key: str) -> VectorStoreManager | None:
    if not api_key:
        return None
    try:
        return manager_for_key(api_key)
    except Exception as exc:
        show_operation_error("Could not load the local study index", exc)
        return None


def render_flashcards() -> None:
    api_key = configured_api_key()
    manager = learning_page_manager(api_key)
    render_flashcards_page(
        api_key, manager, available_documents(manager, include_local=True)
    )


def render_learning_progress() -> None:
    api_key = configured_api_key()
    manager = learning_page_manager(api_key)
    render_learning_progress_page(available_documents(manager, include_local=True))


def render_study_planner() -> None:
    api_key = configured_api_key()
    manager = learning_page_manager(api_key)
    render_study_planner_page(
        api_key, manager, available_documents(manager, include_local=True)
    )


def render_ai_mock_interview() -> None:
    api_key = configured_api_key()
    manager = learning_page_manager(api_key)
    render_ai_mock_interview_page(
        api_key, manager, available_documents(manager, include_local=True)
    )


def render_ai_coding_practice() -> None:
    render_ai_coding_practice_page(configured_api_key())


def render_quiz() -> None:
    page_heading("ACTIVE RECALL", "Quiz generator", "Turn your study materials into a multiple-choice practice quiz.")
    render_quiz_dashboard()
    api_key = configured_api_key()
    manager = manager_for_key(api_key) if api_key else None
    docs = available_documents(manager)
    if not docs:
        st.info("Upload and process a PDF before creating a quiz.")
    options = {
        f"{item['name']} · {item['sha256'][:8]}": item for item in docs
    }
    selected_label = None
    count = 5
    if docs:
        selected_label = st.selectbox("Study material", list(options))
        count = st.slider("Number of questions", min_value=3, max_value=10, value=5)
    if selected_label and st.button("Generate quiz", type="primary"):
        try:
            for key in list(st.session_state.keys()):
                if key.startswith("quiz_") and key[5:].isdigit():
                    del st.session_state[key]
            selected = options[selected_label]
            with st.spinner("Creating questions from your study material…"):
                source_docs = manager.documents_for_source(selected["sha256"])
                quiz = generate_quiz(
                    source_docs,
                    api_key,
                    count,
                    language=st.session_state.tutor_language,
                )
            st.session_state.quiz = {
                "questions": quiz,
                "source": selected["name"],
                "document_id": selected["sha256"],
                "quiz_id": str(uuid.uuid4()),
                "language": st.session_state.tutor_language,
            }
            st.session_state.quiz_show_all = False
            st.session_state.quiz_result = None
            st.session_state.quiz_question_index = 0
            st.session_state.quiz_answers = [None] * len(quiz)
            st.session_state.quiz_attempt_id = str(uuid.uuid4())
        except (QuizGenerationError, ValueError, StopIteration) as exc:
            st.error(str(exc))
        except Exception as exc:
            show_operation_error("Quiz generation failed", exc)
    quiz_state = st.session_state.quiz
    selected_document_id = (
        options[selected_label]["sha256"] if selected_label else None
    )
    if quiz_state and (
        st.session_state.get("quiz_show_all", False)
        or quiz_state.get("document_id") == selected_document_id
    ):
        st.subheader(f"Practice: {quiz_state['source']}")
        st.caption(f"Question language: {quiz_state.get('language', 'Simple English')}")
        questions = quiz_state["questions"]
        question_index = st.session_state.get("quiz_question_index", 0)
        question = questions[question_index]
        st.progress(
            (question_index + 1) / len(questions),
            text=f"Question {question_index + 1} of {len(questions)}",
        )
        with st.form(
            f"quiz_question_form_{quiz_state['quiz_id']}_"
            f"{st.session_state.get('quiz_attempt_id', 'initial')}_{question_index}"
        ):
            with st.container(border=True):
                st.markdown(f"**{question_index + 1}. {question['question']}**")
                st.caption(f"Source: {question['source']}")
                answer = st.radio(
                    "Choose one",
                    question["options"],
                    key=(
                        f"quiz_answer_{st.session_state.get('quiz_attempt_id', 'initial')}_"
                        f"{question_index}"
                    ),
                    index=None,
                    label_visibility="collapsed",
                )
            submitted = st.form_submit_button(
                "Submit quiz" if question_index == len(questions) - 1 else "Next question",
                type="primary",
            )
        if submitted:
            if answer is None:
                st.warning("Choose an answer before continuing.")
            else:
                answers = list(st.session_state.get("quiz_answers", [None] * len(questions)))
                answers[question_index] = answer
                st.session_state.quiz_answers = answers
                if question_index < len(questions) - 1:
                    st.session_state.quiz_question_index = question_index + 1
                    st.rerun()
                else:
                    result = evaluate_quiz(questions, answers)
                    st.session_state.quiz_result = result
                    attempt = {
                        "timestamp": datetime.now()
                        .astimezone()
                        .isoformat(timespec="minutes"),
                        "source": quiz_state["source"],
                        "document_id": quiz_state["document_id"],
                        "language": quiz_state.get("language", "Simple English"),
                        **result,
                    }
                    save_quiz_attempt(attempt)
                    st.session_state.quiz_history = load_quiz_attempts()
                    st.rerun()
        result = st.session_state.quiz_result
        if result:
            st.success(
                f"You scored {result['score']} out of {result['total']} "
                f"({result['percentage']}%)."
            )
            for index, detail in enumerate(result["details"], start=1):
                st.markdown(
                    f"**{index}. {'✅ Correct' if detail['correct'] else '↻ Review this one'}**"
                )
                st.write(f"Your answer: **{detail['selected']}**")
                if not detail["correct"]:
                    st.write(f"Correct answer: **{detail['answer']}**")
                st.caption(detail["explanation"])
                st.caption(f"Source: {detail['source']}")
            if st.button("Retake quiz", key="retake_current_quiz"):
                st.session_state.quiz_result = None
                st.session_state.quiz_question_index = 0
                st.session_state.quiz_answers = [None] * len(questions)
                st.session_state.quiz_attempt_id = str(uuid.uuid4())
                st.rerun()
    render_quiz_attempt_history()
    show_key_warning()


def render_quiz_attempt_history() -> None:
    if st.session_state.quiz_history:
        st.subheader("Previous quiz results")
        for attempt_index, attempt in reversed(
            list(enumerate(st.session_state.quiz_history))
        ):
            with st.expander(
                f"{attempt['source']} · {attempt['score']}/{attempt['total']} "
                f"({attempt['percentage']}%) · {attempt['timestamp']}"
            ):
                for index, detail in enumerate(attempt["details"], start=1):
                    status = "Correct" if detail["correct"] else "Incorrect"
                    st.markdown(f"**{index}. {status}: {detail['question']}**")
                    st.write(f"Your answer: {detail['selected'] or 'No answer'}")
                    if not detail["correct"]:
                        st.write(f"Correct answer: {detail['answer']}")
                    st.caption(f"Source: {detail['source']}")
                if st.button(
                    "Retake this quiz",
                    key=f"retake_saved_quiz_{attempt_index}",
                ):
                    if all(
                        detail.get("options")
                        for detail in attempt["details"]
                    ):
                        st.session_state.quiz = {
                            "questions": [
                                {
                                    key: detail[key]
                                    for key in (
                                        "question",
                                        "options",
                                        "answer",
                                        "explanation",
                                        "source",
                                        "topic",
                                    )
                                    if key in detail
                                }
                                for detail in attempt["details"]
                            ],
                            "source": attempt["source"],
                            "document_id": attempt["document_id"],
                            "quiz_id": str(uuid.uuid4()),
                            "language": attempt.get(
                                "language", st.session_state.tutor_language
                            ),
                        }
                        st.session_state.quiz_show_all = True
                        st.session_state.quiz_result = None
                        st.session_state.quiz_question_index = 0
                        st.session_state.quiz_answers = [
                            None
                        ] * len(attempt["details"])
                        st.session_state.quiz_attempt_id = str(uuid.uuid4())
                        st.rerun()
                    st.warning("This saved attempt does not include a retakeable question set.")


def render_quiz_dashboard() -> None:
    attempts = st.session_state.quiz_history
    st.subheader("Quiz performance")
    if not attempts:
        st.info("Your quiz scores and topic insights will appear here after your first attempt.")
        return
    average = round(
        sum(attempt["percentage"] for attempt in attempts) / len(attempts)
    )
    best = max(attempt["percentage"] for attempt in attempts)
    correct = sum(attempt["score"] for attempt in attempts)
    total = sum(attempt["total"] for attempt in attempts)
    metric_columns = st.columns(4)
    metric_columns[0].metric("Attempts", len(attempts))
    metric_columns[1].metric("Average score", f"{average}%")
    metric_columns[2].metric("Best score", f"{best}%")
    metric_columns[3].metric("Correct answers", f"{correct}/{total}")

    st.caption("Score trend")
    st.line_chart(
        {"Score (%)": [attempt["percentage"] for attempt in attempts]},
        height=220,
    )
    weak_topics = Counter(
        detail.get("topic", "General")
        for attempt in attempts
        for detail in attempt["details"]
        if not detail["correct"]
    )
    if weak_topics:
        st.caption("Topics to review")
        topic_counts = sorted(
            weak_topics.items(), key=lambda item: (-item[1], item[0])
        )
        st.bar_chart(
            [
                {"Topic": topic, "Incorrect answers": count}
                for topic, count in topic_counts
            ],
            x="Topic",
            y="Incorrect answers",
            height=220,
        )
        st.dataframe(
            [
                {"Topic": topic, "Incorrect answers": count}
                for topic, count in topic_counts
            ],
            hide_index=True,
            use_container_width=True,
        )


def render_notes() -> None:
    page_heading("MAKE IT STICK", "Study notes", "Generate concise, document-grounded notes you can keep for revision.")
    api_key = configured_api_key()
    manager = manager_for_key(api_key) if api_key else None
    docs = available_documents(manager)
    if not docs:
        st.info("Upload and process a PDF before generating notes.")
        show_key_warning()
        return
    options = {
        f"{item['name']} · {item['sha256'][:8]}": item for item in docs
    }
    selected_label = st.selectbox("Study material", list(options), key="notes_document")
    style = st.selectbox("Notes format", ["Revision notes", "Short summary", "Important points"])
    notes_key = (
        options[selected_label]["sha256"],
        style,
        st.session_state.tutor_language,
    )
    if st.session_state.get("notes_key") != notes_key:
        st.session_state.notes = ""
        st.session_state.notes_key = notes_key
    if st.button("Generate notes", type="primary"):
        try:
            with st.spinner("Reading your material and preparing notes…"):
                selected = options[selected_label]
                source_docs = manager.documents_for_source(selected["sha256"])
                st.session_state.notes = generate_notes(
                    source_docs,
                    api_key,
                    style,
                    language=st.session_state.tutor_language,
                )
        except Exception as exc:
            show_operation_error("Notes generation failed", exc)
    if st.session_state.notes:
        with st.container(border=True):
            st.markdown(st.session_state.notes)
        st.download_button(
            "Download notes (.txt)",
            data=st.session_state.notes.encode("utf-8"),
            file_name="study-notes.txt",
            mime="text/plain",
        )
        try:
            selected_name = options[selected_label]["name"]
            pdf_data = notes_pdf(st.session_state.notes, f"{style} · {selected_name}")
            st.download_button(
                "Download notes (.pdf)",
                data=pdf_data,
                file_name="study-notes.pdf",
                mime="application/pdf",
            )
        except Exception as exc:
            st.error(f"Could not prepare the PDF download: {exc}")
    show_key_warning()


def render_history() -> None:
    page_heading("YOUR STUDY TRAIL", "Chat history", "Reopen saved conversations, review cited answers, or clear your chat history.")
    ensure_active_chat()
    sessions = list_chat_sessions()
    if not sessions:
        st.info("Your conversations will appear here after your first chat with the tutor.")
        return
    session_options = {
        (
            f"{session['title']} · {session['updated_at']} · "
            f"{session['exchange_count']} messages"
        ): session
        for session in sessions
    }
    active_id = st.session_state.active_chat_id
    current_label = next(
        (
            label
            for label, session in session_options.items()
            if session["session_id"] == active_id
        ),
        next(iter(session_options)),
    )
    selected_label = st.selectbox(
        "Previous conversations",
        list(session_options),
        index=list(session_options).index(current_label),
        key="chat_history_selection",
    )
    selected_session = session_options[selected_label]
    open_column, clear_column = st.columns(2)
    if open_column.button("Open conversation", type="primary"):
        activate_chat(selected_session)
        st.rerun()
    if clear_column.button("Clear chat history", type="secondary"):
        st.session_state.confirm_clear_chat_history = True
    if st.session_state.get("confirm_clear_chat_history"):
        st.warning("This permanently removes all saved chat conversations.")
        confirm_column, cancel_column = st.columns(2)
        if confirm_column.button("Confirm clear history", type="primary"):
            clear_chat_sessions()
            st.session_state.history = clear_history()
            st.session_state.active_chat_id = None
            st.session_state.language_chat_id = None
            st.session_state.confirm_clear_chat_history = False
            st.session_state.pending_chat_question = None
            st.session_state.pending_chat_error = None
            st.session_state.pending_chat_should_attempt = False
            st.rerun()
        if cancel_column.button("Cancel"):
            st.session_state.confirm_clear_chat_history = False
    if selected_session["session_id"] != active_id:
        return
    st.subheader(selected_session["title"])
    for entry in reversed(st.session_state.history):
        with st.container(border=True):
            st.caption(entry["timestamp"])
            st.markdown(f"**Question:** {entry['question']}")
            st.markdown(entry["answer"])
            render_citations(entry)


with st.sidebar:
    st.markdown(
        """
        <div class="brand-lockup">
          <div class="brand-mark">✦</div>
          <div>
            <div class="brand-name">ScholarAI</div>
            <div class="brand-tagline">YOUR PERSONAL STUDY TUTOR</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.markdown('<div class="sidebar-section-label">Workspace</div>', unsafe_allow_html=True)
    navigation_items = {
        "Dashboard": "Dashboard",
        "Upload Documents": "Upload Documents",
        "AI Chat Tutor": "AI Chat Tutor",
        "Quiz Generator": "Quiz Generator",
        "Study Notes": "Study Notes",
        "Chat History": "Chat History",
        "AI Flashcards": "AI Flashcards",
        "My Learning Progress": "My Learning Progress",
        "AI Study Planner": "AI Study Planner",
        "AI Mock Interview": "AI Mock Interview",
        "AI Coding Practice": "AI Coding Practice",
    }
    selected_navigation_item = st.radio(
        "Navigation",
        list(navigation_items),
        label_visibility="collapsed",
    )
    selected_page = navigation_items[selected_navigation_item]
    st.markdown("---")
    st.markdown("<div class='sidebar-note'>Learn at your pace.<br/>Understand it for real.</div>", unsafe_allow_html=True)

page_handlers = {
    "Dashboard": render_dashboard,
    "Upload Documents": render_upload,
    "AI Chat Tutor": render_chat,
    "Quiz Generator": render_quiz,
    "Study Notes": render_notes,
    "Chat History": render_history,
    "AI Flashcards": render_flashcards,
    "My Learning Progress": render_learning_progress,
    "AI Study Planner": render_study_planner,
    "AI Mock Interview": render_ai_mock_interview,
    "AI Coding Practice": render_ai_coding_practice,
}
page_handlers[selected_page]()
