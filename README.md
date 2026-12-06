# ScholarAI — AI Educational Tutor
🚀 **Live Demo:** https://scholarai-personal-tutor.streamlit.app/


A Streamlit study assistant that indexes educational PDFs in a local FAISS vector store, retrieves relevant passages, and uses Google Gemini to answer questions, draft revision notes, and generate quizzes. Answers are instructed to use retrieved excerpts only; low-relevance questions receive an explicit “not found in the uploaded materials” response.

## Requirements

- Python 3.10 or later (Python 3.11+ is recommended; the installed Google client warns that Python 3.10.0 is outside its actively supported patch releases)
- A Google Gemini API key (needed for embeddings and AI features)
- Internet access when installing packages and calling the Gemini API

## Setup (Windows PowerShell)

```powershell
cd "C:\path\to\AI Educational Tutor Using RAG project"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

Open `.env` and set `GEMINI_API_KEY` to your own key from Google AI Studio. Keep `.env` private; it is excluded by `.gitignore`. The default chat model is `gemini-3.5-flash-lite`; you can override it, and the chunk/retrieval settings, in `.env`.

## Run

```powershell
streamlit run app.py --server.address 127.0.0.1
```

Streamlit opens the app in your browser. Upload one or more selectable-text PDFs, process them, then use AI Chat Tutor, Quiz Generator, Study Notes, AI Flashcards, or AI Study Planner. Chat follow-ups use recent exchanges in the selected conversation only to resolve references; factual answers still need support from retrieved PDF passages. Choose Simple English, Telugu, or Telugu + English (Tanglish) in AI Chat Tutor. The selected language is also used for newly generated study notes, quizzes, flashcards, and study plans. Open each answer's source citation to view its filename, page, and relevant passage.

Chat conversations, quiz attempts, flashcards, study plans, mock interview sessions, coding attempts, and learning activity are stored locally in `vectorstore/scholarai_history.sqlite3` and persist across application restarts. AI Chat Tutor can start a new conversation; Chat History can reopen conversations or clear them after confirmation. The Quiz Generator shows one question at a time, saves each submitted score, charts performance and weak topics, and lets you retake saved quizzes. AI Flashcards creates PDF-grounded cards with source page references, saves sets for later, and supports review tracking and TXT/PDF export. Telugu flashcard sets export as TXT because the installed PDF fonts do not render Telugu script correctly. My Learning Progress summarizes saved activity, quiz history, weak topics, and current plan completion. AI Study Planner creates a daily timetable for target dates within 60 days from selected indexed PDFs and saves task completion. AI Mock Interview provides Python, SQL, Java, JavaScript, HTML/CSS, and general technical practice with structured answer scoring, optional retrieved-PDF grounding, completed-session history, and feedback review. AI Coding Practice generates language- and difficulty-specific exercises, provides AI code review, and saves submitted attempts with reviewable code and feedback. SQL queries can run in an isolated, read-only SQLite process when the active Python/SQLite runtime exposes the required per-query resource limits; otherwise execution is disabled and the app clearly falls back to AI code review. Python, Java, and JavaScript submissions are not executed unless a secure runner is configured. The original PDF content is never translated or modified.
Try the included [sample biology PDF](./samples/sample_biology.pdf) to test upload and PDF extraction.

## Run tests

```powershell
python -m unittest discover -s tests -v
```

## How it works

1. Uploaded files are checked for a PDF signature and text content, then parsed page by page with PyPDF.
2. Text is split into overlapping chunks that retain source filename and page metadata.
3. Google Gemini embeddings are indexed in FAISS. The FAISS files and document manifest are stored under `vectorstore/`; original PDFs are stored under `uploads/`. Flashcards and plans read the selected source's existing indexed chunks locally; they do not issue a query-embedding request merely to populate topic choices.
4. Questions retrieve the most relevant chunks. If retrieval scores fall below the configured threshold, the app abstains instead of asking the language model to guess.
5. Otherwise Gemini receives only the retrieved excerpts and is instructed to answer with page citations. Quiz questions, study notes, flashcards, and study plans are generated from selected PDF chunks. AI Mock Interview retrieves passages only from PDFs selected for that session and derives displayed source/page references from stored metadata. Coding challenge generation and code review use the shared Gemini model configuration; submitted coding attempts and evaluations are saved in the shared SQLite history for later review. When available, SQL execution runs in a separate Python worker against an in-memory database with read-only query restrictions and time/resource limits. If required SQLite resource-limit APIs are missing, the app does not execute SQL; Python, Java, and JavaScript submissions are reviewed without execution unless isolated runtimes are configured.

PDF page text and chunking results are cached, and repeat document/query embeddings are reused. Gemini requests do not automatically retry quota failures; a chat question remains visible with retry guidance and a manual Retry button.

Scanned/image-only PDFs are not OCR-processed and are rejected with an actionable message. Uploaded files, index data, chat history, quiz history, and the API key remain server-side; deploy this single-user local app behind appropriate authentication before sharing it with multiple users. The bundled public Google Fonts stylesheet requires internet access; the app remains usable with system fonts if it cannot load.
