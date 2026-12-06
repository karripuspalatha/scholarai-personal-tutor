"""Session-scoped chat history helpers."""

from datetime import datetime


def add_exchange(
    history: list[dict],
    question: str,
    answer: str,
    *,
    sources: list[str] | None = None,
    citations: list[dict] | None = None,
    language: str = "Simple English",
) -> list[dict]:
    return history + [
        {
            "question": question,
            "answer": answer,
            "sources": sources or [],
            "citations": citations or [],
            "language": language,
            "timestamp": datetime.now().astimezone().isoformat(timespec="minutes"),
        }
    ]


def clear_history() -> list[dict]:
    return []
