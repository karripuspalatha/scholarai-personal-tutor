"""Grounded flashcard generation from indexed PDF passages."""

import json
import re
from typing import Any

from langchain_core.documents import Document
from langchain_google_genai import ChatGoogleGenerativeAI

from config import GEMINI_CHAT_MODEL, GEMINI_REQUEST_TIMEOUT_SECONDS
from gemini_errors import as_gemini_request_error
from utils import unique_sources

LANGUAGE_INSTRUCTIONS = {
    "Simple English": "simple, beginner-friendly English",
    "Telugu": "beginner-friendly Telugu",
    "Telugu + English (Tanglish)": (
        "beginner-friendly Telugu written using English letters and mixed "
        "with simple English (Tanglish)"
    ),
}
DIFFICULTIES = {"Easy", "Medium", "Hard"}


class FlashcardGenerationError(RuntimeError):
    """Raised when Gemini returns unusable flashcard data."""


def _parse_json(text: str) -> dict[str, Any]:
    candidate = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        text.strip(),
        flags=re.IGNORECASE,
    )
    try:
        payload = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise FlashcardGenerationError(
            "Gemini returned invalid flashcard data. Please retry."
        ) from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("cards"), list):
        raise FlashcardGenerationError(
            "Gemini returned flashcards with an invalid structure."
        )
    return payload


def generate_flashcards(
    documents: list[Document],
    api_key: str,
    card_count: int = 10,
    difficulty: str = "Medium",
    language: str = "Simple English",
) -> list[dict[str, Any]]:
    if not documents:
        raise ValueError("No indexed PDF passages were found for flashcards.")
    if not api_key.strip():
        raise ValueError(
            "Gemini API key is missing. Add GEMINI_API_KEY to your .env file."
        )
    if not 1 <= card_count <= 20:
        raise ValueError("Choose between 1 and 20 flashcards.")
    if difficulty not in DIFFICULTIES:
        raise ValueError("Choose Easy, Medium, or Hard difficulty.")
    if language not in LANGUAGE_INSTRUCTIONS:
        raise ValueError("Choose English, Telugu, or Telugu + English (Tanglish).")

    material = "\n\n".join(
        f"[{document.metadata.get('source', 'Study material')}, "
        f"page {document.metadata.get('page', '?')}]\n{document.page_content}"
        for document in documents
    )
    valid_sources = unique_sources([document.metadata for document in documents])
    prompt = f"""Create exactly {card_count} study flashcards from only the PDF
passages below. Set the difficulty to {difficulty}. Write each question and
answer in {LANGUAGE_INSTRUCTIONS[language]}; make the explanations beginner
friendly and explain technical terms with simple examples. Each card should
teach one fact or concept and have a concise, accurate answer. Add a short topic.
Return only valid JSON with this shape:
{{"cards":[{{"question":"...","answer":"...","topic":"...",
"source":"filename, page N"}}]}}
Each source must exactly match one item in this list:
{json.dumps(valid_sources, ensure_ascii=False)}
Do not include markdown or facts unsupported by the supplied PDF passages.

PDF PASSAGES:
{material}
"""
    model = ChatGoogleGenerativeAI(
        model=GEMINI_CHAT_MODEL,
        google_api_key=api_key,
        temperature=0.2,
        timeout=GEMINI_REQUEST_TIMEOUT_SECONDS,
        max_retries=0,
    )
    try:
        response = model.invoke(prompt)
    except Exception as exc:
        mapped_error = as_gemini_request_error(exc)
        if mapped_error is None:
            raise
        raise mapped_error from exc
    if not isinstance(response.content, str):
        raise FlashcardGenerationError("Gemini returned unreadable flashcards.")

    cards = _parse_json(response.content)["cards"]
    if len(cards) != card_count:
        raise FlashcardGenerationError(
            f"Expected {card_count} flashcards but received {len(cards)}."
        )
    validated_cards: list[dict[str, Any]] = []
    for index, card in enumerate(cards, start=1):
        if (
            not isinstance(card, dict)
            or not isinstance(card.get("question"), str)
            or not card["question"].strip()
            or not isinstance(card.get("answer"), str)
            or not card["answer"].strip()
            or not isinstance(card.get("topic"), str)
            or not card["topic"].strip()
        ):
            raise FlashcardGenerationError(
                f"Flashcard {index} is missing a question, answer, or topic."
            )
        source = card.get("source")
        if source not in valid_sources:
            raise FlashcardGenerationError(
                f"Flashcard {index} cited a source that wasn't in the supplied material."
            )
        source_name, _, page_text = source.rpartition(", page ")
        try:
            page = int(page_text)
        except ValueError:
            source_name, page = source, None
        validated_cards.append(
            {
                "question": card["question"].strip(),
                "answer": card["answer"].strip(),
                "topic": card["topic"].strip(),
                "source": source_name,
                "page": page,
            }
        )
    return validated_cards
