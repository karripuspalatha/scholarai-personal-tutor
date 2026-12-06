"""Grounded quiz generation and response validation."""

import json
import re
from typing import Sequence

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.documents import Document

from config import GEMINI_CHAT_MODEL, GEMINI_REQUEST_TIMEOUT_SECONDS
from gemini_errors import as_gemini_request_error
from utils import unique_sources


class QuizGenerationError(RuntimeError):
    pass


def evaluate_quiz(questions: Sequence[dict], answers: Sequence[str | None]) -> dict:
    if len(questions) != len(answers):
        raise ValueError("The number of answers does not match the quiz.")
    details = [
        {
            "question": question["question"],
            "selected": answer,
            "answer": question["answer"],
            "correct": answer == question["answer"],
            "explanation": question.get("explanation", ""),
            "source": question.get("source", ""),
            "topic": question.get("topic", "General"),
            "options": list(question.get("options", [])),
        }
        for question, answer in zip(questions, answers)
    ]
    score = sum(item["correct"] for item in details)
    total = len(details)
    return {
        "score": score,
        "total": total,
        "percentage": round(score / total * 100) if total else 0,
        "details": details,
    }


def _parse_json(text: str) -> dict:
    candidate = text.strip()
    candidate = re.sub(r"^```(?:json)?\s*|\s*```$", "", candidate, flags=re.IGNORECASE)
    try:
        data = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise QuizGenerationError("Gemini returned invalid quiz data. Please retry.") from exc
    if not isinstance(data, dict) or not isinstance(data.get("questions"), list):
        raise QuizGenerationError("Gemini returned a quiz with an invalid structure.")
    return data


def generate_quiz(
    documents: list[Document],
    api_key: str,
    question_count: int = 5,
    language: str = "Simple English",
) -> list[dict]:
    if not documents:
        raise ValueError("No study material was found to create a quiz.")
    if not api_key.strip():
        raise ValueError("Gemini API key is missing. Add GEMINI_API_KEY to your .env file.")
    if not 1 <= question_count <= 15:
        raise ValueError("Choose between 1 and 15 questions.")
    language_instructions = {
        "Simple English": "simple, beginner-friendly English",
        "Telugu": "beginner-friendly Telugu",
        "Telugu + English (Tanglish)": (
            "beginner-friendly Telugu written using English letters and mixed "
            "with simple English (Tanglish)"
        ),
    }
    if language not in language_instructions:
        raise ValueError("Choose English, Telugu, or Telugu + English (Tanglish).")
    material = "\n\n".join(
        f"[{doc.metadata.get('source', 'Study material')}, "
        f"page {doc.metadata.get('page', '?')}]\n{doc.page_content}"
        for doc in documents
    )
    valid_sources = unique_sources([document.metadata for document in documents])
    prompt = f"""Create exactly {question_count} educational multiple-choice
questions using only the source material below. Write the question, options,
answer, topic, and explanation in {language_instructions[language]}. Keep them
beginner-friendly and explain difficult technical terms with simple examples.
Each must have exactly four distinct options, one unambiguous correct answer,
and a concise explanation. Add a short topic label for each question.
Return only valid JSON with this shape:
{{"questions":[{{"question":"...","options":["...","...","...","..."],
"answer":"exactly one option string","topic":"...",
"explanation":"...",
"source":"filename, page N"}}]}}
For each question, set source to exactly one item from this list:
{json.dumps(valid_sources)}
Do not include markdown or any facts unsupported by the source.

SOURCE MATERIAL:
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
        raise QuizGenerationError("Gemini returned an unreadable quiz.")
    payload = _parse_json(response.content)
    questions = payload["questions"]
    if len(questions) != question_count:
        raise QuizGenerationError(
            f"Expected {question_count} questions but received {len(questions)}."
        )
    for index, question in enumerate(questions, start=1):
        if not isinstance(question, dict):
            raise QuizGenerationError(f"Question {index} is not valid.")
        options = question.get("options")
        correct = question.get("answer")
        if (
            not isinstance(question.get("question"), str)
            or not question["question"].strip()
            or not isinstance(options, list)
            or len(options) != 4
            or any(not isinstance(option, str) or not option.strip() for option in options)
            or len(set(options)) != 4
            or correct not in options
            or not isinstance(question.get("explanation"), str)
            or not question["explanation"].strip()
        ):
            raise QuizGenerationError(f"Question {index} has invalid answer options.")
        if "topic" in question and (
            not isinstance(question["topic"], str) or not question["topic"].strip()
        ):
            raise QuizGenerationError(f"Question {index} has an invalid topic.")
        question.setdefault("topic", "General")
        if question.get("source") not in valid_sources:
            raise QuizGenerationError(
                f"Question {index} cited a source that wasn't in the supplied material."
            )
    return questions
