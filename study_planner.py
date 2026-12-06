"""Grounded study-plan generation and PDF topic discovery."""

import json
import re
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, time
from typing import Any

from langchain_core.documents import Document
from langchain_google_genai import ChatGoogleGenerativeAI

from config import GEMINI_CHAT_MODEL, GEMINI_REQUEST_TIMEOUT_SECONDS
from gemini_errors import as_gemini_request_error
from flashcard_generator import LANGUAGE_INSTRUCTIONS

TASK_TYPE_NAMES = {
    "study": "Study",
    "study session": "Study",
    "revision": "Revision",
    "revision session": "Revision",
    "practice quiz": "Practice Quiz",
    "quiz": "Practice Quiz",
}
_HEADING_PREFIX = re.compile(
    r"^(?:chapter|unit|section|topic)\s+(?:\d+(?:\.\d+)*\s*)?[:.)-]?\s*",
    flags=re.IGNORECASE,
)
_NUMBERED_HEADING = re.compile(r"^\d+(?:\.\d+)*[.)-]\s+\S")
_STRUCTURAL_HEADINGS = {"definition", "syntax", "example", "result", "important point"}
_SQL_STATEMENT_START = re.compile(
    r"^(?:SELECT|FROM|WHERE|GROUP\s+BY|HAVING|ORDER\s+BY|LIMIT|OFFSET)\b",
    flags=re.IGNORECASE,
)
_SQL_HEADING = re.compile(
    r"^(?:SELECT|FROM|WHERE|GROUP\s+BY|HAVING|ORDER\s+BY|LIMIT|OFFSET)"
    r"(?:\s+CLAUSE)?$",
    flags=re.IGNORECASE,
)


class StudyPlanGenerationError(RuntimeError):
    """Raised when Gemini returns an unusable study timetable."""


@dataclass(frozen=True)
class _PageText:
    source: str
    document_id: str | None
    page: int | None
    content: str


@dataclass(frozen=True)
class _TopicMaterial:
    label: str
    source: str
    document_id: str | None
    pages: tuple[int, ...]
    content: str


def _topic_heading(raw_line: str) -> str | None:
    line = re.sub(r"\s+", " ", raw_line).strip(" \t#*-")
    if not line or len(line) > 90 or len(line.split()) > 12:
        return None

    numbered = bool(_NUMBERED_HEADING.match(raw_line.strip()))
    normalized = _HEADING_PREFIX.sub("", line).strip(" .:-")
    normalized = _NUMBERED_HEADING.sub("", normalized).strip()
    words = normalized.split()
    alpha = [character for character in normalized if character.isalpha()]
    if not alpha or len(alpha) < 3:
        return None
    if any(character.isdigit() for character in normalized) and not numbered:
        return None
    if _SQL_STATEMENT_START.match(normalized) and not (
        _SQL_HEADING.fullmatch(normalized) or normalized.istitle()
    ):
        return None

    uppercase_ratio = sum(character.isupper() for character in alpha) / len(alpha)
    looks_like_heading = (
        raw_line.strip().startswith("#")
        or bool(_HEADING_PREFIX.match(line))
        or numbered
        or bool(_SQL_HEADING.fullmatch(normalized))
        or line.endswith(":")
        or (uppercase_ratio > 0.75 and len(words) <= 10)
        or (
            normalized.istitle()
            and not normalized.endswith((".", "?", "!", ";"))
        )
    )
    return normalized if looks_like_heading else None


def _page_texts(documents: Sequence[Document]) -> list[_PageText]:
    grouped: OrderedDict[
        tuple[str, str | None, int | None],
        list[tuple[int, int | None, str]],
    ] = OrderedDict()
    for ordinal, document in enumerate(documents):
        source = str(document.metadata.get("source") or "Uploaded PDF").strip()
        raw_document_id = document.metadata.get("document_id")
        document_id = (
            str(raw_document_id).strip()
            if raw_document_id is not None and str(raw_document_id).strip()
            else None
        )
        raw_page = document.metadata.get("page")
        page = raw_page if isinstance(raw_page, int) and not isinstance(raw_page, bool) else None
        raw_start = document.metadata.get("start_index")
        start = raw_start if isinstance(raw_start, int) and not isinstance(raw_start, bool) else None
        grouped.setdefault((source, document_id, page), []).append(
            (ordinal, start, document.page_content)
        )

    pages: list[_PageText] = []
    for (source, document_id, page), chunks in grouped.items():
        chunks.sort(key=lambda item: item[1] if item[1] is not None else item[0])
        content = chunks[0][2]
        for _, start, chunk in chunks[1:]:
            if start is None or start > len(content):
                content += "\n" + chunk
                continue
            overlap = len(content) - start
            if (
                0 <= overlap <= len(chunk)
                and content[start : start + overlap] == chunk[:overlap]
            ):
                content += chunk[overlap:]
            else:
                content += "\n" + chunk
        pages.append(_PageText(source, document_id, page, content))
    return pages


def _topic_materials(documents: Sequence[Document]) -> list[_TopicMaterial]:
    source_groups: OrderedDict[
        tuple[str, str | None], list[_PageText]
    ] = OrderedDict()
    for page in _page_texts(documents):
        source_groups.setdefault((page.source, page.document_id), []).append(page)

    source_id_counts: dict[str, set[str | None]] = {}
    for source, document_id in source_groups:
        source_id_counts.setdefault(source.casefold(), set()).add(document_id)

    materials: OrderedDict[str, _TopicMaterial] = OrderedDict()

    def add_material(
        name: str,
        source: str,
        document_id: str | None,
        pages: set[int],
        content: str,
    ) -> None:
        text = content.strip()
        if not text:
            return
        suffix = (
            f" · {document_id[:8]}"
            if len(source_id_counts[source.casefold()]) > 1 and document_id
            else ""
        )
        label = f"{name} · {source}{suffix}"
        key = label.casefold()
        existing = materials.get(key)
        if existing is None:
            materials[key] = _TopicMaterial(
                label, source, document_id, tuple(sorted(pages)), text
            )
            return
        combined_pages = tuple(sorted(set(existing.pages) | pages))
        materials[key] = _TopicMaterial(
            existing.label,
            existing.source,
            existing.document_id,
            combined_pages,
            f"{existing.content}\n\n{text}",
        )

    for (source, document_id), pages in source_groups.items():
        sections: list[tuple[str, set[int], str]] = []
        current_name: str | None = None
        current_pages: set[int] = set()
        current_lines: list[str] = []

        def finish_section() -> None:
            if current_name is not None:
                sections.append(
                    (current_name, current_pages.copy(), "\n".join(current_lines))
                )

        for page in pages:
            for raw_line in page.content.splitlines():
                heading = _topic_heading(raw_line)
                if heading is not None:
                    heading_key = heading.casefold()
                    if heading_key in _STRUCTURAL_HEADINGS and current_name is not None:
                        current_lines.append(raw_line.strip())
                        if page.page is not None:
                            current_pages.add(page.page)
                        continue
                    if heading_key in _STRUCTURAL_HEADINGS and heading_key != "definition":
                        continue
                    finish_section()
                    current_name = heading
                    current_pages = {page.page} if page.page is not None else set()
                    current_lines = []
                elif current_name is not None:
                    current_lines.append(raw_line)
                    if page.page is not None:
                        current_pages.add(page.page)
        finish_section()

        for name, section_pages, content in sections:
            add_material(name, source, document_id, section_pages, content)

        if not any(
            name.casefold() == "main concepts"
            for name, _, _ in sections
        ):
            overview = next(
                (section for section in sections if section[0].casefold() == "definition"),
                sections[0] if sections else None,
            )
            if overview is not None:
                add_material(
                    "Main concepts",
                    source,
                    document_id,
                    overview[1],
                    overview[2],
                )
            else:
                add_material(
                    "Main concepts",
                    source,
                    document_id,
                    {page.page for page in pages if page.page is not None},
                    "\n\n".join(page.content for page in pages),
                )

    return list(materials.values())[:40]


def extract_topic_options(documents: Sequence[Document]) -> list[str]:
    return [material.label for material in _topic_materials(documents)]


def _parse_plan_json(text: str) -> dict[str, Any]:
    candidate = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        text.strip(),
        flags=re.IGNORECASE,
    )
    try:
        payload = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise StudyPlanGenerationError(
            "Gemini returned invalid study-plan data. Please retry."
        ) from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("tasks"), list):
        raise StudyPlanGenerationError(
            "Gemini returned a study plan with an invalid structure."
        )
    return payload


def generate_study_plan(
    documents: list[Document],
    api_key: str,
    goal: str,
    target_date: date,
    daily_hours: float,
    topics: list[str],
    language: str = "Simple English",
) -> list[dict[str, Any]]:
    if not documents:
        raise ValueError("Select at least one uploaded PDF with indexed text.")
    if not api_key.strip():
        raise ValueError(
            "Gemini API key is missing. Add GEMINI_API_KEY to your .env file."
        )
    if not isinstance(goal, str) or not 8 <= len(goal.strip()) <= 500:
        raise ValueError("Describe a learning goal using 8 to 500 characters.")
    if not isinstance(target_date, date) or isinstance(target_date, datetime):
        raise ValueError("Choose a valid target completion date.")
    days_to_target = (target_date - date.today()).days
    if not 1 <= days_to_target <= 60:
        raise ValueError("Choose a target date between tomorrow and 60 days from now.")
    if not 0.5 <= daily_hours <= 12:
        raise ValueError("Choose between 0.5 and 12 available study hours per day.")
    if not topics or len(topics) > 20 or any(not topic.strip() for topic in topics):
        raise ValueError("Select between 1 and 20 study topics from your PDFs.")
    if language not in LANGUAGE_INSTRUCTIONS:
        raise ValueError("Choose English, Telugu, or Telugu + English (Tanglish).")

    available_materials = {
        material.label.casefold(): material for material in _topic_materials(documents)
    }
    selected_materials: list[_TopicMaterial] = []
    for topic in topics:
        material = available_materials.get(topic.strip().casefold())
        if material is None:
            raise StudyPlanGenerationError(
                f"The selected topic {topic!r} is no longer available in these PDFs. "
                "Refresh the topic selection and try again."
            )
        selected_materials.append(material)

    content = "\n\n".join(
        f"SELECTED TOPIC: {material.label}\n"
        f"SOURCE PDF: {material.source}\n"
        f"SOURCE PAGE(S): {', '.join(map(str, material.pages)) or 'not recorded'}\n"
        f"SELECTED TOPIC MATERIAL:\n{material.content}"
        for material in selected_materials
    )
    canonical_topics = [material.label for material in selected_materials]
    prompt = f"""Create a personalized daily study timetable using only the PDF
material below. Learning goal: {goal.strip()}
Plan every day from {date.today().isoformat()} through {target_date.isoformat()}
(inclusive). The learner has {daily_hours:g} hours available per day. Include
Study, Revision, and Practice Quiz sessions across the plan. Schedule one or
more sessions on every date; each day must stay within the available time, and
sessions must not overlap. Use only these selected topic excerpts; do not use
other sections from the PDFs. Use only these selected topics and copy each topic
label exactly: {json.dumps(canonical_topics, ensure_ascii=False)}
Write task descriptions in {LANGUAGE_INSTRUCTIONS[language]}. Keep them concrete,
beginner-friendly, and based on the provided materials. Do not add related but
unselected SQL clauses or topics. When content is insufficient for a new subject,
reuse the selected material for revision and practice rather than adding topics.
Do not invent PDF facts, page numbers, or source references.
Return only valid JSON with this shape:
{{"tasks":[{{"date":"YYYY-MM-DD","start_time":"HH:MM",
"duration_minutes":30,"type":"Study","topic":"exact selected topic",
"description":"..."}}, ...]}}
Task types must be Study, Revision, or Practice Quiz. Durations must be positive
whole minutes. Include all three task types at least once.

PDF MATERIAL:
{content}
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
        raise StudyPlanGenerationError("Gemini returned an unreadable study plan.")

    raw_tasks = _parse_plan_json(response.content)["tasks"]
    if not raw_tasks:
        raise StudyPlanGenerationError("Gemini returned an empty study plan.")
    material_by_topic = {
        material.label.casefold(): material for material in selected_materials
    }
    allowed_topics = {
        topic.casefold(): material_by_topic[topic.casefold()].label
        for topic in canonical_topics
    }
    start_date = date.today()
    daily_minutes: dict[date, int] = {}
    daily_slots: dict[date, list[tuple[int, int]]] = {}
    covered_dates: set[date] = set()
    covered_types: set[str] = set()
    validated_tasks: list[dict[str, Any]] = []
    for index, task in enumerate(raw_tasks, start=1):
        if not isinstance(task, dict):
            raise StudyPlanGenerationError(f"Study task {index} is not valid.")
        try:
            task_date = date.fromisoformat(str(task.get("date", "")))
            start_time = time.fromisoformat(str(task.get("start_time", "")))
        except ValueError as exc:
            raise StudyPlanGenerationError(
                f"Study task {index} has an invalid date or start time."
            ) from exc
        if not start_date <= task_date <= target_date:
            raise StudyPlanGenerationError(
                f"Study task {index} is outside the chosen plan dates."
            )
        duration_value = task.get("duration_minutes")
        if isinstance(duration_value, bool) or not isinstance(duration_value, int):
            raise StudyPlanGenerationError(
                f"Study task {index} has an invalid duration."
            )
        duration = duration_value
        if not 10 <= duration <= 240:
            raise StudyPlanGenerationError(
                f"Study task {index} must be between 10 and 240 minutes."
            )
        task_type = TASK_TYPE_NAMES.get(str(task.get("type", "")).strip().casefold())
        if task_type is None:
            raise StudyPlanGenerationError(
                f"Study task {index} has an unsupported session type."
            )
        topic = allowed_topics.get(str(task.get("topic", "")).strip().casefold())
        description = task.get("description")
        if topic is None or not isinstance(description, str) or not description.strip():
            raise StudyPlanGenerationError(
                f"Study task {index} needs a selected topic and a description."
            )
        start_minute = start_time.hour * 60 + start_time.minute
        end_minute = start_minute + duration
        if end_minute > 24 * 60:
            raise StudyPlanGenerationError(
                f"Study task {index} extends past midnight."
            )
        daily_minutes[task_date] = daily_minutes.get(task_date, 0) + duration
        daily_slots.setdefault(task_date, []).append((start_minute, end_minute))
        covered_dates.add(task_date)
        covered_types.add(task_type)
        validated_tasks.append(
            {
                "date": task_date.isoformat(),
                "start_time": start_time.strftime("%H:%M"),
                "duration_minutes": duration,
                "type": task_type,
                "topic": topic,
                "description": description.strip(),
                "source_name": material_by_topic[topic.casefold()].source,
                "source_document_id": material_by_topic[
                    topic.casefold()
                ].document_id,
                "source_pages": list(
                    material_by_topic[topic.casefold()].pages
                ),
            }
        )

    available_minutes = int(daily_hours * 60)
    for task_date, total_minutes in daily_minutes.items():
        if total_minutes > available_minutes:
            raise StudyPlanGenerationError(
                f"Gemini scheduled more than {daily_hours:g} hours on "
                f"{task_date.isoformat()}."
            )
        slots = sorted(daily_slots[task_date])
        if any(previous[1] > current[0] for previous, current in zip(slots, slots[1:])):
            raise StudyPlanGenerationError(
                f"Gemini scheduled overlapping sessions on {task_date.isoformat()}."
            )
    expected_dates = {
        date.fromordinal(start_date.toordinal() + offset)
        for offset in range(days_to_target + 1)
    }
    if covered_dates != expected_dates:
        raise StudyPlanGenerationError(
            "Gemini did not schedule every date in the selected study period."
        )
    if covered_types != set(TASK_TYPE_NAMES.values()):
        raise StudyPlanGenerationError(
            "The plan must include study, revision, and practice quiz sessions."
        )
    return validated_tasks
