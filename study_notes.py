"""Grounded study notes and downloadable exports."""

from io import BytesIO
from xml.sax.saxutils import escape

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.documents import Document
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

from config import GEMINI_CHAT_MODEL, GEMINI_REQUEST_TIMEOUT_SECONDS
from gemini_errors import as_gemini_request_error


def generate_notes(
    documents: list[Document],
    api_key: str,
    style: str,
    language: str = "Simple English",
) -> str:
    if not documents:
        raise ValueError("No text was retrieved from the selected study material.")
    if not api_key.strip():
        raise ValueError("Gemini API key is missing. Add GEMINI_API_KEY to your .env file.")
    if style not in {"Revision notes", "Short summary", "Important points"}:
        raise ValueError("Select a supported notes format.")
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
    content = "\n\n".join(
        f"[{doc.metadata.get('source', 'Study material')}, "
        f"page {doc.metadata.get('page', '?')}]\n{doc.page_content}"
        for doc in documents
    )
    prompt = f"""Create {style.lower()} for a student using only the material
below. Write in {language_instructions[language]}. Be accurate, clear, and useful
for revision. Keep it beginner-friendly and explain difficult technical terms
with simple examples. Use headings and concise bullet points. Do not invent
details. If the material is insufficient, say so. Do not translate or modify the
source material itself.

STUDY MATERIAL:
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
    if not isinstance(response.content, str) or not response.content.strip():
        raise RuntimeError("Gemini returned empty study notes.")
    return response.content.strip()


def notes_pdf(notes: str, title: str = "Study Notes") -> bytes:
    output = BytesIO()
    document = SimpleDocTemplate(
        output,
        pagesize=letter,
        rightMargin=0.75 * inch,
        leftMargin=0.75 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.75 * inch,
        title=title,
    )
    styles = getSampleStyleSheet()
    story = [Paragraph(escape(title), styles["Title"]), Spacer(1, 12)]
    for paragraph in notes.splitlines():
        line = paragraph.strip()
        if not line:
            story.append(Spacer(1, 6))
        else:
            story.append(Paragraph(escape(line), styles["BodyText"]))
            story.append(Spacer(1, 5))
    document.build(story)
    return output.getvalue()
