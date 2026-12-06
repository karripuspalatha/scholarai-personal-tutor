"""Google Gemini embedding client factory."""

from functools import partial

from langchain_google_genai import GoogleGenerativeAIEmbeddings

from config import GEMINI_EMBEDDING_MODEL, GEMINI_REQUEST_TIMEOUT_SECONDS


def create_embeddings(api_key: str) -> GoogleGenerativeAIEmbeddings:
    if not api_key.strip():
        raise ValueError(
            "Gemini API key is missing. Add GEMINI_API_KEY to your .env file."
        )
    embeddings = GoogleGenerativeAIEmbeddings(
        model=GEMINI_EMBEDDING_MODEL,
        google_api_key=api_key.strip(),
    )
    for method_name in ("embed_content", "batch_embed_contents"):
        method = getattr(embeddings.client, method_name)
        setattr(
            embeddings.client,
            method_name,
            partial(
                method,
                retry=None,
                timeout=GEMINI_REQUEST_TIMEOUT_SECONDS,
            ),
        )
    return embeddings
