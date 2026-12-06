"""Safe user-facing handling for Gemini API failures."""

import math
import re
from collections.abc import Mapping
from datetime import timedelta

from google.api_core.exceptions import (
    DeadlineExceeded,
    GoogleAPICallError,
    InternalServerError,
    NotFound,
    PermissionDenied,
    ResourceExhausted,
    ServiceUnavailable,
    TooManyRequests,
    Unauthenticated,
)


class GeminiRequestError(RuntimeError):
    def __init__(self, message: str, retry_information: str | None = None) -> None:
        super().__init__(message)
        self.retry_information = retry_information


def _find_google_error(error: BaseException) -> GoogleAPICallError | None:
    current: BaseException | None = error
    visited: set[int] = set()
    while current is not None and id(current) not in visited:
        visited.add(id(current))
        if isinstance(current, GoogleAPICallError):
            return current
        current = current.__cause__ or current.__context__
    return None


def _find_retry_value(value: object, depth: int = 0) -> object | None:
    if depth > 5:
        return None
    retry_keys = (
        "retryDelay",
        "retry_delay",
        "retryAfter",
        "retry_after",
        "Retry-After",
    )
    if isinstance(value, Mapping):
        for key in retry_keys:
            if key in value:
                return value[key]
        for nested in value.values():
            found = _find_retry_value(nested, depth + 1)
            if found is not None:
                return found
    elif isinstance(value, (list, tuple)):
        for nested in value:
            found = _find_retry_value(nested, depth + 1)
            if found is not None:
                return found
    else:
        for key in ("retry_delay", "retryDelay", "retry_after", "retryAfter"):
            found = getattr(value, key, None)
            if found is not None:
                return found
    return None


def _duration_seconds(value: object) -> float | None:
    if isinstance(value, timedelta):
        return max(0.0, value.total_seconds())
    if isinstance(value, Mapping) and "seconds" in value:
        return max(
            0.0,
            float(value["seconds"]) + float(value.get("nanos", 0)) / 1_000_000_000,
        )
    if not isinstance(value, (str, bytes, int, float)) and hasattr(value, "seconds"):
        return max(
            0.0,
            float(value.seconds) + float(getattr(value, "nanos", 0)) / 1_000_000_000,
        )
    if isinstance(value, (int, float)):
        return max(0.0, float(value))
    if isinstance(value, str):
        match = re.fullmatch(
            r"\s*(\d+(?:\.\d+)?)\s*(ms|milliseconds?|s|secs?|seconds?|m|mins?|minutes?|h|hours?)?\s*",
            value,
            flags=re.IGNORECASE,
        )
        if not match:
            return None
        amount = float(match.group(1))
        unit = (match.group(2) or "s").lower()
        if unit in {"ms", "millisecond", "milliseconds"}:
            return amount / 1000
        if unit in {"m", "min", "mins", "minute", "minutes"}:
            return amount * 60
        if unit in {"h", "hour", "hours"}:
            return amount * 3600
        return amount
    return None


def _retry_information(error: GoogleAPICallError) -> str | None:
    retry_value = _find_retry_value(error.details)
    if retry_value is None:
        retry_value = _find_retry_value(error.errors)

    response = error.response
    headers = getattr(response, "headers", None)
    if retry_value is None and headers:
        retry_value = next(
            (
                value
                for key, value in headers.items()
                if key.lower() == "retry-after"
            ),
            None,
        )

    if retry_value is None:
        match = re.search(
            r"(?:retry\s+(?:after|in)|retryDelay)\s*[:=]?\s*"
            r"(\d+(?:\.\d+)?)\s*(ms|milliseconds?|s|secs?|seconds?|m|mins?|minutes?)\b",
            str(error),
            flags=re.IGNORECASE,
        )
        if match:
            retry_value = match.group(1) + match.group(2)

    if retry_value is None:
        return None
    seconds = _duration_seconds(retry_value)
    if seconds is not None:
        delay = max(1, math.ceil(seconds))
        unit = "second" if delay == 1 else "seconds"
        return f"Google suggests trying again in about {delay} {unit}."
    guidance = str(retry_value).replace("\r", " ").replace("\n", " ")[:160]
    return f"Google's Retry-After guidance: {guidance}"


def as_gemini_request_error(error: BaseException) -> GeminiRequestError | None:
    if isinstance(error, GeminiRequestError):
        return error
    api_error = _find_google_error(error)
    if api_error is None:
        return None

    if isinstance(api_error, (ResourceExhausted, TooManyRequests)):
        message = (
            "Daily AI usage limit reached. Please try again after your quota resets."
        )
    elif isinstance(api_error, DeadlineExceeded):
        message = (
            "Gemini took too long to respond. Please try again in a moment. "
            "Your previous chat messages are still available."
        )
    elif isinstance(api_error, Unauthenticated):
        message = "Gemini rejected the API key. Verify GEMINI_API_KEY in your .env file."
    elif isinstance(api_error, PermissionDenied):
        message = (
            "The Gemini API key is not authorized to use this model. Check the key's "
            "permissions and model access."
        )
    elif isinstance(api_error, NotFound):
        message = (
            "The configured Gemini model was not found. Check GEMINI_CHAT_MODEL "
            "in your .env file."
        )
    elif isinstance(api_error, (ServiceUnavailable, InternalServerError)):
        message = "Gemini is temporarily unavailable. Please try again shortly."
    else:
        message = (
            "Gemini could not complete the request. Check the API configuration "
            "and try again."
        )
    return GeminiRequestError(message, _retry_information(api_error))
