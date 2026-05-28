"""Thin async wrapper around the Groq SDK.

The wrapper exposes a single high-level operation — :meth:`GroqClient.chat_json`
— that issues a JSON-mode chat completion and returns the parsed object. The
parser is intentionally tolerant of the common ways LLMs deviate from strict
JSON output (wrapping the payload in ``` fences, prefixing it with prose,
returning a single object embedded inside a longer message). When the model
genuinely returns un-parseable garbage, the parser raises :class:`ValueError`,
which callers like :class:`app.services.enricher.EmotionalEnricher` translate
into a documented fallback rather than failing the whole pipeline.

Network and SDK errors surface as :class:`app.errors.ApiError` with code
``UPSTREAM_LLM_ERROR``. The Reflection Engine lets these propagate so the
``/chat/reflect`` route returns a 502; the enricher catches them and falls
back so a single flaky call does not abort an entire upload.

A :class:`GroqJsonClient` :class:`typing.Protocol` is defined alongside the
concrete client so services can depend on the small surface and tests can
swap in a ``FakeGroqClient`` without subclassing.
"""

from __future__ import annotations

import json
import logging
import re
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from app.config import get_settings
from app.errors import ApiError

if TYPE_CHECKING:  # pragma: no cover - import is only for type checking
    from groq import AsyncGroq

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Protocol — services depend on this, not on the concrete class.
# ---------------------------------------------------------------------------


@runtime_checkable
class GroqJsonClient(Protocol):
    """Minimal async surface needed by services that talk to Groq.

    Any object exposing this method — including the test ``FakeGroqClient`` —
    is acceptable wherever the enricher or reflector expect a Groq client.
    """

    async def chat_json(
        self,
        *,
        system: str,
        user: str,
        model: str | None = None,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        """Issue a JSON-mode chat completion and return the parsed object."""
        ...


# ---------------------------------------------------------------------------
# Tolerant JSON parsing
# ---------------------------------------------------------------------------


_FENCE_RE = re.compile(
    r"^\s*```(?:json|JSON)?\s*(?P<body>.*?)\s*```\s*$",
    re.DOTALL,
)


def _strip_code_fences(text: str) -> str:
    """Remove a single surrounding ``` block if present.

    Models occasionally wrap JSON in a markdown code fence even in JSON mode.
    We strip a single outer fence, preserving inner content verbatim.
    """
    match = _FENCE_RE.match(text)
    if match:
        return match.group("body")
    return text


def _extract_first_json_object(text: str) -> str | None:
    """Return the substring spanning the first balanced ``{...}`` block.

    The scan tracks string literals (with backslash escaping) so that braces
    appearing inside a JSON string do not affect depth tracking. Returns
    ``None`` when no balanced object is found.
    """
    depth = 0
    start = -1
    in_string = False
    escape = False
    for i, ch in enumerate(text):
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start >= 0:
                    return text[start : i + 1]
    return None


def parse_json_lenient(raw: str) -> dict[str, Any]:
    """Parse a Groq response body that *should* be a JSON object.

    Strategy, in order:

    1. ``json.loads`` on the raw text.
    2. Strip a single outer ``` fence and retry.
    3. Extract the first balanced ``{...}`` substring and parse that.

    Raises :class:`ValueError` when none of the above produce a JSON object.
    The caller decides whether to surface the error or apply a fallback.
    """
    if not raw or not raw.strip():
        raise ValueError("empty response from Groq")

    candidates: list[str] = [raw]
    cleaned = _strip_code_fences(raw)
    if cleaned is not raw:
        candidates.append(cleaned)
    extracted = _extract_first_json_object(cleaned)
    if extracted is not None and extracted not in candidates:
        candidates.append(extracted)

    last_err: json.JSONDecodeError | None = None
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError as e:
            last_err = e
            continue
        if isinstance(parsed, dict):
            return parsed
        # Parsed but wrong shape — keep trying other candidates before giving up.
        last_err = json.JSONDecodeError("expected JSON object", candidate, 0)

    if last_err is not None:
        raise ValueError(f"could not parse JSON from Groq response: {last_err.msg}")
    raise ValueError("could not parse JSON from Groq response")


# ---------------------------------------------------------------------------
# Concrete client
# ---------------------------------------------------------------------------


class GroqClient:
    """Thin async wrapper around ``groq.AsyncGroq`` with JSON-mode helper.

    Construction is lazy with respect to the Groq SDK: the ``groq`` package is
    imported inside ``__init__`` only when no explicit ``client`` is provided,
    which keeps the module importable in environments (notably unit tests with
    a ``FakeGroqClient``) where the SDK isn't installed.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        default_model: str | None = None,
        client: "AsyncGroq | None" = None,
    ) -> None:
        settings = get_settings()
        self._default_model = default_model or settings.groq_model
        if client is not None:
            self._client = client
            return
        try:
            from groq import AsyncGroq  # local import to keep module import-light
        except ImportError as e:  # pragma: no cover - exercised only without the SDK
            raise RuntimeError(
                "The 'groq' SDK is not installed. Run `pip install groq`."
            ) from e
        key = api_key or settings.groq_api_key
        if not key:
            raise RuntimeError(
                "GROQ_API_KEY is not configured. Set it via env or .env."
            )
        self._client = AsyncGroq(api_key=key)

    async def chat_json(
        self,
        *,
        system: str,
        user: str,
        model: str | None = None,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        """Issue a JSON-mode chat completion and return the parsed object.

        Network/SDK failures raise :class:`ApiError` with ``UPSTREAM_LLM_ERROR``.
        Parse failures raise :class:`ValueError` so the caller can decide
        whether to retry, fall back, or surface the error.
        """
        model_name = model or self._default_model
        try:
            completion = await self._client.chat.completions.create(
                model=model_name,
                temperature=temperature,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            )
        except Exception as e:  # noqa: BLE001 - SDK exceptions vary; we normalize them
            # Surface as much of the underlying error as we can without
            # leaking the raw API key. The Groq SDK exposes `.status_code`
            # on its rich exception classes, and `.response` for the body.
            status_code = getattr(e, "status_code", None)
            body_preview = ""
            response = getattr(e, "response", None)
            if response is not None:
                try:
                    body_preview = (response.text or "")[:300]
                except Exception:  # pragma: no cover - defensive
                    body_preview = ""
            logger.exception(
                "Groq chat.completions call failed (model=%s, status=%s, body=%s)",
                model_name,
                status_code,
                body_preview,
            )
            # Build a user-facing message that includes the HTTP status
            # so operators can diagnose at a glance from the standard
            # error envelope without digging into Render logs.
            detail = (
                f"Groq call failed (HTTP {status_code})."
                if status_code
                else "Groq call failed."
            )
            raise ApiError("UPSTREAM_LLM_ERROR", detail) from e

        if not getattr(completion, "choices", None):
            raise ApiError("UPSTREAM_LLM_ERROR", "Groq returned no choices.")
        raw = completion.choices[0].message.content or ""
        return parse_json_lenient(raw)


def get_groq_client() -> GroqClient:
    """Build a :class:`GroqClient` from the active settings.

    Provided as a tiny factory so route handlers and pipeline orchestration
    can construct a client without re-reading settings themselves. Tests
    should construct ``GroqClient`` directly with an injected ``client`` or,
    more commonly, depend on the :class:`GroqJsonClient` protocol.
    """
    return GroqClient()


__all__ = [
    "GroqClient",
    "GroqJsonClient",
    "get_groq_client",
    "parse_json_lenient",
]
