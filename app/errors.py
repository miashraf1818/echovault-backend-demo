"""Standard error envelope, exception types, and FastAPI handlers.

Every backend response — success or failure — follows the envelope:

    { "status": "ok" | "error",
      "data":   <payload> | null,
      "error":  { "code": str, "message": str } | null }

This module provides:

* :class:`ApiError` — typed application-level exception with an `error.code`
  string and an HTTP status. Domain code raises this; handlers below convert
  it into the envelope.
* :data:`ERROR_CODES` — the canonical catalog from the design doc
  ("Error Handling" section), mapping each code to its default HTTP status.
* :func:`ok` — small helper that wraps a payload in the success envelope.
* :func:`error_envelope` — symmetric helper for the error path (used by
  the handlers and available to routes that need to build error responses
  without raising).
* :func:`register_exception_handlers` — attaches handlers to a FastAPI
  application that convert :class:`ApiError`, FastAPI's own
  :class:`HTTPException`, and uncaught exceptions into the envelope.

Stack traces are intentionally never returned in the response body; uncaught
exceptions are logged server-side and surface as a generic ``INTERNAL_ERROR``.
"""

from __future__ import annotations

import logging
from typing import Any, Final

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Error code catalog
# ---------------------------------------------------------------------------

# Map of error code -> default HTTP status. Mirrors the table in the design
# doc's "Error Handling" section. Keep this list in sync with the design.
ERROR_CODES: Final[dict[str, int]] = {
    "MISSING_SESSION": 400,
    "SESSION_NOT_FOUND": 404,
    "FILE_TOO_LARGE": 413,
    "INVALID_FILE_FORMAT": 422,
    "RATE_LIMITED": 429,
    "UPSTREAM_LLM_ERROR": 502,
    "DEPENDENCY_DOWN": 503,
    "INTERNAL_ERROR": 500,
}


# ---------------------------------------------------------------------------
# Exception type
# ---------------------------------------------------------------------------


class ApiError(Exception):
    """Application-level error that maps cleanly onto the response envelope.

    Raise this from routes or services when you want to return a structured
    error to the client. The registered exception handler converts it into
    the standard envelope with the matching HTTP status.

    Parameters
    ----------
    code:
        One of the strings in :data:`ERROR_CODES`. Unknown codes are accepted
        but will fall back to HTTP 500; this is a defensive default so a typo
        never crashes the request, only surfaces as an internal error.
    message:
        Human-readable description suitable for display in the UI. Do not put
        secrets, stack traces, or internal identifiers here.
    status:
        Optional override for the HTTP status. When omitted, the status is
        taken from :data:`ERROR_CODES`.
    """

    def __init__(
        self,
        code: str,
        message: str,
        *,
        status: int | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status if status is not None else ERROR_CODES.get(code, 500)

    def __repr__(self) -> str:  # pragma: no cover - trivial
        return f"ApiError(code={self.code!r}, status={self.status}, message={self.message!r})"


# ---------------------------------------------------------------------------
# Envelope helpers
# ---------------------------------------------------------------------------


def ok(data: Any = None) -> dict[str, Any]:
    """Wrap *data* in the standard success envelope.

    Use this from route handlers to keep envelope construction in one place::

        return ok({"session_id": session.id})
    """
    return {"status": "ok", "data": data, "error": None}


def error_envelope(code: str, message: str) -> dict[str, Any]:
    """Build the standard error envelope without raising.

    Prefer raising :class:`ApiError` from inside request handlers; this helper
    exists for the rare cases where you need to compose an error body
    explicitly (e.g., custom middleware).
    """
    return {
        "status": "error",
        "data": None,
        "error": {"code": code, "message": message},
    }


# ---------------------------------------------------------------------------
# Handlers
# ---------------------------------------------------------------------------


async def _api_error_handler(_request: Request, exc: ApiError) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status,
        content=error_envelope(exc.code, exc.message),
    )


async def _http_exception_handler(
    _request: Request, exc: StarletteHTTPException
) -> JSONResponse:
    """Convert FastAPI/Starlette HTTPException into our envelope.

    We map the HTTP status back to a known code where possible so frontend
    handling stays uniform. For anything we don't have a code for, we return
    ``INTERNAL_ERROR`` and preserve the original status.
    """
    code = _code_for_status(exc.status_code)
    detail = exc.detail if isinstance(exc.detail, str) else str(exc.detail)
    return JSONResponse(
        status_code=exc.status_code,
        content=error_envelope(code, detail or code.replace("_", " ").lower()),
    )


async def _validation_exception_handler(
    _request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Convert request validation failures into ``INVALID_FILE_FORMAT``-style 422s.

    The frontend treats 422 as a request-shape problem; surface a concise
    message rather than dumping pydantic's full error list to the wire.
    """
    first_error = exc.errors()[0] if exc.errors() else None
    if first_error:
        loc = ".".join(str(p) for p in first_error.get("loc", ()) if p != "body")
        msg = first_error.get("msg", "Invalid request")
        message = f"{loc}: {msg}" if loc else msg
    else:
        message = "Invalid request"
    return JSONResponse(
        status_code=422,
        content=error_envelope("INVALID_FILE_FORMAT", message),
    )


async def _unhandled_exception_handler(
    request: Request, exc: Exception
) -> JSONResponse:
    """Catch-all for anything that escapes the route.

    Logs with traceback for the operator; returns a generic envelope so we
    never leak internals to the client.
    """
    logger.exception(
        "Unhandled exception while processing %s %s", request.method, request.url.path
    )
    # `exc` is intentionally only used via the logger above; suppress lint by
    # referencing it explicitly.
    _ = exc
    return JSONResponse(
        status_code=500,
        content=error_envelope("INTERNAL_ERROR", "An unexpected error occurred."),
    )


def _code_for_status(status: int) -> str:
    """Best-effort reverse lookup from HTTP status to error code."""
    for code, mapped in ERROR_CODES.items():
        if mapped == status:
            return code
    return "INTERNAL_ERROR"


def register_exception_handlers(app: FastAPI) -> None:
    """Attach all standard exception handlers to *app*.

    Order matters only insofar as more specific handlers must be registered
    before broader ones; FastAPI dispatches by exception type, so this is
    straightforward: ``ApiError`` and ``HTTPException`` first, then the
    blanket ``Exception`` handler.
    """
    app.add_exception_handler(ApiError, _api_error_handler)
    app.add_exception_handler(StarletteHTTPException, _http_exception_handler)
    app.add_exception_handler(RequestValidationError, _validation_exception_handler)
    app.add_exception_handler(Exception, _unhandled_exception_handler)
