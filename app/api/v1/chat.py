"""``/api/v1/chat/reflect`` endpoint.

Thin transport layer over :class:`app.services.reflector.Reflector`.

Responsibilities live in just a few places:

* Validate the ``X-Session-Id`` header via the shared
  :func:`app.api.v1.dependencies.require_session_id` dependency. The
  documented error contract surfaces ``MISSING_SESSION`` (400) for absent
  or malformed headers and ``SESSION_NOT_FOUND`` (404) for unknown or
  expired sessions.
* Bind the request body to :class:`ReflectRequest` so Pydantic enforces
  ``message`` non-emptiness and the optional ``history`` shape.
* Delegate to ``Reflector.reflect`` which performs query-embed → search
  → draft → grounding validation, then wrap the resulting
  :class:`ReflectionAnswer` in the standard ``{ status, data, error }``
  envelope via :func:`app.errors.ok`.
* Surface ``UPSTREAM_LLM_ERROR`` (502) when Groq returns a non-2xx — the
  reflector raises :class:`ApiError` with that code, and the registered
  exception handlers translate it into the matching envelope. Any other
  unexpected exception is normalized to ``UPSTREAM_LLM_ERROR`` rather
  than the generic ``INTERNAL_ERROR`` because the user-facing failure
  mode in this route is always the LLM call (Requirement 7.5).

Validates Requirements: 7.1, 7.5.
"""

from __future__ import annotations

import logging
from typing import Any
from uuid import UUID

from fastapi import APIRouter, Depends

from app.api.v1.dependencies import get_reflector, require_session_id
from app.domain.models import ReflectRequest
from app.errors import ApiError, ok
from app.services.reflector import Reflector

logger = logging.getLogger(__name__)


# The ``/api/v1`` prefix is added in :mod:`app.main` when the router is
# included, so we only declare the local prefix here.
router = APIRouter(prefix="/chat", tags=["chat"])


@router.post("/reflect")
async def reflect(
    body: ReflectRequest,
    session_id: UUID = Depends(require_session_id),
    reflector: Reflector = Depends(get_reflector),
) -> dict[str, Any]:
    """Generate a grounded :class:`ReflectionAnswer` for *body.message*.

    Returns the standard envelope wrapping a :class:`ReflectionAnswer`.
    The reflector itself enforces the ethical preamble, retrieves the
    session-scoped context, and validates each sentence's grounding so
    only sub-threshold claims survive as ``[INFERENCE]`` markers.

    Validates Requirements: 7.1, 7.5.
    """
    try:
        answer = await reflector.reflect(
            session_id=session_id,
            message=body.message,
            history=body.history,
        )
    except ApiError:
        # Already a typed application error — let the registered handler
        # convert it to the envelope.
        raise
    except Exception as e:  # noqa: BLE001 — normalize unknown failures
        # The only outbound dependency in this route is the LLM, so an
        # otherwise-unhandled exception is overwhelmingly likely to be a
        # Groq/SDK fault. Surface ``UPSTREAM_LLM_ERROR`` rather than the
        # generic 500 so the frontend can render the right retry toast.
        logger.exception("Unhandled error during reflection")
        raise ApiError("UPSTREAM_LLM_ERROR", "Reflection failed.") from e

    return ok(answer.model_dump(mode="json"))


__all__ = ["router"]
