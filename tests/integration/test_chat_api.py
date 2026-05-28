"""Integration tests for ``POST /api/v1/chat/reflect``.

These tests exercise the route through FastAPI's :class:`TestClient` against
the same fully-wired ``stack`` fixture other integration tests use. The one
twist: the conftest ``stack.groq`` fake returns enrichment-shaped JSON, which
isn't what the reflector or grounding validator expect. So we override
``get_reflector`` per-test with a :class:`ReflectorFakeGroq` that emits the
reflector + validator schemas (``{"answer": ..., "refused": bool}`` for the
draft, then ``{"chunk_id": ..., "confidence": ...}`` for each validated
sentence).

This keeps the conftest changes minimal and keeps each test in tight control
of the FIFO of canned LLM responses.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

import pytest

from app.api.v1.dependencies import get_reflector
from app.domain.enums import BoundaryReason, EmotionalTone, ThematicTag
from app.domain.models import MemoryChunk, Message
from app.errors import ApiError
from app.services.reflector import Reflector


# ---------------------------------------------------------------------------
# Test doubles
# ---------------------------------------------------------------------------


class ReflectorFakeGroq:
    """FIFO programmable async stub returning reflector/validator JSON.

    The reflector flow makes one Groq call for the draft (``answer`` /
    ``refused`` shape) and then one per sentence for the validator
    (``chunk_id`` / ``confidence`` shape). A single FIFO list captures both
    so test bodies can express the entire conversation as a small list of
    responses.

    When the FIFO is exhausted, subsequent calls return a benign
    "ungrounded" verdict so the test can still complete deterministically.
    """

    def __init__(self, responses: list[dict[str, Any]] | None = None) -> None:
        self._responses: list[dict[str, Any]] = list(responses or [])
        self.calls: list[dict[str, Any]] = []

    async def chat_json(
        self,
        *,
        system: str,
        user: str,
        model: str | None = None,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        self.calls.append(
            {"system": system, "user": user, "model": model, "temperature": temperature}
        )
        if not self._responses:
            return {"chunk_id": None, "confidence": 0.0}
        return self._responses.pop(0)


class FailingGroq:
    """Async stub that raises ``UPSTREAM_LLM_ERROR`` on every call.

    Used to exercise the route's mapping of Groq non-2xx → 502 envelope
    (Requirement 7.5).
    """

    async def chat_json(
        self,
        *,
        system: str,
        user: str,
        model: str | None = None,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        raise ApiError("UPSTREAM_LLM_ERROR", "Groq exploded.")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_chunk(session_id, *, text: str, source: str = "whatsapp:demo.txt") -> MemoryChunk:
    """Build a fully-populated chunk for seeding both stores."""
    now = datetime(2024, 3, 15, 9, 42, 0, tzinfo=timezone.utc)
    return MemoryChunk(
        chunk_id=uuid4(),
        session_id=session_id,
        source=source,
        text=text,
        messages=[Message(sender="Asha", timestamp=now, content=text)],
        start_time=now,
        end_time=now,
        boundary_reason=BoundaryReason.end_of_stream,
        primary_tone=EmotionalTone.reflective,
        intensity=0.6,
        themes=[ThematicTag.growth],
    )


def _seed_chunk(stack, chunk: MemoryChunk) -> None:
    """Persist *chunk* into both the vector store and metadata store."""
    vec = stack.embedder.embed(chunk.text)
    stack.vector_store.upsert_chunk(chunk, vec)
    stack.metadata_store.upsert_chunk(chunk)


def _override_reflector(stack, fake_groq) -> None:
    """Replace the route's ``get_reflector`` provider with one driven by *fake_groq*.

    Reuses the stack's real embedder + stores so retrieval still hits the
    same data the test seeded.
    """
    reflector = Reflector(
        groq=fake_groq,
        embedder=stack.embedder,
        vector_store=stack.vector_store,
        metadata_store=stack.metadata_store,
    )
    stack.app.dependency_overrides[get_reflector] = lambda: reflector


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_reflect_returns_grounded_envelope(stack):
    """Happy path: a known session with a seeded chunk returns the envelope."""
    session = stack.session_manager.create()
    chunk = _make_chunk(
        session.session_id,
        text="Asha encouraged Riya through tough times at work.",
    )
    _seed_chunk(stack, chunk)

    fake_groq = ReflectorFakeGroq(
        [
            # 1) Draft response.
            {
                "refused": False,
                "answer": "Asha encouraged Riya through tough times.",
            },
            # 2) Per-sentence grounding score from the validator.
            {"chunk_id": str(chunk.chunk_id), "confidence": 0.9},
        ]
    )
    _override_reflector(stack, fake_groq)

    response = stack.client.post(
        "/api/v1/chat/reflect",
        headers={"X-Session-Id": str(session.session_id)},
        json={"message": "What did Asha do when Riya was struggling?"},
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "ok"
    assert body["error"] is None

    data = body["data"]
    # ReflectionAnswer shape.
    assert {"answer", "citations", "rejected_claims"} <= data.keys()
    assert data["answer"].strip() != ""
    assert "[INFERENCE]" not in data["answer"]
    assert data["rejected_claims"] == []

    assert len(data["citations"]) == 1
    citation = data["citations"][0]
    assert citation["chunk_id"] == str(chunk.chunk_id)
    assert citation["confidence"] >= 0.7
    assert citation["source"] == chunk.source
    assert citation["excerpt"]


def test_reflect_with_history_passes_through(stack):
    """``history`` is optional and should be accepted without changing shape."""
    session = stack.session_manager.create()
    chunk = _make_chunk(session.session_id, text="A previously discussed memory.")
    _seed_chunk(stack, chunk)

    fake_groq = ReflectorFakeGroq(
        [
            {"refused": False, "answer": "A reflection grounded in earlier context."},
            {"chunk_id": str(chunk.chunk_id), "confidence": 0.85},
        ]
    )
    _override_reflector(stack, fake_groq)

    response = stack.client.post(
        "/api/v1/chat/reflect",
        headers={"X-Session-Id": str(session.session_id)},
        json={
            "message": "Tell me more about that.",
            "history": [
                {"role": "user", "content": "Earlier question"},
                {"role": "assistant", "content": "Earlier answer"},
            ],
        },
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "ok"
    assert body["data"]["citations"], "expected at least one citation"


def test_reflect_without_session_header_returns_missing_session(stack):
    """No ``X-Session-Id`` -> 400 ``MISSING_SESSION``."""
    # Even with no override, the dependency check fires before the reflector.
    response = stack.client.post(
        "/api/v1/chat/reflect",
        json={"message": "anything"},
    )
    assert response.status_code == 400
    body = response.json()
    assert body["status"] == "error"
    assert body["data"] is None
    assert body["error"]["code"] == "MISSING_SESSION"


def test_reflect_with_unknown_session_returns_session_not_found(stack):
    """Well-formed UUID for an unknown session -> 404 ``SESSION_NOT_FOUND``."""
    response = stack.client.post(
        "/api/v1/chat/reflect",
        headers={"X-Session-Id": str(uuid4())},
        json={"message": "anything"},
    )
    assert response.status_code == 404
    body = response.json()
    assert body["status"] == "error"
    assert body["error"]["code"] == "SESSION_NOT_FOUND"


def test_reflect_with_malformed_session_header_returns_missing_session(stack):
    """A non-UUID header value is treated as missing per the dependency contract."""
    response = stack.client.post(
        "/api/v1/chat/reflect",
        headers={"X-Session-Id": "not-a-uuid"},
        json={"message": "anything"},
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "MISSING_SESSION"


def test_reflect_surfaces_upstream_llm_error_on_groq_failure(stack):
    """When Groq raises ``UPSTREAM_LLM_ERROR`` the route returns 502.

    Validates Requirement 7.5: surface ``UPSTREAM_LLM_ERROR`` on Groq non-2xx.
    """
    session = stack.session_manager.create()
    # Seed at least one chunk so the reflector reaches the LLM call (if no
    # context exists it short-circuits with a canned answer and never calls
    # Groq).
    chunk = _make_chunk(session.session_id, text="Some seeded memory text.")
    _seed_chunk(stack, chunk)

    _override_reflector(stack, FailingGroq())

    response = stack.client.post(
        "/api/v1/chat/reflect",
        headers={"X-Session-Id": str(session.session_id)},
        json={"message": "Tell me about my memories."},
    )

    assert response.status_code == 502, response.text
    body = response.json()
    assert body["status"] == "error"
    assert body["data"] is None
    assert body["error"]["code"] == "UPSTREAM_LLM_ERROR"


def test_reflect_with_empty_message_returns_validation_error(stack):
    """Pydantic enforces ``message`` min_length=1 — empty string is rejected."""
    session = stack.session_manager.create()
    # Override the reflector even though the body should fail validation —
    # FastAPI resolves dependencies before validating the body, so without
    # an override the real GroqClient construction (which requires the SDK)
    # would fire first and mask the validation path under test.
    _override_reflector(stack, ReflectorFakeGroq([]))
    response = stack.client.post(
        "/api/v1/chat/reflect",
        headers={"X-Session-Id": str(session.session_id)},
        json={"message": ""},
    )
    # The shared exception handler maps validation errors to 422 with code
    # ``INVALID_FILE_FORMAT`` (the project's catch-all for request-shape issues).
    assert response.status_code == 422
    body = response.json()
    assert body["status"] == "error"


def test_reflect_for_session_with_no_chunks_returns_canned_answer(stack):
    """Empty retrieval context yields the canned "not enough" answer.

    The reflector intentionally short-circuits without calling Groq, so we
    pass an empty FIFO and assert the LLM was never invoked.
    """
    session = stack.session_manager.create()
    fake_groq = ReflectorFakeGroq([])
    _override_reflector(stack, fake_groq)

    response = stack.client.post(
        "/api/v1/chat/reflect",
        headers={"X-Session-Id": str(session.session_id)},
        json={"message": "What do you see in my memories?"},
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "ok"
    data = body["data"]
    assert data["answer"].strip() != ""
    assert data["citations"] == []
    # No chunks -> no LLM call.
    assert fake_groq.calls == []
