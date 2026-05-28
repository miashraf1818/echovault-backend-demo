"""Integration tests for ``/api/v1/memories/upload`` and ``/api/v1/memories/search``.

These tests exercise the routes through FastAPI's :class:`TestClient` against
a fully wired backend whose persistence layer is rooted at ``tmp_path``. The
LLM-touching collaborators (Groq, BGE) are replaced with deterministic
in-process fakes via dependency overrides; see :mod:`conftest`.

The synthetic WhatsApp transcript used here is small but covers what the
routes actually need to demonstrate:

* Multiple senders and timestamps so the parser surfaces non-trivial
  ``parsed.participants`` and ``parsed.date_range``.
* Enough messages (``> MIN_CHUNK_SIZE``) to ensure the chunker emits at
  least one chunk so the enricher / embedder / store stages all run.

Tests cover both task contracts:

* Task 4.2 — multipart upload, ``X-Session-Id`` validation, ``MAX_UPLOAD_MB``
  enforcement, and the standard ``{ status, data, error }`` envelope.
* Task 4.3 — query embedding, session-scoped vector search, top-N hydrated
  ``MemoryChunk`` results in non-increasing similarity order.
"""

from __future__ import annotations

from uuid import uuid4

import pytest

from app.config import get_settings
from app.domain.enums import BoundaryReason, EmotionalTone, ThematicTag
from app.domain.models import MemoryChunk, Message

# Synthetic WhatsApp .txt — five messages, two senders, ~10 minutes apart so
# the chunker emits a single chunk and every pipeline stage runs.
SAMPLE_EXPORT = (
    "[15/03/2024, 09:42:13] Asha: Morning Riya, hope today goes well\n"
    "[15/03/2024, 09:43:01] Riya: Thanks, I needed to hear that\n"
    "[15/03/2024, 09:45:22] Asha: We've talked about this — you're ready\n"
    "[15/03/2024, 09:48:10] Riya: I keep doubting myself though\n"
    "[15/03/2024, 09:51:44] Asha: That doubt is part of growing\n"
).encode("utf-8")


# ---------------------------------------------------------------------------
# Upload — Task 4.2
# ---------------------------------------------------------------------------


def test_upload_succeeds_and_returns_envelope(stack):
    """Happy path: a known session uploads a valid export and gets the envelope."""
    session = stack.session_manager.create()

    response = stack.client.post(
        "/api/v1/memories/upload",
        headers={"X-Session-Id": str(session.session_id)},
        files={"file": ("demo.txt", SAMPLE_EXPORT, "text/plain")},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["error"] is None
    data = body["data"]

    # Parsed summary mirrors the input.
    assert data["parsed"]["message_count"] == 5
    assert set(data["parsed"]["participants"]) == {"Asha", "Riya"}

    # At least one enriched chunk; the test enricher always emits the same
    # canned (tone, intensity, themes) triple.
    assert len(data["chunks"]) >= 1
    for chunk in data["chunks"]:
        assert chunk["session_id"] == str(session.session_id)
        assert chunk["primary_tone"] == "reflective"
        assert 0.0 <= chunk["intensity"] <= 1.0
        assert chunk["themes"]  # non-empty

    # Pipeline timings present (the orchestrator captures them per stage).
    assert set(data["pipeline"].keys()) == {
        "parse_ms",
        "chunk_ms",
        "enrich_ms",
        "embed_ms",
        "store_ms",
    }

    # Persistence: every returned chunk should also be readable from the
    # vector store and the metadata store under the same session.
    assert stack.vector_store.count_session(session.session_id) == len(data["chunks"])
    assert len(stack.metadata_store.list_chunks(session.session_id)) == len(
        data["chunks"]
    )


def test_upload_without_session_header_returns_missing_session(stack):
    """No ``X-Session-Id`` -> 400 ``MISSING_SESSION``."""
    response = stack.client.post(
        "/api/v1/memories/upload",
        files={"file": ("demo.txt", SAMPLE_EXPORT, "text/plain")},
    )
    assert response.status_code == 400
    body = response.json()
    assert body["status"] == "error"
    assert body["error"]["code"] == "MISSING_SESSION"


def test_upload_with_unknown_session_returns_session_not_found(stack):
    """Well-formed UUID for an unknown session -> 404 ``SESSION_NOT_FOUND``."""
    response = stack.client.post(
        "/api/v1/memories/upload",
        headers={"X-Session-Id": str(uuid4())},
        files={"file": ("demo.txt", SAMPLE_EXPORT, "text/plain")},
    )
    assert response.status_code == 404
    body = response.json()
    assert body["status"] == "error"
    assert body["error"]["code"] == "SESSION_NOT_FOUND"


def test_upload_with_malformed_session_header_returns_missing_session(stack):
    """A non-UUID header is treated as missing per the dependency contract."""
    response = stack.client.post(
        "/api/v1/memories/upload",
        headers={"X-Session-Id": "not-a-uuid"},
        files={"file": ("demo.txt", SAMPLE_EXPORT, "text/plain")},
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "MISSING_SESSION"


def test_upload_too_large_returns_file_too_large(stack):
    """Uploads above ``MAX_UPLOAD_MB`` are rejected before reaching the pipeline."""
    session = stack.session_manager.create()
    cap_bytes = get_settings().max_upload_mb * 1024 * 1024
    # One byte over the limit is enough to trip the guard.
    oversized = b"x" * (cap_bytes + 1)

    response = stack.client.post(
        "/api/v1/memories/upload",
        headers={"X-Session-Id": str(session.session_id)},
        files={"file": ("big.txt", oversized, "text/plain")},
    )

    assert response.status_code == 413
    body = response.json()
    assert body["status"] == "error"
    assert body["error"]["code"] == "FILE_TOO_LARGE"

    # The pipeline should not have been touched — nothing persisted.
    assert stack.vector_store.count_session(session.session_id) == 0


# ---------------------------------------------------------------------------
# Search — Task 4.3
# ---------------------------------------------------------------------------


def _seed_chunks(stack, session_id, chunks: list[MemoryChunk]) -> None:
    """Persist *chunks* and their embeddings into both stores."""
    vectors = stack.embedder.embed_batch([c.text for c in chunks])
    for chunk, vec in zip(chunks, vectors):
        stack.vector_store.upsert_chunk(chunk, vec)
        stack.metadata_store.upsert_chunk(chunk)


def _build_chunk(session_id, *, text: str, source: str) -> MemoryChunk:
    """Produce a fully-populated :class:`MemoryChunk` for seeding."""
    from datetime import datetime, timezone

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
        intensity=0.5,
        themes=[ThematicTag.growth],
    )


def test_search_returns_chunks_for_known_session(stack):
    """Search hydrates full :class:`MemoryChunk` payloads from the stores."""
    session = stack.session_manager.create()
    chunks = [
        _build_chunk(
            session.session_id,
            text="Started journaling again tonight. First page took an hour.",
            source="whatsapp:demo.txt",
        ),
        _build_chunk(
            session.session_id,
            text="The river was glass at dawn today.",
            source="whatsapp:demo.txt",
        ),
        _build_chunk(
            session.session_id,
            text="Got the rejection letter on the bus, mostly numb.",
            source="whatsapp:demo.txt",
        ),
    ]
    _seed_chunks(stack, session.session_id, chunks)

    # Use one of the seeded chunk texts as the query so the deterministic
    # embedder produces an exact-match (cosine == 1.0) on at least one hit.
    response = stack.client.post(
        "/api/v1/memories/search",
        headers={"X-Session-Id": str(session.session_id)},
        json={"query": chunks[0].text, "limit": 5},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    results = body["data"]["results"]
    assert results, "expected at least one search hit"

    # Every result must be a hydrated chunk shaped like ``SearchResultItem``.
    for item in results:
        assert "chunk" in item and "score" in item
        assert item["chunk"]["session_id"] == str(session.session_id)
        assert 0.0 <= item["score"] <= 1.0

    returned_ids = {item["chunk"]["chunk_id"] for item in results}
    seeded_ids = {str(c.chunk_id) for c in chunks}
    # All hits should map back to chunks we actually seeded.
    assert returned_ids.issubset(seeded_ids)
    # The exact-match query should appear at the top.
    assert results[0]["chunk"]["chunk_id"] == str(chunks[0].chunk_id)


def test_search_results_are_in_non_increasing_score_order(stack):
    """Property 8: ``score[i] >= score[i+1]`` for any non-empty result list."""
    session = stack.session_manager.create()
    chunks = [
        _build_chunk(
            session.session_id,
            text=f"chunk number {i} with some unique content {i * 17}",
            source="whatsapp:demo.txt",
        )
        for i in range(6)
    ]
    _seed_chunks(stack, session.session_id, chunks)

    response = stack.client.post(
        "/api/v1/memories/search",
        headers={"X-Session-Id": str(session.session_id)},
        json={"query": chunks[2].text, "limit": 5},
    )

    assert response.status_code == 200
    scores = [item["score"] for item in response.json()["data"]["results"]]
    assert scores, "expected results"
    for prev, curr in zip(scores, scores[1:]):
        assert prev >= curr, f"scores not non-increasing: {scores}"


def test_search_does_not_leak_across_sessions(stack):
    """Property 7: search results never include another session's chunks."""
    a = stack.session_manager.create()
    b = stack.session_manager.create()

    a_chunks = [
        _build_chunk(a.session_id, text="alpha session memory one", source="whatsapp:a.txt"),
        _build_chunk(a.session_id, text="alpha session memory two", source="whatsapp:a.txt"),
    ]
    b_chunks = [
        _build_chunk(b.session_id, text="beta session memory one", source="whatsapp:b.txt"),
        _build_chunk(b.session_id, text="beta session memory two", source="whatsapp:b.txt"),
    ]
    _seed_chunks(stack, a.session_id, a_chunks)
    _seed_chunks(stack, b.session_id, b_chunks)

    # Searching against session A must only return A's chunks.
    response = stack.client.post(
        "/api/v1/memories/search",
        headers={"X-Session-Id": str(a.session_id)},
        json={"query": "alpha session memory", "limit": 5},
    )
    assert response.status_code == 200
    a_ids = {str(c.chunk_id) for c in a_chunks}
    b_ids = {str(c.chunk_id) for c in b_chunks}
    returned = {item["chunk"]["chunk_id"] for item in response.json()["data"]["results"]}
    assert returned.issubset(a_ids)
    assert returned.isdisjoint(b_ids)


def test_search_without_session_header_returns_missing_session(stack):
    """Search requires ``X-Session-Id`` just like upload."""
    response = stack.client.post(
        "/api/v1/memories/search",
        json={"query": "anything", "limit": 5},
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "MISSING_SESSION"


def test_search_with_unknown_session_returns_session_not_found(stack):
    """A well-formed UUID for an unknown session is rejected before retrieval."""
    response = stack.client.post(
        "/api/v1/memories/search",
        headers={"X-Session-Id": str(uuid4())},
        json={"query": "anything", "limit": 5},
    )
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "SESSION_NOT_FOUND"


def test_search_returns_empty_results_for_session_with_no_chunks(stack):
    """A known but empty session yields an empty list, not an error."""
    session = stack.session_manager.create()

    response = stack.client.post(
        "/api/v1/memories/search",
        headers={"X-Session-Id": str(session.session_id)},
        json={"query": "anything", "limit": 5},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["data"]["results"] == []
