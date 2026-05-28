"""Integration tests for ``POST /api/v1/demo/initialize``.

The seed pipeline is deliberately the heaviest collaborator graph in the
backend (parser + chunker + enricher + embedder + two stores), so these
tests exercise it end-to-end with everything except Groq replaced by
in-process fakes:

* ``FakeGroqClient`` returns schema-valid enrichment JSON without touching
  the network or the SDK.
* ``FakeEmbedder`` (the deterministic 384-dim hash-projection embedder
  shipped alongside the real BGE wrapper) keeps embedding fast and
  reproducible.
* ``VectorStore`` and ``MetadataStore`` are real, but rooted under
  ``tmp_path`` so each test gets an isolated filesystem.

The seed loader (`build_seed_session`) is invoked from a fixture so
multiple tests can rerun ``/demo/initialize`` against the same prebuilt
seed without paying the pipeline cost twice. A second fixture exposes a
``TestClient`` whose dependency overrides point at the test stores, which
matches the pattern documented in :mod:`app.api.v1.dependencies`.
"""

from __future__ import annotations

import asyncio
from typing import Any
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

from app.api.v1.dependencies import (
    get_embedder,
    get_metadata_store,
    get_session_manager,
    get_vector_store,
)
from app.infrastructure.metadata_store import MetadataStore
from app.infrastructure.session_manager import SessionManager
from app.infrastructure.vector_store import VectorStore
from app.main import create_app
from app.services.demo_seed import (
    SEED_SESSION_ID,
    SUGGESTED_QUESTIONS,
    build_seed_session,
)
from app.services.embedder import FakeEmbedder


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class FakeGroqClient:
    """Async stub that returns schema-valid enrichment JSON.

    Implements the :class:`GroqJsonClient` protocol that the enricher
    depends on. The payload is constant per instance, which is enough to
    exercise the seed pipeline deterministically.
    """

    def __init__(self) -> None:
        self.calls = 0

    async def chat_json(
        self,
        *,
        system: str,
        user: str,
        model: str | None = None,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        self.calls += 1
        return {
            "primary_tone": "reflective",
            "intensity": 0.6,
            "themes": ["growth", "identity"],
        }


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def stores(tmp_path):
    """Fresh vector + metadata stores rooted under the test's tmp dir."""
    vec = VectorStore(path=tmp_path / "qdrant")
    meta = MetadataStore(db_path=tmp_path / "metadata.db")
    yield vec, meta
    vec.close()
    meta.close()


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def session_manager(stores) -> SessionManager:
    """Fresh manager with a 1-hour TTL for deterministic expiry math."""
    vec, meta = stores
    return SessionManager(metadata_store=meta, vector_store=vec, ttl_hours=1)


def _make_client(
    *,
    vector_store: VectorStore,
    metadata_store: MetadataStore,
    embedder: FakeEmbedder,
    session_manager: SessionManager,
) -> TestClient:
    """Build a :class:`TestClient` with dependency overrides wired in."""
    app = create_app()
    app.dependency_overrides[get_vector_store] = lambda: vector_store
    app.dependency_overrides[get_metadata_store] = lambda: metadata_store
    app.dependency_overrides[get_embedder] = lambda: embedder
    app.dependency_overrides[get_session_manager] = lambda: session_manager
    return TestClient(app)


@pytest.fixture
def seeded_client(stores, embedder, session_manager, tmp_path):
    """A test client whose backing stores already contain the seed session."""
    vec, meta = stores
    cache_path = tmp_path / "seed_cache" / "enriched_chunks.json.gz"
    asyncio.run(
        build_seed_session(
            embedder=embedder,
            vector_store=vec,
            metadata_store=meta,
            groq_client=FakeGroqClient(),
            cache_path=cache_path,
        )
    )
    return _make_client(
        vector_store=vec,
        metadata_store=meta,
        embedder=embedder,
        session_manager=session_manager,
    )


@pytest.fixture
def unseeded_client(stores, embedder, session_manager):
    """A test client whose stores do *not* contain the seed session."""
    vec, meta = stores
    return _make_client(
        vector_store=vec,
        metadata_store=meta,
        embedder=embedder,
        session_manager=session_manager,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_initialize_returns_dependency_down_when_seed_missing(unseeded_client):
    """Without a seed, the endpoint must point operators at ``make seed``."""
    response = unseeded_client.post("/api/v1/demo/initialize", json={})

    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "error"
    assert body["data"] is None
    assert body["error"]["code"] == "DEPENDENCY_DOWN"
    assert "make seed" in body["error"]["message"]


def test_initialize_returns_seeded_session_envelope(seeded_client, stores, embedder):
    """A successful initialize returns a fresh session with cloned data."""
    response = seeded_client.post("/api/v1/demo/initialize", json={})

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "ok"
    assert body["error"] is None

    data = body["data"]
    # Required fields per the design's ``InitializeDemoResponse`` shape.
    assert {"session_id", "expires_at", "chunk_count", "sources", "suggested_questions"} <= data.keys()

    # session_id must be a fresh UUID — never the seed's stable id.
    new_session_id = UUID(data["session_id"])
    assert new_session_id != SEED_SESSION_ID

    # The session must contain a positive number of cloned chunks.
    assert data["chunk_count"] > 0

    # The cloned chunks live in the vector store under the new session id.
    vec, _meta = stores
    assert vec.count_session(new_session_id) == data["chunk_count"]

    # Sources should at minimum cover the seed corpus.
    assert any(s.startswith("whatsapp:") for s in data["sources"])
    assert any(s.startswith("journal:") for s in data["sources"])
    assert any(s.startswith("voice:") for s in data["sources"])

    # 3–4 suggested starter prompts (Requirement 7.8).
    assert 3 <= len(data["suggested_questions"]) <= 4
    assert list(SUGGESTED_QUESTIONS) == data["suggested_questions"]


def test_initialize_returns_isolated_sessions_on_repeat_calls(
    seeded_client, stores, embedder
):
    """Two consecutive initialize calls produce distinct, isolated sessions."""
    first = seeded_client.post("/api/v1/demo/initialize", json={}).json()["data"]
    second = seeded_client.post("/api/v1/demo/initialize", json={}).json()["data"]

    sid_first = UUID(first["session_id"])
    sid_second = UUID(second["session_id"])

    # Distinct ids.
    assert sid_first != sid_second
    # Neither overlaps the seed session id.
    assert sid_first != SEED_SESSION_ID
    assert sid_second != SEED_SESSION_ID

    # Each session has its own private chunk set in both stores.
    vec, meta = stores
    chunks_first = meta.list_chunks(sid_first)
    chunks_second = meta.list_chunks(sid_second)
    assert len(chunks_first) > 0
    assert len(chunks_second) > 0
    # Chunk ids must not collide between sessions (clone gives each a fresh UUID).
    assert {c.chunk_id for c in chunks_first}.isdisjoint(
        {c.chunk_id for c in chunks_second}
    )
    # Vector store mirrors the per-session count.
    assert vec.count_session(sid_first) == len(chunks_first)
    assert vec.count_session(sid_second) == len(chunks_second)
    # The seed session itself is unaffected by user clones.
    assert vec.count_session(SEED_SESSION_ID) > 0


def test_initialize_chunk_count_matches_response(seeded_client, stores):
    """Reported chunk_count must equal what we actually persisted."""
    body = seeded_client.post("/api/v1/demo/initialize", json={}).json()["data"]
    sid = UUID(body["session_id"])
    _vec, meta = stores
    assert body["chunk_count"] == len(meta.list_chunks(sid))
