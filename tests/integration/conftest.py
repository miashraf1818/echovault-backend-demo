"""Shared fixtures for the FastAPI integration test suite.

The fixtures here build a fresh :class:`fastapi.FastAPI` instance per test
with every collaborator pinned at ``tmp_path`` (Qdrant + SQLite) and the
LLM-touching dependencies replaced with deterministic in-process fakes:

* :class:`FakeGroqClient` — returns schema-valid JSON for the enricher.
* :class:`FakeEmbedder` — the deterministic 384-dim hash projection
  embedder shipped alongside the real BGE wrapper.

This keeps the integration tests fast, hermetic, and free of network /
model-download requirements.
"""

from __future__ import annotations

from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.v1.dependencies import (
    get_embedder,
    get_enricher,
    get_metadata_store,
    get_pipeline,
    get_session_manager,
    get_vector_store,
)
from app.infrastructure.metadata_store import MetadataStore
from app.infrastructure.session_manager import SessionManager
from app.infrastructure.vector_store import VectorStore
from app.main import create_app
from app.services.chunker import TemporalChunker
from app.services.embedder import FakeEmbedder
from app.services.enricher import EmotionalEnricher
from app.services.parser import WhatsAppParser
from app.services.pipeline import Pipeline


class FakeGroqClient:
    """Deterministic stand-in for :class:`GroqJsonClient`.

    Returns the same schema-valid payload for every call so the enricher
    decorates each chunk with a known tone/intensity/themes triple.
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
            "themes": ["growth", "career"],
        }


class TestStack:
    """Bundle of every test-owned collaborator + the configured app.

    Tests interact with the system through ``client`` (FastAPI ``TestClient``)
    and seed data through ``session_manager`` / ``pipeline`` / store handles.
    Holding everything together on one object keeps individual test bodies
    short and removes the need for half a dozen separate fixture parameters.
    """

    def __init__(
        self,
        *,
        app: FastAPI,
        client: TestClient,
        vector_store: VectorStore,
        metadata_store: MetadataStore,
        session_manager: SessionManager,
        embedder: FakeEmbedder,
        enricher: EmotionalEnricher,
        pipeline: Pipeline,
        groq: FakeGroqClient,
    ) -> None:
        self.app = app
        self.client = client
        self.vector_store = vector_store
        self.metadata_store = metadata_store
        self.session_manager = session_manager
        self.embedder = embedder
        self.enricher = enricher
        self.pipeline = pipeline
        self.groq = groq


@pytest.fixture
def stack(tmp_path) -> "TestStack":  # noqa: ANN001 - pytest fixture parameter
    """Build a fully-wired FastAPI stack against a ``tmp_path`` storage root."""
    vector_store = VectorStore(path=tmp_path / "qdrant")
    metadata_store = MetadataStore(db_path=tmp_path / "metadata.db")
    # Generous TTL — these tests do not exercise the expiry sweep.
    session_manager = SessionManager(
        metadata_store=metadata_store,
        vector_store=vector_store,
        ttl_hours=24,
    )

    groq = FakeGroqClient()
    embedder = FakeEmbedder()
    enricher = EmotionalEnricher(groq)
    pipeline = Pipeline(
        parser=WhatsAppParser(),
        chunker=TemporalChunker(),
        enricher=enricher,
        embedder=embedder,
        vector_store=vector_store,
        metadata_store=metadata_store,
    )

    app = create_app()
    app.dependency_overrides[get_vector_store] = lambda: vector_store
    app.dependency_overrides[get_metadata_store] = lambda: metadata_store
    app.dependency_overrides[get_session_manager] = lambda: session_manager
    app.dependency_overrides[get_embedder] = lambda: embedder
    app.dependency_overrides[get_enricher] = lambda: enricher
    app.dependency_overrides[get_pipeline] = lambda: pipeline

    client = TestClient(app)
    try:
        yield TestStack(
            app=app,
            client=client,
            vector_store=vector_store,
            metadata_store=metadata_store,
            session_manager=session_manager,
            embedder=embedder,
            enricher=enricher,
            pipeline=pipeline,
            groq=groq,
        )
    finally:
        client.close()
        vector_store.close()
        metadata_store.close()


__all__ = ["FakeGroqClient", "TestStack", "stack"]
