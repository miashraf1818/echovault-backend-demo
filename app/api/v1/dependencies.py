"""FastAPI dependency providers for the v1 API.

Centralizes the lazy construction of singletons used across multiple routers:

* :class:`MetadataStore` (SQLite)
* :class:`VectorStore` (embedded Qdrant)
* :class:`SessionManager` (in-memory + SQLite-backed lifecycle)
* :class:`Embedder` (BGE-small-en-v1.5, lazy)
* :class:`EmotionalEnricher` (Groq-backed, JSON mode)
* :class:`Pipeline` (the upload orchestrator)

The providers are wrapped in :func:`functools.lru_cache` so they behave like
process-wide singletons in production. In tests each provider is overridden
via ``app.dependency_overrides[...]`` (see the integration tests) and the
caches stay untouched, which keeps test isolation clean and means a single
``create_app()`` invocation per test is sufficient.

A reusable :func:`require_session_id` dependency parses the ``X-Session-Id``
header, validates the UUID, and rejects unknown / expired sessions with the
documented :class:`ApiError` codes (``MISSING_SESSION``, ``SESSION_NOT_FOUND``).
Routers that need a validated session simply ``Depends(require_session_id)``.
"""

from __future__ import annotations

from functools import lru_cache
from uuid import UUID

from fastapi import Depends, Header

from app.errors import ApiError
from app.infrastructure.metadata_store import MetadataStore
from app.infrastructure.session_manager import SessionManager
from app.infrastructure.vector_store import VectorStore
from app.services.chunker import TemporalChunker
from app.services.embedder import Embedder
from app.services.enricher import EmotionalEnricher
from app.services.parser import WhatsAppParser
from app.services.pipeline import Pipeline
from app.services.reflector import Reflector


# ---------------------------------------------------------------------------
# Singletons (production wiring)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def get_metadata_store() -> MetadataStore:
    """Process-wide :class:`MetadataStore` (SQLite) singleton."""
    return MetadataStore.from_settings()


@lru_cache(maxsize=1)
def get_vector_store() -> VectorStore:
    """Process-wide :class:`VectorStore` (embedded Qdrant) singleton."""
    return VectorStore.from_settings()


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    """Process-wide embedder selected by ``settings.embedding_provider``.

    Routes through :func:`app.services.embedder.get_embedder` so the
    same provider-selection logic (local vs. HuggingFace Inference)
    applies to request-time injection, the auto-seed boot hook, and the
    seed-script CLI. Returning the protocol type keeps callers decoupled
    from the concrete class so tests can swap in :class:`FakeEmbedder`
    via ``app.dependency_overrides`` without subclassing.
    """
    from app.services.embedder import get_embedder as _select_embedder

    return _select_embedder()


@lru_cache(maxsize=1)
def get_session_manager() -> SessionManager:
    """Process-wide :class:`SessionManager` singleton.

    Composes the metadata + vector stores so the lifecycle helpers operate
    against the same backing storage as everything else in the request path.
    """
    return SessionManager.from_settings(
        metadata_store=get_metadata_store(),
        vector_store=get_vector_store(),
    )


@lru_cache(maxsize=1)
def get_enricher() -> EmotionalEnricher:
    """Process-wide enricher backed by the real Groq client.

    The Groq SDK is constructed lazily inside :class:`GroqClient`; tests that
    don't have a Groq key override this dependency with a fake client.
    """
    from app.infrastructure.groq_client import get_groq_client

    return EmotionalEnricher(get_groq_client())


@lru_cache(maxsize=1)
def get_reflector() -> Reflector:
    """Process-wide :class:`Reflector` singleton.

    Wires the reflector against the same Groq client / embedder / stores
    used elsewhere in the request path. The internal grounding validator
    is constructed by ``Reflector`` itself with the same Groq client.
    """
    from app.infrastructure.groq_client import get_groq_client

    return Reflector(
        groq=get_groq_client(),
        embedder=get_embedder(),
        vector_store=get_vector_store(),
        metadata_store=get_metadata_store(),
    )


@lru_cache(maxsize=1)
def get_pipeline() -> Pipeline:
    """Process-wide upload :class:`Pipeline` orchestrator.

    Wires together every collaborator the pipeline needs. Each collaborator
    is itself a singleton, so this stays cheap to call from a request
    handler that may also resolve the pieces individually.
    """
    return Pipeline(
        parser=WhatsAppParser(),
        chunker=TemporalChunker(),
        enricher=get_enricher(),
        embedder=get_embedder(),
        vector_store=get_vector_store(),
        metadata_store=get_metadata_store(),
    )


# ---------------------------------------------------------------------------
# Session-scoping dependency
# ---------------------------------------------------------------------------


def require_session_id(
    x_session_id: str | None = Header(default=None, alias="X-Session-Id"),
    sessions: SessionManager = Depends(get_session_manager),
) -> UUID:
    """Resolve and validate the ``X-Session-Id`` header.

    Returns the session id as a :class:`UUID` if the header is present, the
    value parses as a UUID, and the session is known and not expired.

    Raises
    ------
    ApiError
        ``MISSING_SESSION`` when the header is absent or empty.
        ``MISSING_SESSION`` when the value is present but isn't a valid UUID
        — the design treats malformed headers as missing rather than as a
        404, because the client never had a real session to begin with.
        ``SESSION_NOT_FOUND`` when the session is unknown or expired.
    """
    if not x_session_id or not x_session_id.strip():
        raise ApiError("MISSING_SESSION", "X-Session-Id header is required.")
    try:
        session_id = UUID(x_session_id.strip())
    except ValueError as e:
        raise ApiError(
            "MISSING_SESSION",
            "X-Session-Id header is not a valid UUID.",
        ) from e
    if sessions.is_expired(session_id):
        raise ApiError("SESSION_NOT_FOUND", "Session not found or expired.")
    return session_id


__all__ = [
    "get_metadata_store",
    "get_vector_store",
    "get_embedder",
    "get_session_manager",
    "get_enricher",
    "get_pipeline",
    "get_reflector",
    "require_session_id",
]
