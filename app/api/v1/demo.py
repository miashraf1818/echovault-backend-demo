"""``/api/v1/demo`` router — the "Try with sample data" entry point.

A single endpoint lives here, ``POST /api/v1/demo/initialize``. It clones
the bundled seed session into a fresh user session so each visitor lands
in an isolated playground that is already chunked, embedded, and ready
for search/reflection.

The seed session is built once by ``scripts/seed_demo.py`` (`make seed`)
or, in tests, by ``app.services.demo_seed.build_seed_session``. If the
endpoint is hit before either has run, it returns ``DEPENDENCY_DOWN``
with a message pointing at ``make seed`` — preferable to silently
returning an empty session.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends

from app.api.v1.dependencies import (
    get_embedder,
    get_metadata_store,
    get_session_manager,
    get_vector_store,
)
from app.domain.models import InitializeDemoRequest, InitializeDemoResponse
from app.errors import ApiError, ok
from app.infrastructure.metadata_store import MetadataStore
from app.infrastructure.session_manager import SessionManager
from app.infrastructure.vector_store import VectorStore
from app.services.demo_seed import (
    SEED_SESSION_ID,
    SUGGESTED_QUESTIONS,
    clone_seed_into_session,
)
from app.services.embedder import Embedder

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/demo", tags=["demo"])


@router.post("/initialize")
def initialize_demo(
    _body: InitializeDemoRequest | None = None,
    metadata_store: MetadataStore = Depends(get_metadata_store),
    vector_store: VectorStore = Depends(get_vector_store),
    embedder: Embedder = Depends(get_embedder),
    sessions: SessionManager = Depends(get_session_manager),
) -> dict:
    """Create a fresh demo session pre-loaded with the seed dataset.

    Returns the standard envelope wrapping an :class:`InitializeDemoResponse`.

    Raises
    ------
    ApiError(DEPENDENCY_DOWN)
        When the seed session has not been built yet (i.e., ``make seed``
        was never run in this deployment). The message includes the fix.
    """
    seed_session = metadata_store.get_session(SEED_SESSION_ID)
    seed_chunks = metadata_store.list_chunks(SEED_SESSION_ID)
    if seed_session is None or not seed_chunks:
        raise ApiError(
            "DEPENDENCY_DOWN",
            "Demo seed not initialized. Run `make seed` first.",
        )

    new_session = sessions.create(kind="user", sources=list(seed_session.sources))

    cloned_chunks = clone_seed_into_session(
        new_session.session_id,
        seed_chunks,
        embedder=embedder,
        vector_store=vector_store,
        metadata_store=metadata_store,
    )

    # Use the freshly-cloned chunks (rather than re-querying SQLite) so the
    # response stays consistent with the actual write we just performed.
    sources = sorted({c.source for c in cloned_chunks})

    body = InitializeDemoResponse(
        session_id=new_session.session_id,
        expires_at=new_session.expires_at,
        chunk_count=len(cloned_chunks),
        sources=sources,
        suggested_questions=list(SUGGESTED_QUESTIONS),
        chunks=cloned_chunks,
    )
    logger.info(
        "Demo session %s initialized with %d cloned chunks",
        new_session.session_id,
        len(cloned_chunks),
    )
    return ok(body.model_dump(mode="json"))


__all__ = ["router"]
