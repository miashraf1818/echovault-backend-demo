"""`/api/v1/memories/...` endpoints.

This module exposes the two halves of the memory surface:

* ``POST /api/v1/memories/upload`` (Task 4.2) — multipart text upload that
  runs the full RAG pipeline (parse -> chunk -> enrich -> embed -> store) and
  returns the standard envelope.
* ``POST /api/v1/memories/search`` (Task 4.3) — natural-language query that
  embeds the prompt and searches the session-scoped Qdrant collection,
  returning the top-N hits with similarity scores in non-increasing order.

Both routes share a small set of contracts:

* The ``X-Session-Id`` header is required and validated through
  :func:`app.api.v1.dependencies.require_session_id`. Missing or invalid
  values surface ``MISSING_SESSION``; unknown / expired sessions surface
  ``SESSION_NOT_FOUND``.
* Successful responses are wrapped in :func:`app.errors.ok` so the JSON shape
  matches the project-wide ``{ status, data, error }`` envelope.
* Errors raise :class:`app.errors.ApiError`; the registered exception
  handlers (see :mod:`app.errors`) translate those into the same envelope
  with the appropriate HTTP status.
"""

from __future__ import annotations

import logging
from typing import Any
from uuid import UUID

from fastapi import APIRouter, Depends, File, UploadFile

from app.api.v1.dependencies import (
    get_embedder,
    get_metadata_store,
    get_pipeline,
    get_vector_store,
    require_session_id,
)
from app.config import Settings, get_settings
from app.domain.models import (
    SearchRequest,
    SearchResponse,
    SearchResultItem,
    UploadResponse,
)
from app.errors import ApiError, ok
from app.infrastructure.metadata_store import MetadataStore
from app.infrastructure.vector_store import VectorStore
from app.services.embedder import Embedder
from app.services.pipeline import Pipeline

logger = logging.getLogger(__name__)


# Note: the global ``/api/v1`` prefix is added in :mod:`app.main` when the
# router is included, so we only declare the local prefix here.
router = APIRouter(prefix="/memories", tags=["memories"])


# ---------------------------------------------------------------------------
# Upload — Task 4.2
# ---------------------------------------------------------------------------


@router.post("/upload")
async def upload_memories(
    file: UploadFile = File(...),
    session_id: UUID = Depends(require_session_id),
    pipeline: Pipeline = Depends(get_pipeline),
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    """Run the full upload pipeline for an uploaded WhatsApp ``.txt`` export.

    The route enforces the demo-wide upload size cap before handing the file
    off to the parser; rejecting oversized payloads at the edge keeps the
    parser's input bounded and matches the documented ``FILE_TOO_LARGE``
    contract (Requirement 2.5).

    Validates Requirements: 2.1, 2.5, 5.4.
    """
    raw = await file.read()
    max_bytes = settings.max_upload_mb * 1024 * 1024
    if len(raw) > max_bytes:
        raise ApiError(
            "FILE_TOO_LARGE",
            f"Upload exceeds the {settings.max_upload_mb} MB limit.",
        )

    # ``filename`` may be missing for synthesized uploads (rare, but possible
    # via raw multipart). Fall back to a generic name so the chunker has a
    # sensible source string.
    filename = file.filename or "upload.txt"

    response: UploadResponse = await pipeline.run_upload(
        session_id=session_id,
        raw_bytes=raw,
        filename=filename,
    )
    # Pydantic models serialize cleanly inside the envelope helper; we use
    # ``model_dump(mode="json")`` so UUIDs and datetimes become strings, which
    # mirrors the OpenAPI schema the frontend codegen consumes.
    return ok(response.model_dump(mode="json"))


# ---------------------------------------------------------------------------
# Search — Task 4.3
# ---------------------------------------------------------------------------


@router.post("/search")
def search_memories(
    body: SearchRequest,
    session_id: UUID = Depends(require_session_id),
    embedder: Embedder = Depends(get_embedder),
    vector_store: VectorStore = Depends(get_vector_store),
    metadata_store: MetadataStore = Depends(get_metadata_store),
) -> dict[str, Any]:
    """Embed *body.query* and return the top-N matching chunks.

    The vector store enforces session isolation structurally — every search
    pushes a ``session_id`` filter into Qdrant — so cross-session leakage is
    impossible regardless of what the LLM might suggest later.

    Hits returned by the vector store carry a compact payload (text, source,
    timestamps, emotional metadata). To return the full :class:`MemoryChunk`
    shape the frontend renders, each hit is hydrated from the metadata store
    by ``chunk_id``. The envelope includes the similarity score alongside the
    chunk, which the frontend uses to render the relevance badge.

    Results are returned in non-increasing similarity order (Property 8 /
    Requirement 6.4) — Qdrant's ``query_points`` already returns hits ranked
    by score descending, so we simply preserve that order.

    Validates Requirements: 6.1, 6.2, 6.3, 6.4.
    """
    query_vec = embedder.embed(body.query)

    hits = vector_store.search(
        session_id=session_id,
        query_vec=query_vec,
        limit=body.limit,
        filters=body.filters,
    )

    items: list[SearchResultItem] = []
    for hit in hits:
        chunk = metadata_store.get_chunk(hit.chunk_id)
        if chunk is None:
            # The two stores can theoretically disagree if a chunk row was
            # deleted out from under the vector index (e.g. a partial
            # session sweep). Skip the orphan rather than synthesizing a
            # half-populated chunk; the response stays well-formed.
            logger.warning(
                "Vector hit %s has no metadata row; skipping in search response",
                hit.chunk_id,
            )
            continue
        # Qdrant cosine similarity ranges in [-1, 1] for normalized vectors,
        # but the wire schema (and the frontend's relevance badge) treats
        # the score as a [0, 1] confidence value. Clamping preserves the
        # non-increasing ordering invariant (Property 8) because we only
        # ever map ``hit.score`` monotonically.
        clamped = max(0.0, min(1.0, hit.score))
        items.append(SearchResultItem(chunk=chunk, score=clamped))

    response = SearchResponse(results=items)
    return ok(response.model_dump(mode="json"))


__all__ = ["router"]
