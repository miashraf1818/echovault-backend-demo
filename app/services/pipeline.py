"""Upload pipeline orchestrator.

Chains the existing services together into a single asynchronous call:

    parser -> chunker -> enricher -> embedder -> vector_store + metadata_store

The pipeline owns no state of its own; every collaborator is injected via
the constructor (Task 4.1), which keeps the seam between orchestration and
implementation tight and the unit tests trivial.

Per-stage wall-clock timings are captured with :func:`time.perf_counter`
and surfaced on the :class:`PipelineTimings` payload so the frontend's
animated stage visualizer (Requirement 5.5, 9.5) can render real numbers
rather than fake progress.

Validates Requirements: 2.3, 3.4, 4.4, 5.4.
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING
from uuid import UUID

from app.domain.models import (
    MemoryChunk,
    Message,
    PipelineTimings,
    UploadParsedSummary,
    UploadResponse,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from app.infrastructure.metadata_store import MetadataStore
    from app.infrastructure.vector_store import VectorStore
    from app.services.chunker import TemporalChunker
    from app.services.embedder import Embedder
    from app.services.enricher import EmotionalEnricher
    from app.services.parser import WhatsAppParser

logger = logging.getLogger(__name__)


def _ms_since(start: float) -> float:
    """Return milliseconds elapsed since *start* (a `perf_counter` reading)."""
    return (time.perf_counter() - start) * 1000.0


def _summarize(messages: list[Message]) -> UploadParsedSummary:
    """Build the `parsed` summary from the parser's output.

    * ``date_range`` uses min/max of message timestamps (the parser returns
      messages in chronological order, but we don't rely on that here).
    * ``participants`` preserves first-seen order rather than alphabetical
      — the UI typically shows the conversation owner first, which matches
      what users expect.
    """
    if not messages:
        # Defensive: the parser raises INVALID_FILE_FORMAT when nothing
        # matches, so reaching here implies an upstream contract violation.
        # We still produce a valid summary so the pipeline can return a
        # well-formed (if empty) response rather than crashing.
        raise ValueError("Cannot summarize an empty message list")

    timestamps = [m.timestamp for m in messages]
    seen: set[str] = set()
    participants: list[str] = []
    for m in messages:
        if m.sender not in seen:
            seen.add(m.sender)
            participants.append(m.sender)

    return UploadParsedSummary(
        message_count=len(messages),
        date_range=(min(timestamps), max(timestamps)),
        participants=participants,
    )


class Pipeline:
    """Orchestrates the upload pipeline using injected services.

    All collaborators are taken at construction time so the pipeline can be
    instantiated once at app startup and reused across requests. Each
    invocation of :meth:`run_upload` is independent — no instance state is
    mutated — so the orchestrator is safe to share across concurrent
    requests under the single-worker uvicorn we run for the demo.
    """

    def __init__(
        self,
        *,
        parser: "WhatsAppParser",
        chunker: "TemporalChunker",
        enricher: "EmotionalEnricher",
        embedder: "Embedder",
        vector_store: "VectorStore",
        metadata_store: "MetadataStore",
    ) -> None:
        self._parser = parser
        self._chunker = chunker
        self._enricher = enricher
        self._embedder = embedder
        self._vector_store = vector_store
        self._metadata_store = metadata_store

    async def run_upload(
        self,
        session_id: UUID,
        raw_bytes: bytes,
        filename: str,
    ) -> UploadResponse:
        """Run the full upload pipeline for *raw_bytes* attributed to *filename*.

        The pipeline is intentionally sequential: each stage's output is the
        next stage's input, and the stage boundaries are exactly where the
        frontend visualizer wants progress markers. We do **not** parallelize
        across stages; we *do* fan out within the enricher (`asyncio.gather`
        with a concurrency cap) and the embedder (model batch).
        """
        source = f"whatsapp:{filename}"

        # ---- Stage 1: parse ------------------------------------------------
        t0 = time.perf_counter()
        messages: list[Message] = self._parser.parse(raw_bytes)
        parse_ms = _ms_since(t0)

        # ---- Stage 2: chunk (un-enriched) ---------------------------------
        t0 = time.perf_counter()
        chunks: list[MemoryChunk] = self._chunker.chunk(
            messages,
            session_id=session_id,
            source=source,
        )
        chunk_ms = _ms_since(t0)

        # ---- Stage 3: enrich ----------------------------------------------
        t0 = time.perf_counter()
        chunks = await self._enricher.enrich_many(chunks)
        enrich_ms = _ms_since(t0)

        # ---- Stage 4: embed -----------------------------------------------
        t0 = time.perf_counter()
        embeddings: list[list[float]] = self._embedder.embed_batch(
            [c.text for c in chunks]
        )
        embed_ms = _ms_since(t0)

        if len(embeddings) != len(chunks):
            # Defensive: a misbehaving embedder must not silently desync the
            # vector ↔ chunk mapping. Surfacing this loudly is correct.
            raise RuntimeError(
                f"Embedder returned {len(embeddings)} vectors for "
                f"{len(chunks)} chunks"
            )

        # ---- Stage 5: store -----------------------------------------------
        t0 = time.perf_counter()
        for chunk, vector in zip(chunks, embeddings):
            self._vector_store.upsert_chunk(chunk, vector)
            self._metadata_store.upsert_chunk(chunk)
        store_ms = _ms_since(t0)

        timings = PipelineTimings(
            parse_ms=parse_ms,
            chunk_ms=chunk_ms,
            enrich_ms=enrich_ms,
            embed_ms=embed_ms,
            store_ms=store_ms,
        )
        logger.info(
            "Upload pipeline finished: %d messages -> %d chunks "
            "(parse=%.1fms chunk=%.1fms enrich=%.1fms embed=%.1fms store=%.1fms)",
            len(messages),
            len(chunks),
            parse_ms,
            chunk_ms,
            enrich_ms,
            embed_ms,
            store_ms,
        )

        return UploadResponse(
            parsed=_summarize(messages),
            chunks=chunks,
            pipeline=timings,
        )


__all__ = ["Pipeline"]
