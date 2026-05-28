"""Qdrant-backed vector store for `MemoryChunk` embeddings.

This wraps `qdrant-client` in **local / embedded mode** (`QdrantClient(path=...)`)
so the demo stack stays zero-config: a single directory on disk holds the
collection. The embedding dimensionality is fixed at 384 to match the
BGE-small-en-v1.5 embedder used by `app.services.embedder`.

Public surface (per the design's "Components and Interfaces" table and
Task 3.9):

* :meth:`VectorStore.upsert_chunk` — write or overwrite a single chunk's
  vector + payload.
* :meth:`VectorStore.search` — session-scoped similarity search with optional
  metadata filters (tone, theme, date range).
* :meth:`VectorStore.delete_session` — drop every point belonging to a
  session, used by the expiry sweep (Requirement 11.5).

Design notes
------------
* **Single collection (`memories`)** with HNSW defaults and cosine distance.
  Per-session isolation is enforced via the `session_id` payload filter on
  every read (Property 7 in the design's correctness properties).
* **Payload schema** mirrors the design exactly: `session_id`, `source`,
  `text`, `start_time`, `end_time`, `primary_tone`, `intensity`, `themes`.
  All timestamps are serialized as ISO-8601 strings so Qdrant's
  `DatetimeRange` filter can operate on them directly.
* **Index hints** for `session_id`, `primary_tone`, `themes`, and
  `start_time` are issued at startup. Local/embedded Qdrant currently
  *ignores* payload indexes (and prints a warning), but issuing them keeps
  the code path identical when we swap in a real Qdrant server later.
* The store is **not** thread-safe in the embedded backend, which is fine
  for the demo: FastAPI runs a single uvicorn worker for this MVP.
"""

from __future__ import annotations

import logging
import os
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import UUID

from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

from app.config import Settings, get_settings
from app.domain.models import MemoryChunk, SearchFilters

if TYPE_CHECKING:  # pragma: no cover - typing only
    from collections.abc import Sequence

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: Name of the single Qdrant collection used by the demo. Per-session
#: isolation is enforced via payload filtering, not separate collections.
COLLECTION_NAME = "memories"

#: BGE-small-en-v1.5 emits 384-dimensional vectors. Hard-coded here because
#: changing the embedder is a coordinated migration, not a runtime knob.
VECTOR_SIZE = 384

#: Cosine similarity is the right metric for sentence-transformer outputs;
#: BGE models are trained with cosine in mind.
DISTANCE = qm.Distance.COSINE


# ---------------------------------------------------------------------------
# Search result
# ---------------------------------------------------------------------------


class VectorSearchHit:
    """A single hit returned by :meth:`VectorStore.search`.

    Lightweight dataclass-like container; we avoid a Pydantic model here to
    keep this module free of API-layer concerns. The service layer maps
    these into `SearchResultItem` for the wire response.
    """

    __slots__ = ("chunk_id", "score", "payload")

    def __init__(self, chunk_id: UUID, score: float, payload: dict[str, Any]) -> None:
        self.chunk_id = chunk_id
        self.score = score
        self.payload = payload

    def __repr__(self) -> str:  # pragma: no cover - trivial
        return f"VectorSearchHit(chunk_id={self.chunk_id}, score={self.score:.4f})"


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------


class VectorStore:
    """Thin wrapper around an embedded Qdrant client.

    Construct via :meth:`from_settings` in production code; the explicit
    ``__init__`` keeps tests trivial — they pass a ``tmp_path`` directly.
    """

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self._path = Path(path)
        self._path.mkdir(parents=True, exist_ok=True)
        self._client = QdrantClient(path=str(self._path))
        self._ensure_collection()
        self._ensure_indexes()

    # ------------------------------------------------------------------ #
    # Construction helpers
    # ------------------------------------------------------------------ #

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> "VectorStore":
        """Build a store from the application settings.

        This is the only call site the rest of the app should use.
        """
        cfg = settings or get_settings()
        return cls(path=cfg.qdrant_path)

    def close(self) -> None:
        """Release the local Qdrant handle (releases the directory lock).

        Idempotent — safe to call from FastAPI's shutdown hook.
        """
        try:
            self._client.close()
        except Exception:  # pragma: no cover - defensive
            logger.exception("Error while closing Qdrant client")

    # ------------------------------------------------------------------ #
    # Setup
    # ------------------------------------------------------------------ #

    def _ensure_collection(self) -> None:
        """Create the `memories` collection on first use; no-op afterwards."""
        if self._client.collection_exists(COLLECTION_NAME):
            return
        self._client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=qm.VectorParams(size=VECTOR_SIZE, distance=DISTANCE),
        )
        logger.info("Created Qdrant collection %r at %s", COLLECTION_NAME, self._path)

    def _ensure_indexes(self) -> None:
        """Best-effort payload indexes for filter pushdown.

        Local/embedded Qdrant warns that indexes are ineffective; we still
        register them so behavior is identical when we move to a real
        Qdrant server. Errors here are logged but never fatal — losing an
        index turns a filter into a full scan, not a correctness bug.

        We suppress the well-known "Payload indexes have no effect in the
        local Qdrant" warning so logs stay clean; the docstring above
        documents the tradeoff.
        """
        import warnings

        index_specs: list[tuple[str, qm.PayloadSchemaType]] = [
            ("session_id", qm.PayloadSchemaType.KEYWORD),
            ("primary_tone", qm.PayloadSchemaType.KEYWORD),
            ("themes", qm.PayloadSchemaType.KEYWORD),
            ("start_time", qm.PayloadSchemaType.DATETIME),
        ]
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r".*Payload indexes have no effect in the local Qdrant.*",
                category=UserWarning,
            )
            for field_name, schema in index_specs:
                try:
                    self._client.create_payload_index(
                        collection_name=COLLECTION_NAME,
                        field_name=field_name,
                        field_schema=schema,
                    )
                except Exception as exc:  # noqa: BLE001 - non-fatal
                    # Re-creating an existing index raises; treat as a no-op.
                    logger.debug("Payload index for %r skipped: %s", field_name, exc)

    # ------------------------------------------------------------------ #
    # Writes
    # ------------------------------------------------------------------ #

    def upsert_chunk(self, chunk: MemoryChunk, vector: "Sequence[float]") -> None:
        """Insert or overwrite a single chunk's vector + payload.

        The Qdrant point id is the chunk's UUID (as a string), which makes
        upserts truly idempotent — re-running the upload pipeline on the
        same input produces no duplicate points.
        """
        if len(vector) != VECTOR_SIZE:
            raise ValueError(
                f"Embedding has length {len(vector)}; expected {VECTOR_SIZE}"
            )

        payload = _build_payload(chunk)
        point = qm.PointStruct(
            id=str(chunk.chunk_id),
            vector=list(vector),
            payload=payload,
        )
        self._client.upsert(collection_name=COLLECTION_NAME, points=[point])

    # ------------------------------------------------------------------ #
    # Reads
    # ------------------------------------------------------------------ #

    def search(
        self,
        session_id: UUID,
        query_vec: "Sequence[float]",
        limit: int = 5,
        filters: SearchFilters | None = None,
    ) -> list[VectorSearchHit]:
        """Run a session-scoped similarity search.

        Parameters
        ----------
        session_id:
            Always applied as a hard filter so cross-session leakage is
            structurally impossible (Property 7).
        query_vec:
            Query embedding. Must match :data:`VECTOR_SIZE`.
        limit:
            Maximum number of hits to return. Caller is responsible for
            sane bounds; the API layer caps this at the model level
            (`SearchRequest.limit`).
        filters:
            Optional metadata constraints (tones, themes, date range) that
            are AND-ed with the session filter.

        Returns
        -------
        list[VectorSearchHit]
            Hits sorted by descending similarity (Property 8). Empty list
            if nothing matches.
        """
        if len(query_vec) != VECTOR_SIZE:
            raise ValueError(
                f"Query vector has length {len(query_vec)}; expected {VECTOR_SIZE}"
            )

        flt = _build_filter(session_id, filters)
        result = self._client.query_points(
            collection_name=COLLECTION_NAME,
            query=list(query_vec),
            query_filter=flt,
            limit=limit,
            with_payload=True,
        )

        hits: list[VectorSearchHit] = []
        for point in result.points:
            try:
                cid = UUID(str(point.id))
            except ValueError:
                # Skip any legacy/manual points that don't use UUID ids.
                logger.warning("Skipping non-UUID point id %r", point.id)
                continue
            hits.append(
                VectorSearchHit(
                    chunk_id=cid,
                    score=float(point.score),
                    payload=dict(point.payload or {}),
                )
            )
        return hits

    # ------------------------------------------------------------------ #
    # Deletes
    # ------------------------------------------------------------------ #

    def delete_session(self, session_id: UUID) -> None:
        """Delete every point whose payload matches *session_id*.

        Used by the expiry sweep (Requirement 11.5) and by tests that want
        a clean slate. Issuing the delete against an unknown session is a
        no-op, not an error.
        """
        self._client.delete(
            collection_name=COLLECTION_NAME,
            points_selector=qm.FilterSelector(
                filter=qm.Filter(
                    must=[
                        qm.FieldCondition(
                            key="session_id",
                            match=qm.MatchValue(value=str(session_id)),
                        )
                    ]
                ),
            ),
        )

    # ------------------------------------------------------------------ #
    # Test / introspection helpers
    # ------------------------------------------------------------------ #

    def count_session(self, session_id: UUID) -> int:
        """Return the number of points belonging to *session_id*.

        Helpful for tests asserting that `delete_session` actually drained
        the collection. Uses scroll rather than `count` because the local
        client returns approximate counts that lag behind writes.
        """
        flt = qm.Filter(
            must=[
                qm.FieldCondition(
                    key="session_id",
                    match=qm.MatchValue(value=str(session_id)),
                )
            ]
        )
        total = 0
        next_offset: Any = None
        while True:
            points, next_offset = self._client.scroll(
                collection_name=COLLECTION_NAME,
                scroll_filter=flt,
                limit=128,
                with_payload=False,
                with_vectors=False,
                offset=next_offset,
            )
            total += len(points)
            if next_offset is None:
                break
        return total


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _build_payload(chunk: MemoryChunk) -> dict[str, Any]:
    """Project a `MemoryChunk` onto the Qdrant payload schema.

    Only the fields the design enumerates are stored; constituent
    `messages` live in the metadata store (SQLite) and are recombined at
    rendering time, keeping the vector store payload compact.
    """
    return {
        "session_id": str(chunk.session_id),
        "source": chunk.source,
        "text": chunk.text,
        "start_time": _to_iso(chunk.start_time),
        "end_time": _to_iso(chunk.end_time),
        "primary_tone": chunk.primary_tone.value if chunk.primary_tone else None,
        "intensity": float(chunk.intensity),
        "themes": [t.value for t in chunk.themes],
    }


def _to_iso(value: datetime) -> str:
    """Serialize a datetime as ISO-8601 for Qdrant's datetime payloads."""
    return value.isoformat()


def _build_filter(
    session_id: UUID, filters: SearchFilters | None
) -> qm.Filter:
    """Compose the `must` clause for a session-scoped search.

    The session filter is always present; metadata filters are appended
    when non-empty. Empty lists in `filters.tones` or `filters.themes` are
    treated as "no constraint" rather than "match nothing", which matches
    user intuition when the UI clears a chip group.
    """
    must: list[qm.FieldCondition] = [
        qm.FieldCondition(
            key="session_id", match=qm.MatchValue(value=str(session_id))
        )
    ]

    if filters is None:
        return qm.Filter(must=must)

    if filters.tones:
        must.append(
            qm.FieldCondition(
                key="primary_tone",
                match=qm.MatchAny(any=[t.value for t in filters.tones]),
            )
        )

    if filters.themes:
        # `themes` is a list payload; MatchAny matches any element.
        must.append(
            qm.FieldCondition(
                key="themes",
                match=qm.MatchAny(any=[t.value for t in filters.themes]),
            )
        )

    if filters.date_from or filters.date_to:
        must.append(
            qm.FieldCondition(
                key="start_time",
                range=qm.DatetimeRange(
                    gte=filters.date_from,
                    lte=filters.date_to,
                ),
            )
        )

    return qm.Filter(must=must)


__all__ = [
    "COLLECTION_NAME",
    "VECTOR_SIZE",
    "VectorSearchHit",
    "VectorStore",
]
