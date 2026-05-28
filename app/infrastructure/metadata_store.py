"""SQLite-backed relational store for sessions and chunk metadata.

The vector store (Qdrant) holds embeddings and a compact payload for
filter-pushdown. Everything else — full message lists, session lifecycle
rows, source bookkeeping — lives here. This split mirrors the design's
"Pragmatic deviations" table: SQLite stays zero-config, Qdrant stays
focused on similarity search.

What lives where
----------------
* Vector store (Qdrant payload): `session_id`, `source`, `text`,
  `start_time`, `end_time`, `primary_tone`, `intensity`, `themes`.
* Metadata store (SQLite, this module):
    - `session` rows — lifecycle metadata for each demo session.
    - `chunk` rows — chunk metadata + the JSON-serialized `messages`
      list, recombined for chunk-card rendering.

Notes
-----
* SQLModel composes SQLAlchemy + Pydantic; we get typed ORM models with
  Pydantic validation for free.
* The schema is intentionally narrow. We don't model citations or
  reflections here — those are stateless responses computed from chunks.
* Concurrency: SQLite + the bundled SQLAlchemy connection pool is fine
  for the single-worker demo. We enable `check_same_thread=False` so
  FastAPI's threadpool can hold the engine across requests.
* JSON columns: SQLAlchemy's portable `JSON` type is used for `messages`,
  `themes`, and `sources`. SQLite stores these as TEXT and round-trips
  them through `json.loads`/`json.dumps` automatically.
* Timezones: SQLite's ``DateTime`` column does not preserve tzinfo. We
  normalize all datetimes to UTC on write and re-attach UTC on read so
  callers can rely on consistent, tz-aware values on both sides.
"""

from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import UUID

from pydantic import BaseModel
from sqlalchemy import JSON, Column, DateTime, String
from sqlalchemy.engine import Engine
from sqlmodel import Field, Session, SQLModel, create_engine, delete, select

from app.config import Settings, get_settings
from app.domain.models import MemoryChunk, Message

if TYPE_CHECKING:  # pragma: no cover - typing only
    from collections.abc import Iterator

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


class SessionRow(SQLModel, table=True):
    """One row per demo session.

    The `kind` column distinguishes the seeded demo template ("seed") from
    user-created clones ("user"); the expiry sweep uses this so the seed
    session is never garbage-collected.
    """

    __tablename__ = "session"

    # Stored as the canonical UUID string so JOINs against `chunk.session_id`
    # are straightforward and human-readable in the SQLite shell.
    session_id: str = Field(
        sa_column=Column(String, primary_key=True),
    )
    created_at: datetime = Field(sa_column=Column(DateTime, nullable=False))
    expires_at: datetime = Field(sa_column=Column(DateTime, nullable=False))
    kind: str = Field(default="user", sa_column=Column(String, nullable=False))
    sources: list[str] = Field(default_factory=list, sa_column=Column(JSON, nullable=False))


class ChunkRow(SQLModel, table=True):
    """Relational mirror of a `MemoryChunk`.

    The full message list and themes are stored as JSON columns so the
    chunker's output can be hydrated back into a `MemoryChunk` without a
    second round-trip to Qdrant.
    """

    __tablename__ = "chunk"

    chunk_id: str = Field(sa_column=Column(String, primary_key=True))
    session_id: str = Field(sa_column=Column(String, index=True, nullable=False))
    source: str = Field(sa_column=Column(String, nullable=False))
    text: str
    messages: list[dict[str, Any]] = Field(
        default_factory=list,
        sa_column=Column(JSON, nullable=False),
    )
    start_time: datetime = Field(sa_column=Column(DateTime, nullable=False))
    end_time: datetime = Field(sa_column=Column(DateTime, nullable=False))
    boundary_reason: str = Field(sa_column=Column(String, nullable=False))
    primary_tone: str | None = Field(default=None, sa_column=Column(String, nullable=True))
    intensity: float = 0.0
    themes: list[str] = Field(default_factory=list, sa_column=Column(JSON, nullable=False))


# ---------------------------------------------------------------------------
# Lightweight projection types
# ---------------------------------------------------------------------------


class StoredSession(BaseModel):
    """Plain-Pydantic projection of a `SessionRow` for use across services.

    We expose a non-SQLModel type so callers don't accidentally depend on
    an attached ORM session.
    """

    session_id: UUID
    created_at: datetime
    expires_at: datetime
    kind: str
    sources: list[str]


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------


class MetadataStore:
    """Façade over the SQLite database.

    Construct via :meth:`from_settings`. Tests pass an explicit ``db_path``
    or use the in-memory dialect (``"sqlite://"`` form via ``echo=True``
    is intentionally not exposed; tests should point at ``tmp_path``).
    """

    def __init__(self, db_path: str | os.PathLike[str]) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        # `check_same_thread=False` lets uvicorn's threadpool reuse the
        # engine across requests; SQLAlchemy serializes via its pool.
        self._engine: Engine = create_engine(
            f"sqlite:///{self._db_path}",
            connect_args={"check_same_thread": False},
        )
        SQLModel.metadata.create_all(self._engine)

    # ------------------------------------------------------------------ #
    # Construction helpers
    # ------------------------------------------------------------------ #

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> "MetadataStore":
        cfg = settings or get_settings()
        return cls(db_path=cfg.metadata_db_path)

    def close(self) -> None:
        """Dispose the engine. Idempotent."""
        try:
            self._engine.dispose()
        except Exception:  # pragma: no cover - defensive
            logger.exception("Error while disposing SQLite engine")

    @contextmanager
    def _session(self) -> "Iterator[Session]":
        with Session(self._engine) as s:
            yield s

    # ------------------------------------------------------------------ #
    # Sessions
    # ------------------------------------------------------------------ #

    def upsert_session(
        self,
        *,
        session_id: UUID,
        created_at: datetime,
        expires_at: datetime,
        kind: str = "user",
        sources: list[str] | None = None,
    ) -> StoredSession:
        """Insert or refresh a session row.

        The `sources` list grows as the user uploads additional files; this
        method overwrites it on every call so the caller is responsible for
        merging if they want append semantics.
        """
        created_at = _to_utc(created_at)
        expires_at = _to_utc(expires_at)
        with self._session() as s:
            row = s.get(SessionRow, str(session_id))
            if row is None:
                row = SessionRow(
                    session_id=str(session_id),
                    created_at=created_at,
                    expires_at=expires_at,
                    kind=kind,
                    sources=list(sources or []),
                )
                s.add(row)
            else:
                row.created_at = created_at
                row.expires_at = expires_at
                row.kind = kind
                row.sources = list(sources or [])
            s.commit()
            s.refresh(row)
            return _row_to_session(row)

    def get_session(self, session_id: UUID) -> StoredSession | None:
        with self._session() as s:
            row = s.get(SessionRow, str(session_id))
            return _row_to_session(row) if row else None

    def list_expired_sessions(self, now: datetime) -> list[StoredSession]:
        """Return user sessions whose `expires_at` is at or before *now*.

        Seed sessions are excluded so the demo template survives sweeps.
        """
        now = _to_utc(now)
        with self._session() as s:
            stmt = select(SessionRow).where(
                SessionRow.expires_at <= now,
                SessionRow.kind != "seed",
            )
            return [_row_to_session(r) for r in s.exec(stmt).all()]

    def delete_session(self, session_id: UUID) -> int:
        """Remove a session and all of its chunks. Returns chunks deleted."""
        with self._session() as s:
            chunks_deleted = s.exec(
                select(ChunkRow).where(ChunkRow.session_id == str(session_id))
            ).all()
            for c in chunks_deleted:
                s.delete(c)
            row = s.get(SessionRow, str(session_id))
            if row is not None:
                s.delete(row)
            s.commit()
            return len(chunks_deleted)

    # ------------------------------------------------------------------ #
    # Chunks
    # ------------------------------------------------------------------ #

    def upsert_chunk(self, chunk: MemoryChunk) -> None:
        """Insert or overwrite a chunk row keyed by `chunk_id`."""
        with self._session() as s:
            existing = s.get(ChunkRow, str(chunk.chunk_id))
            data = _chunk_to_row_dict(chunk)
            if existing is None:
                s.add(ChunkRow(**data))
            else:
                for field, value in data.items():
                    setattr(existing, field, value)
            s.commit()

    def get_chunk(self, chunk_id: UUID) -> MemoryChunk | None:
        with self._session() as s:
            row = s.get(ChunkRow, str(chunk_id))
            return _row_to_chunk(row) if row else None

    def list_chunks(self, session_id: UUID) -> list[MemoryChunk]:
        with self._session() as s:
            stmt = (
                select(ChunkRow)
                .where(ChunkRow.session_id == str(session_id))
                .order_by(ChunkRow.start_time)
            )
            return [_row_to_chunk(r) for r in s.exec(stmt).all()]

    def delete_chunks_for_session(self, session_id: UUID) -> int:
        """Drop every chunk for *session_id* without touching the session row.

        Used by `delete_session` and by tests that want to reset a session's
        chunks while keeping the lifecycle row.
        """
        with self._session() as s:
            stmt = delete(ChunkRow).where(ChunkRow.session_id == str(session_id))
            result = s.exec(stmt)
            s.commit()
            # `result.rowcount` works on SQLite for delete statements.
            return int(getattr(result, "rowcount", 0) or 0)


# ---------------------------------------------------------------------------
# Row <-> domain conversions
# ---------------------------------------------------------------------------


def _to_utc(value: datetime) -> datetime:
    """Normalize a datetime to UTC with explicit tzinfo.

    Naive datetimes are assumed to already represent UTC; aware datetimes
    are converted. SQLite drops tzinfo on write, so this keeps the on-disk
    representation in a single, predictable timezone.
    """
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _from_storage(value: datetime) -> datetime:
    """Re-attach UTC tzinfo to a datetime read from SQLite."""
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value


def _row_to_session(row: SessionRow) -> StoredSession:
    return StoredSession(
        session_id=UUID(row.session_id),
        created_at=_from_storage(row.created_at),
        expires_at=_from_storage(row.expires_at),
        kind=row.kind,
        sources=list(row.sources or []),
    )


def _chunk_to_row_dict(chunk: MemoryChunk) -> dict[str, Any]:
    return {
        "chunk_id": str(chunk.chunk_id),
        "session_id": str(chunk.session_id),
        "source": chunk.source,
        "text": chunk.text,
        "messages": [_message_to_dict(m) for m in chunk.messages],
        "start_time": _to_utc(chunk.start_time),
        "end_time": _to_utc(chunk.end_time),
        "boundary_reason": chunk.boundary_reason.value,
        "primary_tone": chunk.primary_tone.value if chunk.primary_tone else None,
        "intensity": float(chunk.intensity),
        "themes": [t.value for t in chunk.themes],
    }


def _row_to_chunk(row: ChunkRow) -> MemoryChunk:
    # Import locally to avoid a circular import surface — the enums live in
    # the domain layer and never need this module.
    from app.domain.enums import BoundaryReason, EmotionalTone, ThematicTag

    return MemoryChunk(
        chunk_id=UUID(row.chunk_id),
        session_id=UUID(row.session_id),
        source=row.source,
        text=row.text,
        messages=[_dict_to_message(m) for m in (row.messages or [])],
        start_time=_from_storage(row.start_time),
        end_time=_from_storage(row.end_time),
        boundary_reason=BoundaryReason(row.boundary_reason),
        primary_tone=EmotionalTone(row.primary_tone) if row.primary_tone else None,
        intensity=row.intensity,
        themes=[ThematicTag(t) for t in (row.themes or [])],
    )


def _message_to_dict(message: Message) -> dict[str, Any]:
    return {
        "sender": message.sender,
        "timestamp": _to_utc(message.timestamp).isoformat(),
        "content": message.content,
    }


def _dict_to_message(data: dict[str, Any]) -> Message:
    ts = datetime.fromisoformat(data["timestamp"])
    return Message(
        sender=data["sender"],
        timestamp=_from_storage(ts),
        content=data["content"],
    )


__all__ = [
    "ChunkRow",
    "MetadataStore",
    "SessionRow",
    "StoredSession",
]
