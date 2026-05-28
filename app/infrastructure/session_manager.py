"""Demo-session lifecycle manager.

The ``SessionManager`` is the single owner of the demo's ephemeral session
lifecycle:

* Anonymous sessions are created on ``POST /api/v1/demo/initialize`` (and on
  any direct ``create`` call) with a fixed TTL — defaulting to
  ``settings.session_ttl_hours`` — after which all of their data is purged
  (Requirement 11.4, 11.5).
* Lookups are served from a small in-memory cache that mirrors the SQLite
  ``session`` table. The cache is a pragmatic latency optimization for the
  hot per-request "do I know this session?" check; SQLite remains the
  source of truth, and reads fall through to the metadata store on a miss.
* The expiry sweep is the only path that mutates persisted session state
  on a timer. It drains the vector store *first*, then deletes the SQLite
  rows, so a partial failure leaves no orphaned vectors pointing at a
  missing session row.

Design notes
------------
* ``create`` accepts an optional ``session_id`` so the seed-loader script
  can deterministically recreate the demo template across restarts. New
  user sessions always pass ``None`` and get a fresh UUID4.
* ``is_expired`` returns ``True`` for unknown ids by design — callers
  use it as a "treat this id as gone" predicate, not as a presence check.
* ``sweep_expired`` is idempotent: re-invoking it after a successful sweep
  is a no-op because ``list_expired_sessions`` returns nothing.
* Concurrency: the in-memory cache is a plain dict because the demo runs
  with a single uvicorn worker. The background sweep task and request
  handlers cooperate via the asyncio event loop, not threads, so dict
  mutations don't need a lock.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

from app.config import Settings, get_settings
from app.infrastructure.metadata_store import MetadataStore, StoredSession
from app.infrastructure.vector_store import VectorStore

logger = logging.getLogger(__name__)


class SessionManager:
    """Owns demo session creation, lookup, and expiry cleanup.

    Parameters
    ----------
    metadata_store:
        SQLite-backed store that persists session rows (and chunk
        metadata, though this manager only touches the session table).
    vector_store:
        Qdrant-backed store from which session-scoped points are purged
        on expiry.
    ttl_hours:
        How long a freshly-created session lives before it becomes
        eligible for sweeping. Defaults to ``settings.session_ttl_hours``.
    """

    def __init__(
        self,
        metadata_store: MetadataStore,
        vector_store: VectorStore,
        ttl_hours: int | None = None,
    ) -> None:
        self._metadata = metadata_store
        self._vectors = vector_store
        # Resolve the TTL lazily so tests can monkeypatch settings without
        # having to also monkeypatch this module.
        self._ttl_hours: int = (
            ttl_hours if ttl_hours is not None else get_settings().session_ttl_hours
        )
        # In-memory mirror of recently-touched sessions. Always treat
        # SQLite as the authoritative store; this cache is purely for
        # avoiding a round-trip on the hot "does this session exist?"
        # path.
        self._cache: dict[UUID, StoredSession] = {}

    # ------------------------------------------------------------------ #
    # Construction helpers
    # ------------------------------------------------------------------ #

    @classmethod
    def from_settings(
        cls,
        metadata_store: MetadataStore,
        vector_store: VectorStore,
        settings: Settings | None = None,
    ) -> "SessionManager":
        cfg = settings or get_settings()
        return cls(
            metadata_store=metadata_store,
            vector_store=vector_store,
            ttl_hours=cfg.session_ttl_hours,
        )

    # ------------------------------------------------------------------ #
    # Public surface
    # ------------------------------------------------------------------ #

    def create(
        self,
        *,
        kind: str = "user",
        sources: list[str] | None = None,
        session_id: UUID | None = None,
    ) -> StoredSession:
        """Create a new session and persist it.

        ``session_id`` is generated as a UUID4 unless the caller passes one
        in — the seed loader uses that escape hatch so the seed template
        keeps a stable id across restarts. ``expires_at`` is computed as
        ``created_at + ttl_hours``; both values are stored in UTC.
        """
        sid = session_id or uuid4()
        created_at = _utcnow()
        expires_at = created_at + timedelta(hours=self._ttl_hours)
        stored = self._metadata.upsert_session(
            session_id=sid,
            created_at=created_at,
            expires_at=expires_at,
            kind=kind,
            sources=list(sources or []),
        )
        self._cache[stored.session_id] = stored
        logger.info(
            "Created session %s (kind=%s, expires_at=%s)",
            stored.session_id,
            stored.kind,
            stored.expires_at.isoformat(),
        )
        return stored

    def get(self, session_id: UUID) -> StoredSession | None:
        """Return a session by id, or ``None`` if it does not exist.

        Checks the in-memory cache first and falls back to SQLite. A
        successful SQLite read repopulates the cache so subsequent lookups
        skip the round-trip.
        """
        cached = self._cache.get(session_id)
        if cached is not None:
            return cached
        stored = self._metadata.get_session(session_id)
        if stored is not None:
            self._cache[session_id] = stored
        return stored

    def is_expired(self, session_id: UUID, now: datetime | None = None) -> bool:
        """Return ``True`` for unknown or expired sessions.

        Callers (e.g. the request-level session guard) use this as a
        single check that conflates "unknown id" with "expired id" because
        both should produce ``SESSION_NOT_FOUND`` from the user's
        perspective.
        """
        moment = _to_utc(now) if now is not None else _utcnow()
        stored = self.get(session_id)
        if stored is None:
            return True
        return _to_utc(stored.expires_at) <= moment

    def sweep_expired(self, now: datetime | None = None) -> int:
        """Drop every expired user session's data and return the count swept.

        For each expired session the manager:

        1. Calls ``vector_store.delete_session(session_id)`` so all
           Qdrant points are gone before anything else.
        2. Calls ``metadata_store.delete_session(session_id)`` to remove
           the session row and any straggling chunk metadata.
        3. Evicts the session from the in-memory cache.

        If a vector-store delete raises, we log and skip the SQLite
        delete for that session — re-running the sweep retries cleanly
        because the session row is still present and ``list_expired_sessions``
        will surface it again next tick.
        """
        moment = _to_utc(now) if now is not None else _utcnow()
        expired = self._metadata.list_expired_sessions(now=moment)
        swept = 0
        for session in expired:
            sid = session.session_id
            try:
                self._vectors.delete_session(sid)
            except Exception:  # noqa: BLE001 - keep sweeping other sessions
                logger.exception(
                    "vector_store.delete_session failed for %s; will retry on next sweep",
                    sid,
                )
                continue
            self._metadata.delete_session(sid)
            self._cache.pop(sid, None)
            swept += 1
        if swept:
            logger.info("Swept %d expired session(s) at %s", swept, moment.isoformat())
        return swept


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _utcnow() -> datetime:
    """Return the current time as a tz-aware UTC datetime."""
    return datetime.now(timezone.utc)


def _to_utc(value: datetime) -> datetime:
    """Normalize a datetime to UTC with explicit tzinfo.

    Mirrors the helper in :mod:`app.infrastructure.metadata_store` so that
    any datetime crossing the manager boundary lands in a single,
    predictable timezone before comparisons.
    """
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


__all__ = ["SessionManager"]
