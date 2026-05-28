"""Unit tests for `app.infrastructure.session_manager.SessionManager`.

These tests exercise the public surface — `create`, `get`, `is_expired`,
`sweep_expired` — against a real SQLite-backed `MetadataStore` and a
`FakeVectorStore` stand-in so the test does not need to spin up an
embedded Qdrant directory.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

import pytest

from app.infrastructure.metadata_store import MetadataStore
from app.infrastructure.session_manager import SessionManager


# --------------------------------------------------------------------------- #
# Fakes
# --------------------------------------------------------------------------- #


class FakeVectorStore:
    """Records the session ids that `delete_session` was called with.

    Mirrors only the surface that `SessionManager` actually uses. We avoid
    spinning up a real Qdrant directory here because we're testing the
    manager's orchestration, not vector-store behavior.
    """

    def __init__(self) -> None:
        self.deleted_sessions: list[UUID] = []
        self.raise_on_delete: bool = False

    def delete_session(self, session_id: UUID) -> None:
        if self.raise_on_delete:
            raise RuntimeError("simulated qdrant failure")
        self.deleted_sessions.append(session_id)


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #


@pytest.fixture
def metadata(tmp_path) -> MetadataStore:
    store = MetadataStore(db_path=tmp_path / "metadata.db")
    yield store
    store.close()


@pytest.fixture
def vectors() -> FakeVectorStore:
    return FakeVectorStore()


@pytest.fixture
def manager(metadata: MetadataStore, vectors: FakeVectorStore) -> SessionManager:
    # Pin the TTL explicitly so tests are independent of `.env`.
    return SessionManager(metadata_store=metadata, vector_store=vectors, ttl_hours=1)


# --------------------------------------------------------------------------- #
# create()
# --------------------------------------------------------------------------- #


def test_create_returns_session_with_uuid_and_expiry(
    manager: SessionManager, metadata: MetadataStore
) -> None:
    stored = manager.create(kind="user", sources=["whatsapp:demo.txt"])

    assert isinstance(stored.session_id, UUID)
    assert stored.kind == "user"
    assert stored.sources == ["whatsapp:demo.txt"]
    # expires_at = created_at + ttl_hours (1h, per the manager fixture).
    assert stored.expires_at - stored.created_at == timedelta(hours=1)

    # Persisted in SQLite, not just cached in memory.
    persisted = metadata.get_session(stored.session_id)
    assert persisted is not None
    assert persisted.session_id == stored.session_id


def test_create_uses_supplied_session_id_when_provided(manager: SessionManager) -> None:
    sid = uuid4()
    stored = manager.create(session_id=sid, kind="seed")
    assert stored.session_id == sid
    assert stored.kind == "seed"


def test_create_caches_session_for_subsequent_lookup(
    manager: SessionManager, metadata: MetadataStore
) -> None:
    stored = manager.create()

    # Replace the metadata store on the manager with a sentinel that
    # would error if called — proves the second `get` is served from cache.
    class _Boom:
        def get_session(self, _sid):  # pragma: no cover - defensive
            raise AssertionError("get_session should not have been called")

    manager._metadata = _Boom()  # type: ignore[assignment]
    cached = manager.get(stored.session_id)
    assert cached is not None
    assert cached.session_id == stored.session_id


# --------------------------------------------------------------------------- #
# get()
# --------------------------------------------------------------------------- #


def test_get_returns_none_for_unknown_session(manager: SessionManager) -> None:
    assert manager.get(uuid4()) is None


def test_get_falls_through_to_metadata_store_on_cache_miss(
    metadata: MetadataStore, vectors: FakeVectorStore
) -> None:
    """A fresh SessionManager should still see sessions written directly to SQLite."""
    sid = uuid4()
    base = datetime(2024, 1, 1, 12, 0, tzinfo=timezone.utc)
    metadata.upsert_session(
        session_id=sid,
        created_at=base,
        expires_at=base + timedelta(hours=1),
        kind="user",
    )

    manager = SessionManager(metadata_store=metadata, vector_store=vectors, ttl_hours=1)
    fetched = manager.get(sid)
    assert fetched is not None
    assert fetched.session_id == sid


# --------------------------------------------------------------------------- #
# is_expired()
# --------------------------------------------------------------------------- #


def test_is_expired_returns_true_for_unknown_session(manager: SessionManager) -> None:
    assert manager.is_expired(uuid4()) is True


def test_is_expired_false_for_fresh_session(manager: SessionManager) -> None:
    stored = manager.create()
    # `now` strictly before expires_at -> not expired.
    assert manager.is_expired(stored.session_id, now=stored.created_at) is False


def test_is_expired_true_at_or_after_expiry(manager: SessionManager) -> None:
    stored = manager.create()
    at_expiry = stored.expires_at
    past_expiry = stored.expires_at + timedelta(seconds=1)
    assert manager.is_expired(stored.session_id, now=at_expiry) is True
    assert manager.is_expired(stored.session_id, now=past_expiry) is True


def test_is_expired_handles_naive_datetime(manager: SessionManager) -> None:
    """Naive datetimes are treated as UTC (mirrors metadata_store behavior)."""
    stored = manager.create()
    naive_past = stored.expires_at.replace(tzinfo=None) + timedelta(hours=1)
    assert manager.is_expired(stored.session_id, now=naive_past) is True


# --------------------------------------------------------------------------- #
# sweep_expired()
# --------------------------------------------------------------------------- #


def test_sweep_expired_deletes_vector_then_metadata(
    metadata: MetadataStore, vectors: FakeVectorStore
) -> None:
    base = datetime(2024, 1, 1, tzinfo=timezone.utc)
    expired_sid = uuid4()
    fresh_sid = uuid4()
    metadata.upsert_session(
        session_id=expired_sid,
        created_at=base,
        expires_at=base + timedelta(minutes=30),
        kind="user",
    )
    metadata.upsert_session(
        session_id=fresh_sid,
        created_at=base,
        expires_at=base + timedelta(hours=10),
        kind="user",
    )

    manager = SessionManager(metadata_store=metadata, vector_store=vectors, ttl_hours=1)
    swept = manager.sweep_expired(now=base + timedelta(hours=1))

    assert swept == 1
    assert vectors.deleted_sessions == [expired_sid]
    # SQLite row gone.
    assert metadata.get_session(expired_sid) is None
    # Fresh session is untouched.
    assert metadata.get_session(fresh_sid) is not None


def test_sweep_expired_skips_seed_sessions(
    metadata: MetadataStore, vectors: FakeVectorStore
) -> None:
    base = datetime(2024, 1, 1, tzinfo=timezone.utc)
    seed_sid = uuid4()
    metadata.upsert_session(
        session_id=seed_sid,
        created_at=base,
        expires_at=base + timedelta(minutes=30),
        kind="seed",
    )

    manager = SessionManager(metadata_store=metadata, vector_store=vectors, ttl_hours=1)
    swept = manager.sweep_expired(now=base + timedelta(hours=1))

    assert swept == 0
    assert vectors.deleted_sessions == []
    assert metadata.get_session(seed_sid) is not None


def test_sweep_expired_evicts_cache(
    metadata: MetadataStore, vectors: FakeVectorStore
) -> None:
    manager = SessionManager(metadata_store=metadata, vector_store=vectors, ttl_hours=1)
    stored = manager.create()
    # Sanity: it lives in the cache after creation.
    assert manager.get(stored.session_id) is not None

    far_future = stored.expires_at + timedelta(hours=24)
    manager.sweep_expired(now=far_future)

    # After the sweep, the cache and SQLite should both forget the session.
    assert metadata.get_session(stored.session_id) is None
    assert manager.get(stored.session_id) is None


def test_sweep_expired_is_idempotent(
    metadata: MetadataStore, vectors: FakeVectorStore
) -> None:
    base = datetime(2024, 1, 1, tzinfo=timezone.utc)
    sid = uuid4()
    metadata.upsert_session(
        session_id=sid,
        created_at=base,
        expires_at=base + timedelta(minutes=30),
        kind="user",
    )

    manager = SessionManager(metadata_store=metadata, vector_store=vectors, ttl_hours=1)
    first = manager.sweep_expired(now=base + timedelta(hours=1))
    second = manager.sweep_expired(now=base + timedelta(hours=1))

    assert first == 1
    assert second == 0


def test_sweep_expired_skips_metadata_delete_when_vector_delete_raises(
    metadata: MetadataStore, vectors: FakeVectorStore
) -> None:
    """If Qdrant delete fails, the SQLite row is left intact for retry."""
    base = datetime(2024, 1, 1, tzinfo=timezone.utc)
    sid = uuid4()
    metadata.upsert_session(
        session_id=sid,
        created_at=base,
        expires_at=base + timedelta(minutes=30),
        kind="user",
    )
    vectors.raise_on_delete = True

    manager = SessionManager(metadata_store=metadata, vector_store=vectors, ttl_hours=1)
    swept = manager.sweep_expired(now=base + timedelta(hours=1))

    assert swept == 0
    # Row preserved so the next sweep can retry.
    assert metadata.get_session(sid) is not None


def test_sweep_expired_with_no_expired_sessions_returns_zero(
    manager: SessionManager,
) -> None:
    manager.create()
    # `now` set to creation time → nothing is expired yet.
    assert manager.sweep_expired(now=datetime(2000, 1, 1, tzinfo=timezone.utc)) == 0
