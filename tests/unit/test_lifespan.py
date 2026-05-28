"""Unit tests for the application lifespan (Task 5.4).

These tests exercise the background-sweep and shutdown-flush helpers in
:mod:`app.main` directly, without going through ``uvicorn`` or relying on
the production five-minute sweep interval. They cover:

* :func:`start_background_sweep` runs ``sweep_expired`` repeatedly on a
  short interval and shuts down cleanly when its task is cancelled.
* The loop survives a transient ``sweep_expired`` exception so a single
  bad sweep cannot kill the worker.
* :func:`flush_all_user_sessions` deletes every non-seed session while
  leaving seed sessions intact (Requirement 11.5).
* The full FastAPI lifespan, driven by ``TestClient`` as a context
  manager, starts and stops without leaking the sweep task.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient

import app.main as main_module
from app.api.v1.dependencies import get_session_manager
from app.infrastructure.metadata_store import MetadataStore
from app.infrastructure.session_manager import SessionManager


# --------------------------------------------------------------------------- #
# Fakes / fixtures
# --------------------------------------------------------------------------- #


class FakeVectorStore:
    """Minimal vector-store stand-in.

    Records the session ids that ``delete_session`` was called with so
    tests can assert ordering between vector-store and metadata-store
    deletes.
    """

    def __init__(self) -> None:
        self.deleted: list[UUID] = []

    def delete_session(self, session_id: UUID) -> None:
        self.deleted.append(session_id)


class CountingSessionManager(SessionManager):
    """``SessionManager`` that records every ``sweep_expired`` invocation.

    Subclassing the real manager (rather than mocking) keeps the rest of
    the lifecycle behaviour authentic — we only intercept the call we
    want to count.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.sweep_calls: int = 0
        self.raise_n_times: int = 0

    def sweep_expired(self, now=None) -> int:
        self.sweep_calls += 1
        if self.raise_n_times > 0:
            self.raise_n_times -= 1
            raise RuntimeError("simulated sweep failure")
        return super().sweep_expired(now=now)


@pytest.fixture
def metadata(tmp_path) -> MetadataStore:
    store = MetadataStore(db_path=tmp_path / "metadata.db")
    yield store
    store.close()


@pytest.fixture
def vectors() -> FakeVectorStore:
    return FakeVectorStore()


@pytest.fixture
def session_manager(
    metadata: MetadataStore, vectors: FakeVectorStore
) -> CountingSessionManager:
    return CountingSessionManager(
        metadata_store=metadata, vector_store=vectors, ttl_hours=1
    )


# --------------------------------------------------------------------------- #
# start_background_sweep
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_background_sweep_runs_multiple_times(
    session_manager: CountingSessionManager,
) -> None:
    """The loop should fire ``sweep_expired`` repeatedly on its interval."""
    task = main_module.start_background_sweep(
        session_manager, interval_seconds=0.01
    )
    try:
        # Give the loop enough wall time to tick at least three times.
        await asyncio.sleep(0.1)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    # At least three sweeps within ~100ms at a 10ms cadence.
    assert session_manager.sweep_calls >= 3


@pytest.mark.asyncio
async def test_background_sweep_cancellation_is_clean(
    session_manager: CountingSessionManager,
) -> None:
    """Cancelling the task during a sleep should propagate CancelledError."""
    task = main_module.start_background_sweep(
        session_manager, interval_seconds=10.0
    )
    # Yield once so the task enters its first ``asyncio.sleep``.
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert task.done()


@pytest.mark.asyncio
async def test_background_sweep_survives_exceptions(
    session_manager: CountingSessionManager,
) -> None:
    """A raise inside ``sweep_expired`` must not kill the loop."""
    session_manager.raise_n_times = 1
    task = main_module.start_background_sweep(
        session_manager, interval_seconds=0.01
    )
    try:
        await asyncio.sleep(0.1)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    # First sweep raised, but the loop kept ticking.
    assert session_manager.sweep_calls >= 3


# --------------------------------------------------------------------------- #
# flush_all_user_sessions
# --------------------------------------------------------------------------- #


def test_flush_all_user_sessions_removes_user_sessions(
    session_manager: CountingSessionManager,
    metadata: MetadataStore,
    vectors: FakeVectorStore,
) -> None:
    """User sessions are removed regardless of ``expires_at``."""
    base = datetime(2024, 1, 1, tzinfo=timezone.utc)
    far_future_sid = uuid4()
    metadata.upsert_session(
        session_id=far_future_sid,
        created_at=base,
        # Nominally still valid for years — flush should still take it.
        expires_at=base + timedelta(days=365 * 5),
        kind="user",
    )

    flushed = main_module.flush_all_user_sessions(session_manager)

    assert flushed == 1
    assert metadata.get_session(far_future_sid) is None
    assert vectors.deleted == [far_future_sid]


def test_flush_all_user_sessions_leaves_seed_sessions_intact(
    session_manager: CountingSessionManager,
    metadata: MetadataStore,
    vectors: FakeVectorStore,
) -> None:
    """Seed sessions are excluded from the flush (Requirement 11.5)."""
    base = datetime(2024, 1, 1, tzinfo=timezone.utc)
    seed_sid = uuid4()
    user_sid = uuid4()
    metadata.upsert_session(
        session_id=seed_sid,
        created_at=base,
        expires_at=base + timedelta(days=1),
        kind="seed",
    )
    metadata.upsert_session(
        session_id=user_sid,
        created_at=base,
        expires_at=base + timedelta(days=1),
        kind="user",
    )

    flushed = main_module.flush_all_user_sessions(session_manager)

    assert flushed == 1
    assert metadata.get_session(seed_sid) is not None
    assert metadata.get_session(user_sid) is None
    assert vectors.deleted == [user_sid]


# --------------------------------------------------------------------------- #
# Full FastAPI lifespan via TestClient
# --------------------------------------------------------------------------- #


def test_lifespan_starts_and_stops_cleanly(
    monkeypatch: pytest.MonkeyPatch,
    session_manager: CountingSessionManager,
    metadata: MetadataStore,
) -> None:
    """``TestClient(app)`` as a context manager should drive the lifespan.

    The test:

    1. Pins :data:`app.main.SWEEP_INTERVAL_SECONDS` to something tiny so
       the loop fires several times during the ``with`` block.
    2. Overrides ``get_session_manager`` so the lifespan and the request
       handlers share the test-owned manager instance.
    3. Seeds one user session and one seed session.
    4. Asserts the sweep loop ran, then on shutdown the user session was
       flushed while the seed session survived.

    ``app.dependency_overrides`` is not consulted by the lifespan
    (lifespan runs outside the request scope), so we monkeypatch the
    cached provider directly.
    """
    monkeypatch.setattr(main_module, "SWEEP_INTERVAL_SECONDS", 0.02)
    monkeypatch.setattr(
        main_module, "get_session_manager", lambda: session_manager
    )

    base = datetime(2024, 1, 1, tzinfo=timezone.utc)
    seed_sid = uuid4()
    user_sid = uuid4()
    metadata.upsert_session(
        session_id=seed_sid,
        created_at=base,
        expires_at=base + timedelta(days=1),
        kind="seed",
    )
    metadata.upsert_session(
        session_id=user_sid,
        created_at=base,
        expires_at=base + timedelta(days=1),
        kind="user",
    )

    # Build the app *after* monkeypatching so the lifespan binds to the
    # patched provider when ``with TestClient(app)`` triggers startup.
    app = main_module.create_app()
    # Also wire the request-side dependency override for completeness;
    # it isn't strictly needed for this test but mirrors how the real
    # app threads the manager through.
    app.dependency_overrides[get_session_manager] = lambda: session_manager

    sweeps_before = session_manager.sweep_calls
    with TestClient(app) as client:
        # Simple liveness check while the lifespan is active.
        assert client.get("/api/v1/health").status_code == 200
        # Give the background loop time to tick a few times.
        import time

        time.sleep(0.1)

    # Loop fired at least once during the window.
    assert session_manager.sweep_calls > sweeps_before
    # Shutdown flushed the user session, kept the seed session.
    assert metadata.get_session(user_sid) is None
    assert metadata.get_session(seed_sid) is not None
