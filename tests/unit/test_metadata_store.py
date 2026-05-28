"""Unit tests for `app.infrastructure.metadata_store.MetadataStore`."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest

from app.domain.enums import BoundaryReason, EmotionalTone, ThematicTag
from app.domain.models import MemoryChunk, Message
from app.infrastructure.metadata_store import MetadataStore


@pytest.fixture
def store(tmp_path) -> MetadataStore:
    s = MetadataStore(db_path=tmp_path / "metadata.db")
    yield s
    s.close()


def _make_chunk(session_id, start: datetime, *, source: str = "whatsapp:demo.txt") -> MemoryChunk:
    return MemoryChunk(
        chunk_id=uuid4(),
        session_id=session_id,
        source=source,
        text="hello there",
        messages=[
            Message(sender="Asha", timestamp=start, content="hello"),
            Message(sender="Riya", timestamp=start + timedelta(minutes=2), content="there"),
        ],
        start_time=start,
        end_time=start + timedelta(minutes=5),
        boundary_reason=BoundaryReason.end_of_stream,
        primary_tone=EmotionalTone.reflective,
        intensity=0.42,
        themes=[ThematicTag.growth, ThematicTag.career],
    )


# --------------------------------------------------------------------------- #
# Sessions
# --------------------------------------------------------------------------- #


def test_upsert_and_get_session_round_trip(store: MetadataStore) -> None:
    session_id = uuid4()
    created = datetime(2024, 1, 1, 12, 0, tzinfo=timezone.utc)
    expires = created + timedelta(hours=1)

    inserted = store.upsert_session(
        session_id=session_id,
        created_at=created,
        expires_at=expires,
        kind="user",
        sources=["whatsapp:demo.txt"],
    )
    assert inserted.session_id == session_id
    assert inserted.kind == "user"
    assert inserted.sources == ["whatsapp:demo.txt"]

    fetched = store.get_session(session_id)
    assert fetched is not None
    assert fetched.session_id == session_id
    assert fetched.created_at == created
    assert fetched.expires_at == expires


def test_upsert_session_overwrites_existing_row(store: MetadataStore) -> None:
    session_id = uuid4()
    created = datetime(2024, 1, 1, 12, 0, tzinfo=timezone.utc)
    store.upsert_session(
        session_id=session_id,
        created_at=created,
        expires_at=created + timedelta(hours=1),
        sources=["one"],
    )
    new_expires = created + timedelta(hours=2)
    store.upsert_session(
        session_id=session_id,
        created_at=created,
        expires_at=new_expires,
        sources=["one", "two"],
    )

    fetched = store.get_session(session_id)
    assert fetched is not None
    assert fetched.expires_at == new_expires
    assert fetched.sources == ["one", "two"]


def test_list_expired_sessions_excludes_seed(store: MetadataStore) -> None:
    base = datetime(2024, 1, 1, tzinfo=timezone.utc)

    expired_user = uuid4()
    fresh_user = uuid4()
    expired_seed = uuid4()

    store.upsert_session(
        session_id=expired_user,
        created_at=base,
        expires_at=base + timedelta(minutes=30),
        kind="user",
    )
    store.upsert_session(
        session_id=fresh_user,
        created_at=base,
        expires_at=base + timedelta(hours=10),
        kind="user",
    )
    store.upsert_session(
        session_id=expired_seed,
        created_at=base,
        expires_at=base + timedelta(minutes=30),
        kind="seed",
    )

    expired = store.list_expired_sessions(now=base + timedelta(hours=1))
    expired_ids = {s.session_id for s in expired}
    assert expired_user in expired_ids
    assert fresh_user not in expired_ids
    assert expired_seed not in expired_ids


def test_delete_session_removes_session_and_its_chunks(store: MetadataStore) -> None:
    session_id = uuid4()
    base = datetime(2024, 1, 1, tzinfo=timezone.utc)
    store.upsert_session(
        session_id=session_id,
        created_at=base,
        expires_at=base + timedelta(hours=1),
    )
    chunk_a = _make_chunk(session_id, base)
    chunk_b = _make_chunk(session_id, base + timedelta(hours=2))
    store.upsert_chunk(chunk_a)
    store.upsert_chunk(chunk_b)

    deleted = store.delete_session(session_id)

    assert deleted == 2
    assert store.get_session(session_id) is None
    assert store.list_chunks(session_id) == []


def test_delete_session_is_safe_for_unknown_id(store: MetadataStore) -> None:
    assert store.delete_session(uuid4()) == 0


# --------------------------------------------------------------------------- #
# Chunks
# --------------------------------------------------------------------------- #


def test_upsert_and_get_chunk_round_trip(store: MetadataStore) -> None:
    session_id = uuid4()
    base = datetime(2024, 1, 1, tzinfo=timezone.utc)
    chunk = _make_chunk(session_id, base)
    store.upsert_chunk(chunk)

    fetched = store.get_chunk(chunk.chunk_id)
    assert fetched is not None
    assert fetched.chunk_id == chunk.chunk_id
    assert fetched.session_id == chunk.session_id
    assert fetched.text == chunk.text
    assert fetched.boundary_reason == BoundaryReason.end_of_stream
    assert fetched.primary_tone == EmotionalTone.reflective
    assert fetched.themes == [ThematicTag.growth, ThematicTag.career]
    assert [m.sender for m in fetched.messages] == ["Asha", "Riya"]
    # JSON round-trips strip tz only if naive; the store should preserve UTC.
    assert fetched.messages[0].timestamp == base


def test_list_chunks_for_session_orders_by_start_time(store: MetadataStore) -> None:
    session_id = uuid4()
    base = datetime(2024, 1, 1, tzinfo=timezone.utc)
    later = _make_chunk(session_id, base + timedelta(days=2))
    earlier = _make_chunk(session_id, base)
    middle = _make_chunk(session_id, base + timedelta(days=1))

    # Insert out of order — list_chunks should still return them sorted.
    store.upsert_chunk(later)
    store.upsert_chunk(earlier)
    store.upsert_chunk(middle)

    listed = store.list_chunks(session_id)
    assert [c.chunk_id for c in listed] == [
        earlier.chunk_id,
        middle.chunk_id,
        later.chunk_id,
    ]


def test_list_chunks_does_not_leak_across_sessions(store: MetadataStore) -> None:
    session_a, session_b = uuid4(), uuid4()
    base = datetime(2024, 1, 1, tzinfo=timezone.utc)
    chunk_a = _make_chunk(session_a, base)
    chunk_b = _make_chunk(session_b, base)
    store.upsert_chunk(chunk_a)
    store.upsert_chunk(chunk_b)

    listed_a = store.list_chunks(session_a)
    listed_b = store.list_chunks(session_b)
    assert {c.chunk_id for c in listed_a} == {chunk_a.chunk_id}
    assert {c.chunk_id for c in listed_b} == {chunk_b.chunk_id}


def test_upsert_chunk_overwrites_existing(store: MetadataStore) -> None:
    session_id = uuid4()
    base = datetime(2024, 1, 1, tzinfo=timezone.utc)
    chunk = _make_chunk(session_id, base)
    store.upsert_chunk(chunk)

    updated = chunk.model_copy(update={"text": "updated text", "intensity": 0.9})
    store.upsert_chunk(updated)

    fetched = store.get_chunk(chunk.chunk_id)
    assert fetched is not None
    assert fetched.text == "updated text"
    assert fetched.intensity == pytest.approx(0.9)
    assert len(store.list_chunks(session_id)) == 1


def test_delete_chunks_for_session_keeps_session_row(store: MetadataStore) -> None:
    session_id = uuid4()
    base = datetime(2024, 1, 1, tzinfo=timezone.utc)
    store.upsert_session(
        session_id=session_id,
        created_at=base,
        expires_at=base + timedelta(hours=1),
    )
    store.upsert_chunk(_make_chunk(session_id, base))
    store.upsert_chunk(_make_chunk(session_id, base + timedelta(hours=1)))

    deleted = store.delete_chunks_for_session(session_id)

    assert deleted == 2
    assert store.list_chunks(session_id) == []
    # Session row is preserved.
    assert store.get_session(session_id) is not None
