"""Unit tests for `app.infrastructure.vector_store.VectorStore`.

These exercise the wrapper against an embedded Qdrant instance backed by a
``tmp_path`` directory — no network, no external services. Property tests
for embedding shape live in `tests/unit/test_embedder.py` (Task 3.8); here
we focus on the store's public surface: upsert, session-scoped search,
metadata filters, ordering, and delete-by-session.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

import pytest

from app.domain.enums import BoundaryReason, EmotionalTone, ThematicTag
from app.domain.models import MemoryChunk, Message, SearchFilters
from app.infrastructure.vector_store import VECTOR_SIZE, VectorStore


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #


@pytest.fixture
def store(tmp_path):
    """A fresh `VectorStore` rooted at a per-test directory."""
    s = VectorStore(path=tmp_path / "qdrant")
    yield s
    s.close()


def _make_chunk(
    *,
    session_id: UUID,
    start: datetime,
    text: str = "hello world",
    tone: EmotionalTone = EmotionalTone.reflective,
    intensity: float = 0.5,
    themes: list[ThematicTag] | None = None,
    source: str = "whatsapp:demo.txt",
) -> MemoryChunk:
    return MemoryChunk(
        chunk_id=uuid4(),
        session_id=session_id,
        source=source,
        text=text,
        messages=[
            Message(sender="Asha", timestamp=start, content=text),
        ],
        start_time=start,
        end_time=start + timedelta(minutes=5),
        boundary_reason=BoundaryReason.end_of_stream,
        primary_tone=tone,
        intensity=intensity,
        themes=themes if themes is not None else [ThematicTag.growth],
    )


def _unit_vec(seed: int) -> list[float]:
    """Deterministic 384-dim vector with varying first component."""
    vec = [0.0] * VECTOR_SIZE
    # Spread values across the first few dims so different seeds produce
    # measurably different cosine similarities.
    vec[0] = 1.0
    vec[1] = float(seed) * 0.01
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec]


# --------------------------------------------------------------------------- #
# upsert_chunk + search basics
# --------------------------------------------------------------------------- #


def test_upsert_and_search_returns_session_chunk(store: VectorStore) -> None:
    session = uuid4()
    chunk = _make_chunk(
        session_id=session,
        start=datetime(2024, 1, 1, tzinfo=timezone.utc),
    )
    store.upsert_chunk(chunk, _unit_vec(1))

    hits = store.search(session_id=session, query_vec=_unit_vec(1), limit=5)

    assert len(hits) == 1
    assert hits[0].chunk_id == chunk.chunk_id
    assert hits[0].payload["source"] == "whatsapp:demo.txt"
    assert hits[0].payload["primary_tone"] == "reflective"
    assert hits[0].payload["themes"] == ["growth"]


def test_upsert_is_idempotent(store: VectorStore) -> None:
    session = uuid4()
    chunk = _make_chunk(
        session_id=session,
        start=datetime(2024, 1, 1, tzinfo=timezone.utc),
        text="first",
    )
    store.upsert_chunk(chunk, _unit_vec(1))

    # Re-upsert the same chunk_id with updated text — should overwrite, not duplicate.
    updated = chunk.model_copy(update={"text": "updated"})
    store.upsert_chunk(updated, _unit_vec(2))

    assert store.count_session(session) == 1
    hits = store.search(session_id=session, query_vec=_unit_vec(2), limit=5)
    assert hits[0].payload["text"] == "updated"


def test_search_rejects_wrong_dim_query(store: VectorStore) -> None:
    with pytest.raises(ValueError):
        store.search(session_id=uuid4(), query_vec=[0.0, 1.0])


def test_upsert_rejects_wrong_dim_vector(store: VectorStore) -> None:
    chunk = _make_chunk(
        session_id=uuid4(),
        start=datetime(2024, 1, 1, tzinfo=timezone.utc),
    )
    with pytest.raises(ValueError):
        store.upsert_chunk(chunk, [0.0, 1.0, 0.0])


# --------------------------------------------------------------------------- #
# Session isolation (Property 7 in the design)
# --------------------------------------------------------------------------- #


def test_search_does_not_leak_across_sessions(store: VectorStore) -> None:
    session_a, session_b = uuid4(), uuid4()
    chunk_a = _make_chunk(
        session_id=session_a,
        start=datetime(2024, 1, 1, tzinfo=timezone.utc),
        text="memory in session a",
    )
    chunk_b = _make_chunk(
        session_id=session_b,
        start=datetime(2024, 1, 1, tzinfo=timezone.utc),
        text="memory in session b",
    )
    store.upsert_chunk(chunk_a, _unit_vec(1))
    store.upsert_chunk(chunk_b, _unit_vec(1))

    hits_a = store.search(session_id=session_a, query_vec=_unit_vec(1), limit=10)
    hits_b = store.search(session_id=session_b, query_vec=_unit_vec(1), limit=10)

    assert {h.chunk_id for h in hits_a} == {chunk_a.chunk_id}
    assert {h.chunk_id for h in hits_b} == {chunk_b.chunk_id}


# --------------------------------------------------------------------------- #
# Ordering (Property 8 in the design)
# --------------------------------------------------------------------------- #


def test_search_results_are_ordered_by_descending_score(store: VectorStore) -> None:
    session = uuid4()
    for seed in range(5):
        chunk = _make_chunk(
            session_id=session,
            start=datetime(2024, 1, 1, tzinfo=timezone.utc) + timedelta(days=seed),
            text=f"chunk {seed}",
        )
        store.upsert_chunk(chunk, _unit_vec(seed))

    hits = store.search(session_id=session, query_vec=_unit_vec(0), limit=5)
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)


# --------------------------------------------------------------------------- #
# Filters
# --------------------------------------------------------------------------- #


def test_search_filters_by_tone(store: VectorStore) -> None:
    session = uuid4()
    reflective = _make_chunk(
        session_id=session,
        start=datetime(2024, 1, 1, tzinfo=timezone.utc),
        tone=EmotionalTone.reflective,
        text="reflective",
    )
    joyful = _make_chunk(
        session_id=session,
        start=datetime(2024, 1, 2, tzinfo=timezone.utc),
        tone=EmotionalTone.joyful,
        text="joyful",
    )
    store.upsert_chunk(reflective, _unit_vec(1))
    store.upsert_chunk(joyful, _unit_vec(1))

    hits = store.search(
        session_id=session,
        query_vec=_unit_vec(1),
        limit=5,
        filters=SearchFilters(tones=[EmotionalTone.reflective]),
    )
    assert {h.chunk_id for h in hits} == {reflective.chunk_id}


def test_search_filters_by_theme(store: VectorStore) -> None:
    session = uuid4()
    growth = _make_chunk(
        session_id=session,
        start=datetime(2024, 1, 1, tzinfo=timezone.utc),
        themes=[ThematicTag.growth, ThematicTag.career],
        text="growth + career",
    )
    family = _make_chunk(
        session_id=session,
        start=datetime(2024, 1, 2, tzinfo=timezone.utc),
        themes=[ThematicTag.family],
        text="family",
    )
    store.upsert_chunk(growth, _unit_vec(1))
    store.upsert_chunk(family, _unit_vec(1))

    hits = store.search(
        session_id=session,
        query_vec=_unit_vec(1),
        limit=5,
        filters=SearchFilters(themes=[ThematicTag.career]),
    )
    assert {h.chunk_id for h in hits} == {growth.chunk_id}


def test_search_filters_by_date_range(store: VectorStore) -> None:
    session = uuid4()
    early = _make_chunk(
        session_id=session,
        start=datetime(2024, 1, 1, tzinfo=timezone.utc),
        text="early",
    )
    middle = _make_chunk(
        session_id=session,
        start=datetime(2024, 6, 1, tzinfo=timezone.utc),
        text="middle",
    )
    late = _make_chunk(
        session_id=session,
        start=datetime(2024, 12, 1, tzinfo=timezone.utc),
        text="late",
    )
    for c in (early, middle, late):
        store.upsert_chunk(c, _unit_vec(1))

    hits = store.search(
        session_id=session,
        query_vec=_unit_vec(1),
        limit=5,
        filters=SearchFilters(
            date_from=datetime(2024, 5, 1, tzinfo=timezone.utc),
            date_to=datetime(2024, 7, 1, tzinfo=timezone.utc),
        ),
    )
    assert {h.chunk_id for h in hits} == {middle.chunk_id}


def test_empty_filter_lists_are_treated_as_no_constraint(store: VectorStore) -> None:
    session = uuid4()
    chunk = _make_chunk(
        session_id=session,
        start=datetime(2024, 1, 1, tzinfo=timezone.utc),
    )
    store.upsert_chunk(chunk, _unit_vec(1))

    hits = store.search(
        session_id=session,
        query_vec=_unit_vec(1),
        limit=5,
        filters=SearchFilters(tones=[], themes=[]),
    )
    assert {h.chunk_id for h in hits} == {chunk.chunk_id}


# --------------------------------------------------------------------------- #
# delete_session
# --------------------------------------------------------------------------- #


def test_delete_session_removes_only_that_session(store: VectorStore) -> None:
    session_a, session_b = uuid4(), uuid4()
    a = _make_chunk(
        session_id=session_a,
        start=datetime(2024, 1, 1, tzinfo=timezone.utc),
    )
    b = _make_chunk(
        session_id=session_b,
        start=datetime(2024, 1, 1, tzinfo=timezone.utc),
    )
    store.upsert_chunk(a, _unit_vec(1))
    store.upsert_chunk(b, _unit_vec(1))
    assert store.count_session(session_a) == 1
    assert store.count_session(session_b) == 1

    store.delete_session(session_a)

    assert store.count_session(session_a) == 0
    assert store.count_session(session_b) == 1


def test_delete_session_is_idempotent_for_unknown_id(store: VectorStore) -> None:
    # Should not raise.
    store.delete_session(uuid4())
