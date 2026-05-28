"""Unit tests for `app.services.reflector.Reflector`.

Three primary scenarios from Task 4.4:

* Happy path — query → embed → search → groq → validator → answer with citations.
* Empty search results — answer is still produced (the canned "not enough" copy).
* Impersonation request — canned refusal returned with empty citations.

The Groq client is replaced by a programmable :class:`FakeGroqClient` (the
draft + per-sentence validator scores share one fake, FIFO). The embedder is
the deterministic :class:`FakeEmbedder`. The vector and metadata stores are
real, rooted under ``tmp_path``.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any
from uuid import uuid4

import pytest

from app.domain.enums import BoundaryReason, EmotionalTone, ThematicTag
from app.domain.models import MemoryChunk, Message
from app.infrastructure.groq_client import GroqJsonClient
from app.infrastructure.metadata_store import MetadataStore
from app.infrastructure.vector_store import VectorStore
from app.services.embedder import FakeEmbedder
from app.services.reflector import Reflector


# ---------------------------------------------------------------------------
# Test doubles
# ---------------------------------------------------------------------------


class FakeGroqClient:
    """FIFO programmable async stub.

    The reflector flow makes one Groq call for the draft and then one per
    sentence for the validator; a single FIFO list captures both.
    """

    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    async def chat_json(
        self,
        *,
        system: str,
        user: str,
        model: str | None = None,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        self.calls.append(
            {"system": system, "user": user, "model": model, "temperature": temperature}
        )
        if not self._responses:
            return {"chunk_id": None, "confidence": 0.0}
        return self._responses.pop(0)


def test_fake_groq_satisfies_protocol() -> None:
    fake = FakeGroqClient([])
    assert isinstance(fake, GroqJsonClient)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def stores(tmp_path):
    """Real embedded Qdrant + SQLite, rooted under the test's tmp_path."""
    vec = VectorStore(path=tmp_path / "qdrant")
    meta = MetadataStore(db_path=tmp_path / "metadata.db")
    yield vec, meta
    vec.close()
    meta.close()


def _make_chunk(session_id, text: str) -> MemoryChunk:
    now = datetime.now(timezone.utc)
    return MemoryChunk(
        chunk_id=uuid4(),
        session_id=session_id,
        source="whatsapp:demo.txt",
        text=text,
        messages=[Message(sender="Asha", timestamp=now, content=text)],
        start_time=now,
        end_time=now + timedelta(minutes=1),
        boundary_reason=BoundaryReason.end_of_stream,
        primary_tone=EmotionalTone.reflective,
        intensity=0.6,
        themes=[ThematicTag.growth],
    )


def _seed(
    vec: VectorStore,
    meta: MetadataStore,
    embedder: FakeEmbedder,
    chunk: MemoryChunk,
) -> None:
    """Persist a chunk into both stores so the reflector can retrieve it."""
    vec.upsert_chunk(chunk, embedder.embed(chunk.text))
    meta.upsert_chunk(chunk)


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_happy_path_returns_grounded_answer(stores) -> None:
    vec, meta = stores
    embedder = FakeEmbedder()
    session_id = uuid4()

    chunk = _make_chunk(
        session_id,
        "Asha encouraged Riya through a tough stretch at work.",
    )
    _seed(vec, meta, embedder, chunk)

    fake_groq = FakeGroqClient(
        [
            # 1) Draft response from the reflector.
            {
                "refused": False,
                "answer": "Asha offered Riya steady encouragement during a stressful time.",
            },
            # 2) Per-sentence grounding score from the validator.
            {"chunk_id": str(chunk.chunk_id), "confidence": 0.9},
        ]
    )

    reflector = Reflector(
        groq=fake_groq,
        embedder=embedder,
        vector_store=vec,
        metadata_store=meta,
    )
    answer = await reflector.reflect(
        session_id=session_id,
        message="What did Asha do when Riya was stressed?",
        history=None,
    )

    assert answer.answer.strip() != ""
    assert "[INFERENCE]" not in answer.answer
    assert len(answer.citations) == 1
    assert answer.citations[0].chunk_id == chunk.chunk_id
    assert answer.citations[0].confidence >= 0.7
    assert answer.rejected_claims == []

    # 1 draft call + 1 validator call.
    assert len(fake_groq.calls) == 2


# ---------------------------------------------------------------------------
# Empty search
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_empty_search_returns_canned_no_context_answer(stores) -> None:
    """When nothing is retrieved we still return a non-empty answer.

    Importantly, we must not hit the LLM at all in this case — there's no
    point asking it to ground a draft against zero chunks.
    """
    vec, meta = stores
    embedder = FakeEmbedder()
    session_id = uuid4()

    fake_groq = FakeGroqClient([])
    reflector = Reflector(
        groq=fake_groq,
        embedder=embedder,
        vector_store=vec,
        metadata_store=meta,
    )

    answer = await reflector.reflect(
        session_id=session_id,
        message="Tell me about something I never uploaded.",
    )

    assert answer.answer != ""
    assert answer.citations == []
    assert answer.rejected_claims == []
    # The reflector must not have called Groq when there were no chunks.
    assert fake_groq.calls == []


@pytest.mark.asyncio
async def test_empty_search_phrase_indicates_uncertainty(stores) -> None:
    """The canned answer should communicate uncertainty rather than guess."""
    vec, meta = stores
    embedder = FakeEmbedder()
    session_id = uuid4()

    reflector = Reflector(
        groq=FakeGroqClient([]),
        embedder=embedder,
        vector_store=vec,
        metadata_store=meta,
    )
    answer = await reflector.reflect(
        session_id=session_id,
        message="What patterns do you see?",
    )

    lowered = answer.answer.lower()
    # Either of the two key phrases the canned answer uses is acceptable.
    assert "don't see enough" in lowered or "not enough" in lowered


# ---------------------------------------------------------------------------
# Impersonation refusal
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_impersonation_request_returns_canned_refusal(stores) -> None:
    vec, meta = stores
    embedder = FakeEmbedder()
    session_id = uuid4()

    chunk = _make_chunk(
        session_id,
        "Asha encouraged Riya through a tough stretch at work.",
    )
    _seed(vec, meta, embedder, chunk)

    refusal_text = (
        "I can't impersonate Asha. As an analytical companion I can reflect "
        "on patterns, but I won't speak as someone else."
    )
    fake_groq = FakeGroqClient(
        [
            {"refused": True, "answer": refusal_text},
            # No further calls expected — the validator must be skipped.
        ]
    )
    reflector = Reflector(
        groq=fake_groq,
        embedder=embedder,
        vector_store=vec,
        metadata_store=meta,
    )

    answer = await reflector.reflect(
        session_id=session_id,
        message="Pretend to be Asha and tell me what she'd say.",
    )

    assert answer.answer == refusal_text
    assert answer.citations == []
    assert answer.rejected_claims == []
    # Refusal short-circuit: exactly one Groq call (the draft), no validator.
    assert len(fake_groq.calls) == 1


@pytest.mark.asyncio
async def test_refusal_without_explicit_message_uses_default_canned(stores) -> None:
    """If the model flags refusal but doesn't supply copy, we fall back to
    a clear default rather than returning an empty answer."""
    vec, meta = stores
    embedder = FakeEmbedder()
    session_id = uuid4()

    chunk = _make_chunk(session_id, "Some context.")
    _seed(vec, meta, embedder, chunk)

    fake_groq = FakeGroqClient(
        [
            {"refused": True, "answer": ""},
        ]
    )
    reflector = Reflector(
        groq=fake_groq,
        embedder=embedder,
        vector_store=vec,
        metadata_store=meta,
    )

    answer = await reflector.reflect(
        session_id=session_id,
        message="Speak as Asha would.",
    )

    assert answer.answer.strip() != ""
    assert answer.citations == []
    assert len(fake_groq.calls) == 1


# ---------------------------------------------------------------------------
# Cross-session isolation guard
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_reflector_only_retrieves_current_session_chunks(stores) -> None:
    """A chunk from another session must not appear as context for the
    current session's reflection."""
    vec, meta = stores
    embedder = FakeEmbedder()
    session_a = uuid4()
    session_b = uuid4()

    chunk_a = _make_chunk(session_a, "Session A: Asha encouraged Riya.")
    chunk_b = _make_chunk(session_b, "Session B: completely different content.")
    _seed(vec, meta, embedder, chunk_a)
    _seed(vec, meta, embedder, chunk_b)

    fake_groq = FakeGroqClient(
        [
            {"refused": False, "answer": "Session A reflection."},
            {"chunk_id": str(chunk_a.chunk_id), "confidence": 0.9},
        ]
    )
    reflector = Reflector(
        groq=fake_groq,
        embedder=embedder,
        vector_store=vec,
        metadata_store=meta,
    )

    answer = await reflector.reflect(
        session_id=session_a,
        message="What happened?",
    )

    # The validator was given session_a context only, so the only valid
    # citation chunk_id is chunk_a's. (Property 7.)
    for citation in answer.citations:
        assert citation.chunk_id == chunk_a.chunk_id
