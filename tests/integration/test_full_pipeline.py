"""Full-pipeline integration tests.

Covers the property-shaped guarantees that span the entire backend:
parse → chunk → enrich → embed → store → search / reflect / sweep.
Where ``test_memories_api.py`` and ``test_chat_api.py`` exercise each
HTTP route in isolation against pre-seeded chunks, this module insists
on the *real* upload pipeline running end-to-end before each assertion
— so every property is checked against data the pipeline itself produced.

Tasks covered:

* 6.1 — Property 7: search results never leak across sessions.
* 6.2 — Property 8: search results are ordered by descending similarity.
* 6.3 — Property 9: every emitted ``Citation.chunk_id`` was actually in
        the retrieval context for the request.
* 6.3 — Property 10: every emitted ``Citation.confidence`` ≥ 0.7.
* 6.4 — Property 11: an expired session's vector points and SQLite rows
        are both gone after the manager's sweep runs.

Test doubles
------------
The ``stack`` fixture from :mod:`tests.integration.conftest` already wires
real ``VectorStore``, ``MetadataStore``, ``SessionManager``, and the
``FakeEmbedder`` / enrichment ``FakeGroqClient`` against a per-test
``tmp_path``. The reflection tests (Property 9 / Property 10) need a
*different* Groq fake — one that returns reflector + validator JSON
shapes — so we override ``get_reflector`` per-test using the same
``ReflectorFakeGroq`` pattern as ``test_chat_api.py``.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any
from uuid import UUID

import pytest

from app.api.v1.dependencies import get_reflector
from app.services.reflector import TOP_K, Reflector

# ---------------------------------------------------------------------------
# Synthetic uploads
# ---------------------------------------------------------------------------
#
# Two visibly-distinct WhatsApp transcripts so that any cross-session leak
# in Property 7 is obvious by content as well as chunk_id. Both are sized
# to comfortably exceed ``MIN_CHUNK_SIZE`` (3) so the chunker emits at
# least one chunk and every pipeline stage runs.

EXPORT_ALPHA = (
    "[15/03/2024, 09:42:13] Asha: Morning Riya, hope today goes well\n"
    "[15/03/2024, 09:43:01] Riya: Thanks, I needed to hear that\n"
    "[15/03/2024, 09:45:22] Asha: We've talked about this — you're ready\n"
    "[15/03/2024, 09:48:10] Riya: I keep doubting myself though\n"
    "[15/03/2024, 09:51:44] Asha: That doubt is part of growing\n"
).encode("utf-8")

EXPORT_BETA = (
    "[20/05/2024, 14:02:11] Marco: applied to that fellowship today\n"
    "[20/05/2024, 14:03:55] Asha: Proud of you. Sick is the right feeling\n"
    "[20/05/2024, 14:05:42] Marco: lol that's not reassuring\n"
    "[20/05/2024, 14:08:09] Asha: Numb would be worse, trust me\n"
    "[20/05/2024, 14:10:31] Marco: yeah that lands. thanks\n"
).encode("utf-8")


# ---------------------------------------------------------------------------
# Reflector fake (mirrors the pattern in test_chat_api.py)
# ---------------------------------------------------------------------------


class ReflectorFakeGroq:
    """FIFO programmable async stub returning reflector/validator JSON.

    The reflector flow makes one Groq call for the draft (``answer`` /
    ``refused`` shape) and then one per sentence for the validator
    (``chunk_id`` / ``confidence`` shape). A single FIFO list captures
    both so test bodies can express the entire LLM conversation as a
    small list of responses.

    When the FIFO is exhausted we fall back to a benign "ungrounded"
    verdict so the test still terminates deterministically.
    """

    def __init__(self, responses: list[dict[str, Any]] | None = None) -> None:
        self._responses: list[dict[str, Any]] = list(responses or [])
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


def _override_reflector(stack, fake_groq) -> None:
    """Replace the route's ``get_reflector`` provider with one driven by *fake_groq*.

    The new reflector reuses the stack's real embedder + stores so retrieval
    still hits the same data the test seeded via the upload pipeline.
    """
    reflector = Reflector(
        groq=fake_groq,
        embedder=stack.embedder,
        vector_store=stack.vector_store,
        metadata_store=stack.metadata_store,
    )
    stack.app.dependency_overrides[get_reflector] = lambda: reflector


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _upload(stack, session_id: UUID, *, payload: bytes, filename: str) -> list[dict]:
    """Upload *payload* under *session_id* and return the chunk dicts.

    The route returns the standard ``{ status, data, error }`` envelope; we
    pull out ``data.chunks`` so tests can reason about chunk_ids the
    pipeline actually produced.
    """
    response = stack.client.post(
        "/api/v1/memories/upload",
        headers={"X-Session-Id": str(session_id)},
        files={"file": (filename, payload, "text/plain")},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "ok", body
    return body["data"]["chunks"]


def _search(stack, session_id: UUID, query: str, *, limit: int = 5) -> list[dict]:
    """POST ``/memories/search`` and return the result list."""
    response = stack.client.post(
        "/api/v1/memories/search",
        headers={"X-Session-Id": str(session_id)},
        json={"query": query, "limit": limit},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "ok", body
    return body["data"]["results"]


# ---------------------------------------------------------------------------
# Task 6.1 — Property 7: Search returns only chunks belonging to the session
# ---------------------------------------------------------------------------


# Feature: mvp-live-demo, Property 7: Search returns only chunks belonging to the session
def test_search_does_not_leak_across_sessions_after_real_upload(stack):
    """Two sessions, two distinct uploads, neither sees the other's chunks.

    The route enforces session isolation structurally via the Qdrant
    filter; this test confirms the property holds when chunks come from
    the *real* pipeline rather than seeded fixtures.
    """
    session_a = stack.session_manager.create()
    session_b = stack.session_manager.create()

    chunks_a = _upload(
        stack, session_a.session_id, payload=EXPORT_ALPHA, filename="alpha.txt"
    )
    chunks_b = _upload(
        stack, session_b.session_id, payload=EXPORT_BETA, filename="beta.txt"
    )

    ids_a = {c["chunk_id"] for c in chunks_a}
    ids_b = {c["chunk_id"] for c in chunks_b}

    # Sanity: both pipelines actually produced chunks and the chunks are
    # disjoint (each upload mints fresh UUIDs).
    assert ids_a, "alpha upload produced no chunks"
    assert ids_b, "beta upload produced no chunks"
    assert ids_a.isdisjoint(ids_b)

    # Search session A with a query phrased after beta's content. Even
    # when the query semantically points at the other session's data, the
    # session filter must keep results inside A.
    results_a = _search(stack, session_a.session_id, "applied to that fellowship today")
    returned_a = {item["chunk"]["chunk_id"] for item in results_a}
    assert returned_a.issubset(ids_a)
    assert returned_a.isdisjoint(ids_b)
    for item in results_a:
        assert item["chunk"]["session_id"] == str(session_a.session_id)

    # And vice versa — session B must never surface alpha's chunks.
    results_b = _search(stack, session_b.session_id, "morning hope today goes well")
    returned_b = {item["chunk"]["chunk_id"] for item in results_b}
    assert returned_b.issubset(ids_b)
    assert returned_b.isdisjoint(ids_a)
    for item in results_b:
        assert item["chunk"]["session_id"] == str(session_b.session_id)


# ---------------------------------------------------------------------------
# Task 6.2 — Property 8: Search results are ordered by relevance
# ---------------------------------------------------------------------------


# Feature: mvp-live-demo, Property 8: Search results are ordered by relevance
def test_search_results_after_upload_are_in_non_increasing_score_order(stack):
    """The route returns hits sorted by descending similarity.

    Run a real upload so the vector store contains pipeline-produced
    chunks, then assert the score ordering on a non-empty result list.
    """
    session = stack.session_manager.create()
    _upload(stack, session.session_id, payload=EXPORT_ALPHA, filename="alpha.txt")
    # Bonus distractor data from a *different* upload in the same session
    # gives the ranker something to actually rank against.
    _upload(stack, session.session_id, payload=EXPORT_BETA, filename="beta.txt")

    results = _search(stack, session.session_id, "doubt is part of growing", limit=5)
    assert results, "expected non-empty results from a real upload"

    scores = [item["score"] for item in results]
    for prev, curr in zip(scores, scores[1:]):
        assert prev >= curr, f"scores not non-increasing: {scores}"


# ---------------------------------------------------------------------------
# Task 6.3 — Property 9: Citations reference real, retrieved chunks
#            Property 10: Citations meet the confidence floor
# ---------------------------------------------------------------------------


# Feature: mvp-live-demo, Property 9: Citations reference real, retrieved chunks
# Feature: mvp-live-demo, Property 10: Citations meet the confidence floor
def test_chat_citations_reference_retrieved_chunks_above_confidence_floor(stack):
    """Every emitted citation maps back to a chunk that was actually retrieved
    for the request, and clears the 0.7 confidence floor.

    Strategy:

    1. Upload via the real pipeline so the vector + metadata stores
       contain pipeline-shaped chunks.
    2. Independently replicate the reflector's retrieval (embed + search
       with ``TOP_K``) so we know exactly which chunks the reflector
       will see as context for this query.
    3. Drive the reflector with a fake Groq that returns a draft built
       from those retrieved chunks plus a per-sentence validator score
       that splits ``[INFERENCE]`` and confident sentences across the
       same response.
    4. Assert every emitted citation's chunk_id ∈ retrieval-context
       and every confidence ≥ 0.7.
    """
    session = stack.session_manager.create()
    _upload(stack, session.session_id, payload=EXPORT_ALPHA, filename="alpha.txt")

    # Step 2: replicate the reflector's retrieval for the same query.
    query = "What did Asha say when Riya was struggling with self-doubt?"
    query_vec = stack.embedder.embed(query)
    hits = stack.vector_store.search(
        session_id=session.session_id, query_vec=query_vec, limit=TOP_K
    )
    assert hits, "expected retrieval context from a real upload"
    retrieved_ids = {h.chunk_id for h in hits}
    grounding_chunk_id = hits[0].chunk_id

    # Step 3: fake Groq with draft + per-sentence validator scores.
    # Sentence 1 is grounded above the floor; sentence 2 is sub-floor and
    # should fall through to [INFERENCE] (not appear as a citation).
    fake_groq = ReflectorFakeGroq(
        [
            # 1) Draft response. Two sentences so the validator runs twice.
            {
                "refused": False,
                "answer": (
                    "Asha encouraged Riya through her doubts. "
                    "It is unclear what Riya did next."
                ),
            },
            # 2) Validator score for sentence 1 — well above the floor.
            {"chunk_id": str(grounding_chunk_id), "confidence": 0.92},
            # 3) Validator score for sentence 2 — below the floor; the
            #    validator should mark it [INFERENCE] and emit no citation.
            {"chunk_id": str(grounding_chunk_id), "confidence": 0.4},
        ]
    )
    _override_reflector(stack, fake_groq)

    # Step 4: invoke the route and inspect the citations.
    response = stack.client.post(
        "/api/v1/chat/reflect",
        headers={"X-Session-Id": str(session.session_id)},
        json={"message": query},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "ok"
    data = body["data"]

    # Sub-floor sentence survives in the answer as [INFERENCE]; it must
    # not appear as a citation.
    assert "[INFERENCE]" in data["answer"]

    citations = data["citations"]
    assert citations, "expected at least one grounded citation"

    # Property 9 — every cited chunk_id was in the retrieval context.
    for c in citations:
        cid = UUID(c["chunk_id"])
        assert cid in retrieved_ids, (
            f"citation {cid} not in retrieval context {retrieved_ids}"
        )

    # Property 10 — every citation meets or exceeds the confidence floor.
    for c in citations:
        assert c["confidence"] >= 0.7, (
            f"citation confidence {c['confidence']} below 0.7 floor"
        )


# ---------------------------------------------------------------------------
# Task 6.4 — Property 11: Session expiry deletes session data
# ---------------------------------------------------------------------------


# Feature: mvp-live-demo, Property 11: Session expiry deletes session data
def test_sweep_expired_removes_session_vectors_and_rows(stack):
    """An expired user session has zero Qdrant points and zero SQLite
    chunk/session rows after :meth:`SessionManager.sweep_expired`.

    The session is created with ``expires_at`` already in the past so the
    sweep treats it as eligible. Chunks are produced via the real upload
    pipeline (calling ``Pipeline.run_upload`` directly bypasses the
    request-level session-expiry guard, which would otherwise reject the
    upload).
    """
    now = datetime.now(timezone.utc)
    expired_session = stack.metadata_store.upsert_session(
        session_id=UUID("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"),
        created_at=now - timedelta(hours=2),
        expires_at=now - timedelta(minutes=1),
        kind="user",
        sources=[],
    )
    sid = expired_session.session_id

    # Run the upload pipeline directly so the session-expiry guard in the
    # route doesn't reject the synthetic "already expired" session.
    import asyncio

    upload_response = asyncio.run(
        stack.pipeline.run_upload(
            session_id=sid,
            raw_bytes=EXPORT_ALPHA,
            filename="alpha.txt",
        )
    )
    assert upload_response.chunks, "pipeline produced no chunks"

    # Pre-sweep: data exists.
    assert stack.vector_store.count_session(sid) > 0
    assert stack.metadata_store.list_chunks(sid)
    assert stack.metadata_store.get_session(sid) is not None

    # Sweep — using "now" as the comparison moment is enough because
    # ``expires_at`` is already in the past.
    swept = stack.session_manager.sweep_expired(now=now)
    assert swept >= 1, f"expected at least one session swept, got {swept}"

    # Post-sweep: every trace of the session is gone.
    assert stack.vector_store.count_session(sid) == 0
    assert stack.metadata_store.list_chunks(sid) == []
    assert stack.metadata_store.get_session(sid) is None
    # The session manager's in-memory cache is also evicted, so a lookup
    # surfaces "unknown" rather than a stale row.
    assert stack.session_manager.get(sid) is None
    assert stack.session_manager.is_expired(sid) is True
