"""Unit tests for `app.services.validator.GroundingValidator`.

Exercises the validator's behavior across the four edge cases called out
in Task 6.5 plus the empty-draft shortcut:

* All sentences grounded above the floor → all get citations.
* All sentences below the floor → all marked ``[INFERENCE]``, no citations.
* Mixed → citations for the strong claims, ``[INFERENCE]`` for the weak.
* Empty draft → empty answer, empty citations.

The Groq client is replaced by a programmable :class:`FakeGroqClient` that
returns one canned per-call response in FIFO order.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any
from uuid import UUID, uuid4

import pytest

from app.domain.enums import BoundaryReason, EmotionalTone, ThematicTag
from app.domain.models import MemoryChunk, Message
from app.infrastructure.groq_client import GroqJsonClient
from app.services.validator import (
    CONFIDENCE_FLOOR,
    GroundingValidator,
)


# ---------------------------------------------------------------------------
# Test doubles
# ---------------------------------------------------------------------------


class FakeGroqClient:
    """Async stub satisfying :class:`GroqJsonClient`.

    Returns the next item from ``responses`` per call (FIFO). Records every
    call so tests can assert the validator queried the model the expected
    number of times.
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


def _make_chunk(text: str) -> MemoryChunk:
    """Build a fully-enriched chunk for use as validator context."""
    now = datetime.now(timezone.utc)
    return MemoryChunk(
        chunk_id=uuid4(),
        session_id=uuid4(),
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


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_empty_draft_yields_empty_answer() -> None:
    """An empty draft short-circuits to an empty answer with no citations."""
    fake = FakeGroqClient([])
    validator = GroundingValidator(fake)
    chunk = _make_chunk("Asha shared encouragement about Riya's career growth.")

    result = await validator.validate("", [chunk])

    assert result.answer == ""
    assert result.citations == []
    assert result.rejected_claims == []
    # The validator must not have called the LLM for an empty draft.
    assert fake.calls == []


@pytest.mark.asyncio
async def test_whitespace_draft_yields_empty_answer() -> None:
    """A whitespace-only draft is treated identically to an empty one."""
    fake = FakeGroqClient([])
    validator = GroundingValidator(fake)
    chunk = _make_chunk("Asha shared encouragement about Riya's career growth.")

    result = await validator.validate("   \n\t  ", [chunk])

    assert result.answer == ""
    assert result.citations == []
    assert fake.calls == []


@pytest.mark.asyncio
async def test_all_sentences_grounded_emit_citations() -> None:
    """When every sentence scores ≥ 0.7, every sentence carries through and
    every supporting chunk produces exactly one citation."""
    chunk_a = _make_chunk("Asha encouraged Riya during a tough week at work.")
    chunk_b = _make_chunk("Riya wrote about feeling more confident afterwards.")

    fake = FakeGroqClient(
        [
            {"chunk_id": str(chunk_a.chunk_id), "confidence": 0.92},
            {"chunk_id": str(chunk_b.chunk_id), "confidence": 0.81},
        ]
    )
    validator = GroundingValidator(fake)

    draft = (
        "Asha offered Riya encouragement during a stressful stretch. "
        "Riya later reflected on feeling more confident."
    )
    result = await validator.validate(draft, [chunk_a, chunk_b])

    # Both sentences flow through unchanged (no [INFERENCE] tags).
    assert "[INFERENCE]" not in result.answer
    # The validator preserves both sentences in order, joined by a single space.
    assert "Asha offered Riya encouragement" in result.answer
    assert "Riya later reflected" in result.answer

    # Two citations, one per supporting chunk.
    assert len(result.citations) == 2
    cited_ids = {c.chunk_id for c in result.citations}
    assert cited_ids == {chunk_a.chunk_id, chunk_b.chunk_id}

    # Every emitted citation meets the confidence floor.
    for citation in result.citations:
        assert citation.confidence >= CONFIDENCE_FLOOR

    # No rejected claims.
    assert result.rejected_claims == []

    # One LLM call per sentence.
    assert len(fake.calls) == 2


@pytest.mark.asyncio
async def test_all_sentences_below_threshold_are_marked_inference() -> None:
    """When no sentence clears the floor, every sentence is preserved with
    an `[INFERENCE]` prefix and no citations are emitted.

    Validates Requirements 7.4 and 7.6: the validator's behavior when the
    Reflector's draft cannot be grounded — the user-facing answer keeps
    every original sentence visible (so the model's reasoning isn't
    silently dropped) but each sentence is marked with ``[INFERENCE]``
    and the citation list is empty.
    """
    chunk = _make_chunk("Asha encouraged Riya during a tough week at work.")
    fake = FakeGroqClient(
        [
            {"chunk_id": str(chunk.chunk_id), "confidence": 0.4},
            {"chunk_id": None, "confidence": 0.2},
            {"chunk_id": str(chunk.chunk_id), "confidence": 0.5},
        ]
    )
    validator = GroundingValidator(fake)

    sentences = [
        "Asha probably felt anxious about the conversation.",
        "Riya might have wanted more reassurance.",
        "They both seemed uncertain.",
    ]
    draft = " ".join(sentences)
    result = await validator.validate(draft, [chunk])

    # Every sentence carries the [INFERENCE] marker.
    inference_count = result.answer.count("[INFERENCE]")
    assert inference_count == 3

    # The user-facing answer preserves every original sentence verbatim,
    # each prefixed with [INFERENCE]. This is the contract from Req 7.6:
    # sub-threshold claims are kept visible rather than dropped.
    for sentence in sentences:
        assert f"[INFERENCE] {sentence}" in result.answer

    # No citations at all (Requirement 7.4: confidence floor is 0.7).
    assert result.citations == []

    # Every original sentence is recorded as a rejected claim.
    assert result.rejected_claims == sentences

    # Three sentences => three LLM calls.
    assert len(fake.calls) == 3


@pytest.mark.asyncio
async def test_opinion_only_draft_marked_inference() -> None:
    """A non-empty draft made entirely of opinion/framing sentences (no
    factual claims) returns chunk_id=null from the validator LLM and is
    preserved with `[INFERENCE]` markers and no citations.

    This is the "answer with no claims" case from Task 6.5 where the draft
    isn't empty — it's just non-factual. Validates Requirements 7.4 / 7.6.
    """
    chunk = _make_chunk("Asha encouraged Riya during a tough week at work.")
    # Every LLM response is null chunk_id with low confidence — the model
    # correctly recognizes there's no factual claim to ground.
    fake = FakeGroqClient(
        [
            {"chunk_id": None, "confidence": 0.1},
            {"chunk_id": None, "confidence": 0.0},
            {"chunk_id": None, "confidence": 0.05},
        ]
    )
    validator = GroundingValidator(fake)

    sentences = [
        "It's worth pausing to reflect on what matters.",
        "Sometimes the best thing is to listen quietly.",
        "Growth often comes from sitting with uncertainty.",
    ]
    draft = " ".join(sentences)
    result = await validator.validate(draft, [chunk])

    # Every opinion sentence is marked [INFERENCE] and preserved.
    for sentence in sentences:
        assert f"[INFERENCE] {sentence}" in result.answer

    # No citations — there were no factual claims to ground.
    assert result.citations == []
    assert result.rejected_claims == sentences
    assert len(fake.calls) == 3


@pytest.mark.asyncio
async def test_mixed_grounding_produces_citations_and_inference_markers() -> None:
    """Strong sentences get citations, weak ones get `[INFERENCE]`."""
    chunk = _make_chunk("Asha encouraged Riya during a tough week at work.")
    fake = FakeGroqClient(
        [
            {"chunk_id": str(chunk.chunk_id), "confidence": 0.85},  # grounded
            {"chunk_id": None, "confidence": 0.3},  # ungrounded
            {"chunk_id": str(chunk.chunk_id), "confidence": 0.6},  # below floor
        ]
    )
    validator = GroundingValidator(fake)

    draft = (
        "Asha offered Riya encouragement during a stressful stretch. "
        "She probably felt nervous beforehand. "
        "Riya may have appreciated the support."
    )
    result = await validator.validate(draft, [chunk])

    # First sentence is unmarked; the other two are marked.
    assert "[INFERENCE] She probably felt nervous" in result.answer
    assert "[INFERENCE] Riya may have appreciated" in result.answer
    # The grounded sentence appears without an [INFERENCE] prefix.
    assert "Asha offered Riya encouragement" in result.answer
    assert not result.answer.startswith("[INFERENCE]")

    # Exactly one citation, for the grounded chunk.
    assert len(result.citations) == 1
    citation = result.citations[0]
    assert citation.chunk_id == chunk.chunk_id
    assert citation.confidence >= CONFIDENCE_FLOOR
    # The excerpt + source come from the chunk metadata.
    assert citation.source == chunk.source

    # Two rejected claims (the two weakly-grounded sentences).
    assert len(result.rejected_claims) == 2


@pytest.mark.asyncio
async def test_unknown_chunk_id_is_treated_as_ungrounded() -> None:
    """A high confidence on a chunk_id outside the context window must not
    produce a citation — the validator only trusts the supplied chunks."""
    real_chunk = _make_chunk("Real context about Riya's career growth.")
    bogus_id = uuid4()
    fake = FakeGroqClient(
        [
            {"chunk_id": str(bogus_id), "confidence": 0.99},
        ]
    )
    validator = GroundingValidator(fake)

    result = await validator.validate(
        "This claim references a chunk we never retrieved.", [real_chunk]
    )

    assert "[INFERENCE]" in result.answer
    assert result.citations == []


@pytest.mark.asyncio
async def test_duplicate_chunk_supports_one_citation_per_chunk() -> None:
    """If two sentences cite the same chunk, the citation is emitted once."""
    chunk = _make_chunk("Asha encouraged Riya during a tough week at work.")
    fake = FakeGroqClient(
        [
            {"chunk_id": str(chunk.chunk_id), "confidence": 0.9},
            {"chunk_id": str(chunk.chunk_id), "confidence": 0.95},
        ]
    )
    validator = GroundingValidator(fake)

    draft = (
        "Asha encouraged Riya through a hard stretch. "
        "Asha was a steady source of support."
    )
    result = await validator.validate(draft, [chunk])

    assert len(result.citations) == 1
    assert result.citations[0].chunk_id == chunk.chunk_id


@pytest.mark.asyncio
async def test_llm_failure_falls_through_to_inference() -> None:
    """If the validator's Groq call fails, the sentence becomes [INFERENCE]."""

    class BoomClient:
        def __init__(self) -> None:
            self.calls = 0

        async def chat_json(
            self,
            *,
            system: str,
            user: str,
            model: str | None = None,
            temperature: float = 0.0,
        ) -> dict[str, Any]:
            self.calls += 1
            raise RuntimeError("simulated network blip")

    boom = BoomClient()
    validator = GroundingValidator(boom)
    chunk = _make_chunk("Some context.")

    result = await validator.validate("A claim about something.", [chunk])

    assert result.answer.startswith("[INFERENCE]")
    assert result.citations == []
    assert boom.calls == 1


@pytest.mark.asyncio
async def test_single_sentence_without_terminal_punctuation() -> None:
    """A draft consisting of a single sentence with no terminal punctuation
    is still treated as one sentence and validated.

    The splitter (`re.split(r"(?<=[.!?])\\s+", ...)`) only breaks on
    sentence-terminal punctuation followed by whitespace, so a draft like
    ``"Asha encouraged Riya during a hard week"`` produces exactly one
    sentence — the validator must still issue one LLM call and emit one
    citation when grounded.
    """
    chunk = _make_chunk("Asha encouraged Riya during a tough week at work.")
    fake = FakeGroqClient(
        [{"chunk_id": str(chunk.chunk_id), "confidence": 0.9}]
    )
    validator = GroundingValidator(fake)

    draft = "Asha encouraged Riya during a hard week"  # no period, no newline
    result = await validator.validate(draft, [chunk])

    # Exactly one LLM call (one sentence).
    assert len(fake.calls) == 1
    # Sentence flowed through without an [INFERENCE] tag.
    assert "[INFERENCE]" not in result.answer
    assert draft in result.answer
    # One citation back to the supporting chunk.
    assert len(result.citations) == 1
    assert result.citations[0].chunk_id == chunk.chunk_id


@pytest.mark.asyncio
async def test_embedded_newlines_without_terminal_punctuation() -> None:
    """A draft with embedded newlines but no sentence-terminal punctuation
    is treated as a single sentence.

    The splitter intentionally does NOT split on raw whitespace — only on
    `[.!?]` followed by whitespace. This documents that contract: an LLM
    that returned a multi-line draft without periods would be validated as
    one claim, which is the behavior we expect for the MVP.
    """
    chunk = _make_chunk("Asha encouraged Riya during a tough week at work.")
    fake = FakeGroqClient(
        [{"chunk_id": str(chunk.chunk_id), "confidence": 0.92}]
    )
    validator = GroundingValidator(fake)

    draft = "Asha encouraged Riya\nduring a hard week\nat work"
    result = await validator.validate(draft, [chunk])

    # One LLM call — splitter did not break on the newlines.
    assert len(fake.calls) == 1
    # The single grounded sentence produces a single citation.
    assert len(result.citations) == 1
    assert result.citations[0].chunk_id == chunk.chunk_id
    # The original text (without leading [INFERENCE]) is preserved.
    assert "[INFERENCE]" not in result.answer
