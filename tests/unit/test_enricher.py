"""Property-based test for the Emotional Enricher.

Implements Property 5 from the ``mvp-live-demo`` design document:

    "For any ``MemoryChunk`` passed through the ``EmotionalEnricher``
    (with the LLM mocked to return well-formed JSON), the resulting
    chunk has ``primary_tone`` ∈ ``EmotionalTone`` enum,
    ``intensity`` ∈ [0, 1], and ``themes`` is a non-empty subset of
    ``ThematicTag`` enum."

The test injects a :class:`FakeGroqClient` — an async stub satisfying the
:class:`app.infrastructure.groq_client.GroqJsonClient` protocol — that
returns schema-valid JSON drawn from a Hypothesis strategy. Each example
exercises the full :class:`EmotionalEnricher.enrich` path end-to-end without
touching the network or the real Groq SDK.

The test function is synchronous so Hypothesis's example generation works
cleanly with our async enrichment call. We use ``asyncio.run`` to drive a
fresh event loop per example, avoiding the known interaction issues between
``@hypothesis.given`` and ``pytest-asyncio``'s shared loop. ``pytest-asyncio``
is still listed as a dev dependency and is the test runner backbone for the
rest of the suite.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from typing import Any
from uuid import uuid4

from hypothesis import given, settings
from hypothesis import strategies as st

from app.domain.enums import BoundaryReason, EmotionalTone, ThematicTag
from app.domain.models import MemoryChunk, Message
from app.infrastructure.groq_client import GroqJsonClient
from app.services.enricher import EmotionalEnricher


# ---------------------------------------------------------------------------
# Test doubles
# ---------------------------------------------------------------------------


class FakeGroqClient:
    """Async stub implementing :class:`GroqJsonClient`.

    Returns a fixed payload set at construction time, so each Hypothesis
    example can drive the enricher with a different schema-valid JSON
    object without subclassing or mocking the real SDK. The instance also
    records every call for optional inspection.
    """

    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload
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
            {
                "system": system,
                "user": user,
                "model": model,
                "temperature": temperature,
            }
        )
        return self.payload


def test_fake_groq_client_satisfies_protocol() -> None:
    """The fake must satisfy the protocol the enricher depends on."""
    fake = FakeGroqClient(
        {"primary_tone": "reflective", "intensity": 0.5, "themes": ["growth"]}
    )
    assert isinstance(fake, GroqJsonClient)


# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------


_TONE_VALUES: tuple[str, ...] = tuple(t.value for t in EmotionalTone)
_THEME_VALUES: tuple[str, ...] = tuple(t.value for t in ThematicTag)


def _payload_strategy() -> st.SearchStrategy[dict[str, Any]]:
    """Hypothesis strategy producing schema-valid enricher payloads.

    A valid payload mirrors the JSON contract enforced by the enricher's
    system prompt:

    * ``primary_tone`` — one of :class:`EmotionalTone`.
    * ``intensity`` — float in ``[0, 1]``.
    * ``themes`` — 1–3 unique values drawn from :class:`ThematicTag`.

    ``unique=True`` on the themes list keeps the strategy aligned with the
    ``MemoryChunk.themes`` "no duplicates" validator so we exercise the
    happy-path mapping rather than the dedupe branch.
    """
    return st.fixed_dictionaries(
        {
            "primary_tone": st.sampled_from(_TONE_VALUES),
            "intensity": st.floats(
                min_value=0.0,
                max_value=1.0,
                allow_nan=False,
                allow_infinity=False,
            ),
            "themes": st.lists(
                st.sampled_from(_THEME_VALUES),
                min_size=1,
                max_size=3,
                unique=True,
            ),
        }
    )


def _build_chunk() -> MemoryChunk:
    """Build a minimal, valid un-enriched ``MemoryChunk`` for the test.

    Hypothesis drives the LLM payload, not the chunk itself — the property
    cares about the enricher's *output*, so a single fixed input chunk is
    sufficient and keeps the strategy small.
    """
    now = datetime.now(timezone.utc)
    msg = Message(
        sender="Asha",
        timestamp=now,
        content="Today felt quiet, but in a good way.",
    )
    return MemoryChunk(
        chunk_id=uuid4(),
        session_id=uuid4(),
        source="whatsapp:test.txt",
        text="Asha: Today felt quiet, but in a good way.",
        messages=[msg],
        start_time=now,
        end_time=now + timedelta(minutes=1),
        boundary_reason=BoundaryReason.end_of_stream,
    )


# ---------------------------------------------------------------------------
# Property test
# ---------------------------------------------------------------------------


# Feature: mvp-live-demo, Property 5: Enricher produces valid emotional metadata
# Validates: Requirements 4.1, 4.2, 4.3
@settings(max_examples=100)
@given(payload=_payload_strategy())
def test_enricher_produces_valid_emotional_metadata(payload: dict[str, Any]) -> None:
    """Enriched chunks always carry a valid tone, in-range intensity, and non-empty themes."""
    chunk = _build_chunk()
    fake_groq = FakeGroqClient(payload)
    enricher = EmotionalEnricher(fake_groq)

    enriched = asyncio.run(enricher.enrich(chunk))

    # primary_tone must be a member of the EmotionalTone enum.
    assert isinstance(enriched.primary_tone, EmotionalTone), (
        f"primary_tone {enriched.primary_tone!r} is not an EmotionalTone member "
        f"(payload={payload!r})"
    )

    # intensity must be a float in [0, 1].
    assert isinstance(enriched.intensity, float), (
        f"intensity {enriched.intensity!r} is not a float (payload={payload!r})"
    )
    assert 0.0 <= enriched.intensity <= 1.0, (
        f"intensity {enriched.intensity!r} outside [0, 1] (payload={payload!r})"
    )

    # themes must be a non-empty subset of ThematicTag.
    assert enriched.themes, f"themes is empty (payload={payload!r})"
    assert all(isinstance(t, ThematicTag) for t in enriched.themes), (
        f"themes {enriched.themes!r} contains non-ThematicTag members "
        f"(payload={payload!r})"
    )

    # The enricher caps themes at 3 (matches MemoryChunk.themes max_length).
    assert len(enriched.themes) <= 3, (
        f"themes {enriched.themes!r} exceeds the 3-tag cap (payload={payload!r})"
    )

    # The fake should have been called exactly once for a single-chunk enrich.
    assert len(fake_groq.calls) == 1, (
        f"expected 1 Groq call, got {len(fake_groq.calls)}"
    )
