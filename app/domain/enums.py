"""Domain enums for the EchoVault MVP Live Demo backend.

The values here are the source of truth for the LLM JSON-mode contract used by
the Emotional Enricher and the Reflection Engine, and they double as the
discrete vocabulary surfaced to the frontend via OpenAPI.

Each enum derives from `str` so Pydantic serializes plain strings and FastAPI
emits a JSON schema with a string `enum` constraint (rather than an opaque
integer). This keeps the wire format stable and human-readable.
"""

from __future__ import annotations

from enum import Enum


class EmotionalTone(str, Enum):
    """The primary emotional tone assigned to a `MemoryChunk` by the enricher.

    These values mirror the system prompt sent to Groq/LLaMA-3 in
    `app.services.enricher` — keep them in sync with that prompt and with the
    frontend's color/iconography mapping.
    """

    reflective = "reflective"
    encouraging = "encouraging"
    anxious = "anxious"
    grateful = "grateful"
    uncertain = "uncertain"
    joyful = "joyful"
    grieving = "grieving"
    determined = "determined"


class ThematicTag(str, Enum):
    """High-level themes a `MemoryChunk` can be tagged with.

    Per the design, the enricher returns 1–3 of these per chunk. The list-bound
    constraint is enforced at the model layer (`MemoryChunk.themes`).
    """

    career = "career"
    relationships = "relationships"
    growth = "growth"
    loss = "loss"
    creativity = "creativity"
    health = "health"
    family = "family"
    identity = "identity"


class BoundaryReason(str, Enum):
    """Why the Temporal Emotional Chunker placed a boundary at a chunk's end.

    The chunker tags every chunk with exactly one of these reasons so the
    frontend can annotate the boundary visually (Requirement 10.3).
    """

    time_gap = "time_gap"
    emotional_shift = "emotional_shift"
    size_limit = "size_limit"
    end_of_stream = "end_of_stream"
