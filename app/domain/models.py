"""Pydantic domain models and API request/response shapes.

This module is the single source of truth for every payload that crosses the
backend boundary — both internal (service-to-service) and external (HTTP).
The frontend consumes these via OpenAPI codegen (`bunx openapi-typescript ...`),
so any change here intentionally surfaces as a typed change in the React client.

Constraints worth pointing out (per the design's "API request/response shapes"
section and Requirements 3.3, 4.1–4.3, 5.1, 6.4, 7.5):

- `MemoryChunk.intensity` is bounded to [0, 1].
- `MemoryChunk.themes` is bounded to 1–3 items per the enricher contract.
  (We allow 0 themes only on the un-enriched intermediate chunk, hence the
   distinction between `MemoryChunk` (final) and the chunker's intermediate
   `messages`-only stage in `app.services.chunker`.)
- `Citation.confidence` is bounded to [0, 1]; the validator further enforces
  a `>= 0.7` floor before emitting a citation, but the schema itself stays
  permissive so we can serialize sub-threshold rejected_claims if we ever
  decide to surface them.
- `MemoryChunk.start_time <= end_time` is enforced via a model validator.
- `SearchRequest.limit` defaults to 5 and is capped at a sensible upper bound.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.domain.enums import BoundaryReason, EmotionalTone, ThematicTag


# ---------------------------------------------------------------------------
# Core domain models
# ---------------------------------------------------------------------------


class Message(BaseModel):
    """A single parsed message from a conversation source (e.g. WhatsApp).

    The chunker groups these into `MemoryChunk` instances based on temporal
    and emotional continuity.
    """

    model_config = ConfigDict(extra="forbid")

    sender: str = Field(min_length=1, description="Display name of the message author.")
    timestamp: datetime = Field(description="When the message was sent (timezone-aware preferred).")
    content: str = Field(description="Raw message body. May be empty for system messages.")


class MemoryChunk(BaseModel):
    """A temporally and emotionally coherent group of messages.

    A `MemoryChunk` is the unit of retrieval: it carries enough context for the
    LLM to reason about, and enough metadata (tone, intensity, themes, time
    span) for the frontend to render a chunk card.
    """

    model_config = ConfigDict(extra="forbid")

    chunk_id: UUID
    session_id: UUID
    source: str = Field(
        min_length=1,
        description=(
            "Origin descriptor, e.g. 'whatsapp:demo.txt', 'journal:2024-03-15', "
            "'voice:morning-note'. Used for citation attribution."
        ),
    )
    text: str = Field(description="Concatenated chunk text used for embedding and display.")
    messages: list[Message] = Field(
        description="The constituent messages, preserved in original order.",
    )
    start_time: datetime
    end_time: datetime
    boundary_reason: BoundaryReason

    # Enrichment-derived fields. Optional during the un-enriched intermediate
    # stage; populated once the EmotionalEnricher has run.
    primary_tone: EmotionalTone | None = None
    intensity: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Emotional intensity in [0, 1] as scored by the enricher.",
    )
    themes: list[ThematicTag] = Field(
        default_factory=list,
        max_length=3,
        description=(
            "1–3 thematic tags assigned by the enricher. Empty only on the "
            "intermediate, un-enriched chunk emitted by the chunker."
        ),
    )

    @model_validator(mode="after")
    def _check_time_span(self) -> "MemoryChunk":
        if self.end_time < self.start_time:
            raise ValueError("end_time must be >= start_time")
        return self

    @field_validator("themes")
    @classmethod
    def _themes_unique(cls, value: list[ThematicTag]) -> list[ThematicTag]:
        if len(set(value)) != len(value):
            raise ValueError("themes must not contain duplicates")
        return value


class Citation(BaseModel):
    """A grounding link from a sentence in a reflection answer to a source chunk."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: UUID
    source: str = Field(min_length=1)
    date: datetime
    confidence: float = Field(ge=0.0, le=1.0)
    excerpt: str = Field(min_length=1, description="Short snippet shown in the citation badge UI.")


class ReflectionAnswer(BaseModel):
    """The grounded, validated answer returned by `/api/v1/chat/reflect`.

    `answer` may contain `[INFERENCE]` markers for sub-threshold claims that
    were preserved (vs. dropped). `rejected_claims` lists claims that fell
    below the confidence floor and were elided entirely.
    """

    model_config = ConfigDict(extra="forbid")

    answer: str
    citations: list[Citation] = Field(default_factory=list)
    rejected_claims: list[str] = Field(default_factory=list)


class ReflectionAnswerWithMode(ReflectionAnswer):
    """Reflection answer carrying an explicit mode flag for the frontend banner.

    The frontend always renders the "Analytical Companion Mode" indicator
    (Requirement 11.2). We surface the mode on the wire so the indicator can
    react if we ever introduce additional modes (e.g. a refusal banner for
    impersonation requests).
    """

    mode: Literal["analytical_companion"] = "analytical_companion"


class DemoSession(BaseModel):
    """Server-side view of a single demo session's lifecycle metadata."""

    model_config = ConfigDict(extra="forbid")

    session_id: UUID
    created_at: datetime
    expires_at: datetime
    chunk_count: int = Field(ge=0)
    sources: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_expiry(self) -> "DemoSession":
        if self.expires_at <= self.created_at:
            raise ValueError("expires_at must be strictly after created_at")
        return self


# ---------------------------------------------------------------------------
# Reusable response envelope
# ---------------------------------------------------------------------------


class ApiErrorBody(BaseModel):
    """Machine-readable error payload nested inside the response envelope."""

    model_config = ConfigDict(extra="forbid")

    code: str = Field(min_length=1, description="Stable error code, e.g. 'SESSION_NOT_FOUND'.")
    message: str = Field(min_length=1, description="Human-readable error message.")


# ---------------------------------------------------------------------------
# /api/v1/health
# ---------------------------------------------------------------------------


class DependencyStatus(str, Enum):
    """Dependency probe outcome surfaced by `/health`.

    Note: defining the enum here keeps `enums.py` focused on domain-level
    vocabulary (tones, themes, boundary reasons) while this transport-only
    enum stays colocated with the response model that uses it.
    """

    ok = "ok"
    down = "down"


class HealthDependencies(BaseModel):
    """Per-dependency health probe outcomes."""

    model_config = ConfigDict(extra="forbid")

    qdrant: DependencyStatus
    groq: DependencyStatus
    embedder: DependencyStatus


class HealthResponse(BaseModel):
    """Response payload for `GET /api/v1/health`."""

    model_config = ConfigDict(extra="forbid")

    status: DependencyStatus
    dependencies: HealthDependencies


# ---------------------------------------------------------------------------
# /api/v1/demo/initialize
# ---------------------------------------------------------------------------


class InitializeDemoRequest(BaseModel):
    """`POST /api/v1/demo/initialize` request body (currently empty)."""

    model_config = ConfigDict(extra="forbid")


class InitializeDemoResponse(BaseModel):
    """`POST /api/v1/demo/initialize` response body."""

    model_config = ConfigDict(extra="forbid")

    session_id: UUID
    expires_at: datetime
    chunk_count: int = Field(ge=0)
    sources: list[str] = Field(default_factory=list)
    suggested_questions: list[str] = Field(
        default_factory=list,
        description="3–4 starter prompts to render as chips in the chat composer.",
    )
    chunks: list[MemoryChunk] = Field(
        default_factory=list,
        description=(
            "Cloned, fully-enriched chunks bound to the new session. "
            "Surfaced inline so the frontend can populate the explore + "
            "before/after views without an extra round-trip."
        ),
    )


# ---------------------------------------------------------------------------
# /api/v1/memories/upload
# ---------------------------------------------------------------------------


class UploadParsedSummary(BaseModel):
    """Top-level parsed-file stats returned alongside the chunks."""

    model_config = ConfigDict(extra="forbid")

    message_count: int = Field(ge=0)
    date_range: tuple[datetime, datetime] = Field(
        description="(earliest, latest) message timestamps across the upload."
    )
    participants: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_date_range(self) -> "UploadParsedSummary":
        start, end = self.date_range
        if end < start:
            raise ValueError("date_range end must be >= start")
        return self


class PipelineTimings(BaseModel):
    """Per-stage wall-clock timings, in milliseconds.

    The frontend's `use-pipeline-status` hook derives the animated stage
    visualizer from this payload (Requirement 5.5, 9.5).
    """

    model_config = ConfigDict(extra="forbid")

    parse_ms: float = Field(ge=0)
    chunk_ms: float = Field(ge=0)
    enrich_ms: float = Field(ge=0)
    embed_ms: float = Field(ge=0)
    store_ms: float = Field(ge=0)


class UploadResponse(BaseModel):
    """`POST /api/v1/memories/upload` response body."""

    model_config = ConfigDict(extra="forbid")

    parsed: UploadParsedSummary
    chunks: list[MemoryChunk]
    pipeline: PipelineTimings


# ---------------------------------------------------------------------------
# /api/v1/memories/search
# ---------------------------------------------------------------------------


class SearchFilters(BaseModel):
    """Optional metadata filters layered on top of vector similarity."""

    model_config = ConfigDict(extra="forbid")

    tones: list[EmotionalTone] | None = None
    themes: list[ThematicTag] | None = None
    date_from: datetime | None = None
    date_to: datetime | None = None

    @model_validator(mode="after")
    def _check_date_window(self) -> "SearchFilters":
        if self.date_from and self.date_to and self.date_to < self.date_from:
            raise ValueError("date_to must be >= date_from")
        return self


class SearchRequest(BaseModel):
    """`POST /api/v1/memories/search` request body."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, description="Natural-language search query.")
    limit: int = Field(default=5, ge=1, le=50)
    filters: SearchFilters | None = None


class SearchResultItem(BaseModel):
    """A single hit from the vector store, with its similarity score."""

    model_config = ConfigDict(extra="forbid")

    chunk: MemoryChunk
    score: float = Field(
        ge=0.0,
        le=1.0,
        description=(
            "Normalized similarity score in [0, 1]. Results are returned in "
            "non-increasing order of this score (Requirement 6.4, Property 8)."
        ),
    )


class SearchResponse(BaseModel):
    """`POST /api/v1/memories/search` response body."""

    model_config = ConfigDict(extra="forbid")

    results: list[SearchResultItem] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# /api/v1/chat/reflect
# ---------------------------------------------------------------------------


class ReflectionAnswerEntry(BaseModel):
    """A single turn of prior chat history forwarded with a reflection request."""

    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1)


class ReflectRequest(BaseModel):
    """`POST /api/v1/chat/reflect` request body."""

    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1)
    history: list[ReflectionAnswerEntry] | None = None


# Note: the response body for `/chat/reflect` is `ReflectionAnswer` (defined
# above with the rest of the core domain models). It is referenced from the
# router and exported below.


__all__ = [
    # core domain
    "Message",
    "MemoryChunk",
    "Citation",
    "ReflectionAnswer",
    "ReflectionAnswerWithMode",
    "DemoSession",
    # error envelope
    "ApiErrorBody",
    # health
    "DependencyStatus",
    "HealthDependencies",
    "HealthResponse",
    # demo/initialize
    "InitializeDemoRequest",
    "InitializeDemoResponse",
    # memories/upload
    "UploadParsedSummary",
    "PipelineTimings",
    "UploadResponse",
    # memories/search
    "SearchFilters",
    "SearchRequest",
    "SearchResultItem",
    "SearchResponse",
    # chat/reflect
    "ReflectionAnswerEntry",
    "ReflectRequest",
]
