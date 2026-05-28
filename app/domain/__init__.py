"""Domain models, enums, and API request/response shapes.

Re-exports the public surface so callers can write:

    from app.domain import MemoryChunk, EmotionalTone

instead of importing from the submodules directly. The submodules remain the
source of truth for definitions; this file just collects them.
"""

from app.domain.enums import BoundaryReason, EmotionalTone, ThematicTag
from app.domain.models import (
    ApiErrorBody,
    Citation,
    DemoSession,
    DependencyStatus,
    HealthDependencies,
    HealthResponse,
    InitializeDemoRequest,
    InitializeDemoResponse,
    MemoryChunk,
    Message,
    PipelineTimings,
    ReflectionAnswer,
    ReflectionAnswerEntry,
    ReflectionAnswerWithMode,
    ReflectRequest,
    SearchFilters,
    SearchRequest,
    SearchResponse,
    SearchResultItem,
    UploadParsedSummary,
    UploadResponse,
)

__all__ = [
    # enums
    "BoundaryReason",
    "EmotionalTone",
    "ThematicTag",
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
