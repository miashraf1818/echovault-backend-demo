"""Health endpoint for `/api/v1/health`.

Reports liveness and a coarse `ok` / `down` probe for each external
dependency the demo backend talks to (Qdrant, Groq, the embedding model).

The probes here are intentionally **stubs** — they verify that the
dependency is *configured* (env var present) rather than performing a live
network or model call. That keeps the endpoint cheap, offline-safe, and
guaranteed not to crash when a dependency has not been bootstrapped yet.

Live connectivity probes are layered in once the corresponding
infrastructure modules land:

* Qdrant   -> task 3.9 (`app.infrastructure.vector_store`)
* Embedder -> task 3.7 (`app.services.embedder`)
* Groq     -> task 3.5 (`app.infrastructure.groq_client`)
"""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter
from pydantic import BaseModel

from app.config import Settings, get_settings
from app.errors import ok

DependencyStatus = Literal["ok", "down"]
OverallStatus = Literal["ok", "degraded"]


class HealthDependencies(BaseModel):
    """Per-dependency probe results."""

    qdrant: DependencyStatus
    groq: DependencyStatus
    embedder: DependencyStatus


class HealthResponse(BaseModel):
    """Body returned by `GET /api/v1/health`."""

    status: OverallStatus
    dependencies: HealthDependencies


router = APIRouter(tags=["health"])


def _probe_qdrant(settings: Settings) -> DependencyStatus:
    """Return ``ok`` if a Qdrant local storage path is configured.

    The vector store wrapper (task 3.9) will replace this with a real
    `qdrant-client` collection ping.
    """
    try:
        return "ok" if settings.qdrant_path.strip() else "down"
    except Exception:  # pragma: no cover — defensive: never crash health
        return "down"


def _probe_groq(settings: Settings) -> DependencyStatus:
    """Return ``ok`` if a Groq API key has been provided.

    A live `chat.completions` ping is reserved for the smoke test suite
    (see `pytest -m smoke`) so this endpoint stays free of outbound calls.
    """
    try:
        return "ok" if settings.groq_api_key.strip() else "down"
    except Exception:  # pragma: no cover
        return "down"


def _probe_embedder(settings: Settings) -> DependencyStatus:
    """Return ``ok`` if an embedding model identifier is configured.

    Loading `sentence-transformers` here would be far too heavy for a
    health probe; the embedder service (task 3.7) lazy-loads on first use.
    """
    try:
        return "ok" if settings.embed_model.strip() else "down"
    except Exception:  # pragma: no cover
        return "down"


@router.get("/health")
def health() -> dict[str, Any]:
    """Liveness probe with per-dependency status.

    The body inside ``data`` reports ``status="ok"`` when every probe
    reports ``ok``, otherwise ``status="degraded"``. The HTTP status is
    always 200 — callers inspect the envelope to make routing decisions.

    Wrapped in the standard ``{ status, data, error }`` envelope (per
    Requirement 1.3) so the typed frontend client and every other route
    share one response shape.
    """
    settings = get_settings()
    dependencies = HealthDependencies(
        qdrant=_probe_qdrant(settings),
        groq=_probe_groq(settings),
        embedder=_probe_embedder(settings),
    )
    overall: OverallStatus = (
        "ok"
        if all(value == "ok" for value in dependencies.model_dump().values())
        else "degraded"
    )
    body = HealthResponse(status=overall, dependencies=dependencies)
    return ok(body.model_dump())
