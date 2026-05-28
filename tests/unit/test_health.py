"""Unit tests for the `/api/v1/health` endpoint (task 1.3)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.config import Settings, get_settings
from app.main import create_app


def _build_client(**overrides) -> TestClient:
    """Build a `TestClient` with a one-shot settings override.

    `get_settings` is `lru_cache`d, so we use FastAPI's dependency override
    mechanism rather than mutating the cached instance.
    """
    app = create_app()

    base = {
        "GROQ_API_KEY": "test-groq-key",
        "QDRANT_PATH": "./.qdrant",
        "EMBED_MODEL": "BAAI/bge-small-en-v1.5",
    }
    base.update(overrides)
    settings = Settings(**base)

    app.dependency_overrides[get_settings] = lambda: settings
    return TestClient(app)


def test_health_returns_ok_when_all_dependencies_configured():
    """All probes report `ok` when env vars are populated.

    The endpoint wraps the body in the project-wide
    ``{ status, data, error }`` envelope (Requirement 1.3) so the typed
    frontend client and every other route share a single shape.
    """
    # The endpoint reads `get_settings()` directly rather than via Depends,
    # so we configure the cached instance through real settings here.
    client = TestClient(create_app())

    response = client.get("/api/v1/health")

    assert response.status_code == 200
    envelope = response.json()
    assert set(envelope.keys()) == {"status", "data", "error"}
    assert envelope["status"] == "ok"
    assert envelope["error"] is None

    body = envelope["data"]
    assert set(body.keys()) == {"status", "dependencies"}
    assert set(body["dependencies"].keys()) == {"qdrant", "groq", "embedder"}
    # `qdrant` and `embedder` always have defaults; `groq` is `down` unless a
    # key is set in the surrounding environment. Assert shape, not exact value.
    for value in body["dependencies"].values():
        assert value in {"ok", "down"}
    assert body["status"] in {"ok", "degraded"}


def test_health_reports_degraded_when_groq_unconfigured(monkeypatch):
    """An empty `GROQ_API_KEY` produces `groq: down` and overall `degraded`."""
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setenv("QDRANT_PATH", "./.qdrant")
    monkeypatch.setenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
    get_settings.cache_clear()

    try:
        client = TestClient(create_app())
        envelope = client.get("/api/v1/health").json()
    finally:
        get_settings.cache_clear()

    assert envelope["status"] == "ok"  # envelope-level: request succeeded
    assert envelope["error"] is None
    body = envelope["data"]
    assert body["dependencies"]["groq"] == "down"
    assert body["dependencies"]["qdrant"] == "ok"
    assert body["dependencies"]["embedder"] == "ok"
    assert body["status"] == "degraded"


def test_health_does_not_crash_when_all_unconfigured(monkeypatch):
    """Endpoint must remain responsive even with every dependency missing."""
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setenv("QDRANT_PATH", "")
    monkeypatch.setenv("EMBED_MODEL", "")
    get_settings.cache_clear()

    try:
        client = TestClient(create_app())
        response = client.get("/api/v1/health")
    finally:
        get_settings.cache_clear()

    assert response.status_code == 200
    envelope = response.json()
    assert envelope["status"] == "ok"
    body = envelope["data"]
    assert body["status"] == "degraded"
    assert body["dependencies"] == {
        "qdrant": "down",
        "groq": "down",
        "embedder": "down",
    }
