"""Unit tests for the standard error envelope and exception handlers.

Covers:
* the error code catalog matches the design ("Error Handling" section);
* the ``ok`` and ``error_envelope`` helpers produce the documented shape;
* :class:`ApiError` resolves the HTTP status from the catalog and honors
  explicit overrides;
* the registered FastAPI handlers convert raised :class:`ApiError`,
  ``HTTPException`` instances, and uncaught exceptions into the envelope
  without leaking stack traces.
"""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from app.errors import (
    ERROR_CODES,
    ApiError,
    error_envelope,
    ok,
    register_exception_handlers,
)


# ---------------------------------------------------------------------------
# Catalog
# ---------------------------------------------------------------------------


def test_error_catalog_matches_design() -> None:
    """The exact eight codes from the design must be present with the
    HTTP statuses listed in the design's "Error Handling" table."""
    assert ERROR_CODES == {
        "MISSING_SESSION": 400,
        "SESSION_NOT_FOUND": 404,
        "FILE_TOO_LARGE": 413,
        "INVALID_FILE_FORMAT": 422,
        "RATE_LIMITED": 429,
        "UPSTREAM_LLM_ERROR": 502,
        "DEPENDENCY_DOWN": 503,
        "INTERNAL_ERROR": 500,
    }


# ---------------------------------------------------------------------------
# Envelope helpers
# ---------------------------------------------------------------------------


def test_ok_envelope_shape() -> None:
    payload = {"session_id": "abc"}
    assert ok(payload) == {"status": "ok", "data": payload, "error": None}


def test_ok_envelope_default_data_is_none() -> None:
    assert ok() == {"status": "ok", "data": None, "error": None}


def test_error_envelope_shape() -> None:
    assert error_envelope("RATE_LIMITED", "give it a moment") == {
        "status": "error",
        "data": None,
        "error": {"code": "RATE_LIMITED", "message": "give it a moment"},
    }


# ---------------------------------------------------------------------------
# ApiError
# ---------------------------------------------------------------------------


def test_api_error_status_resolves_from_catalog() -> None:
    err = ApiError("FILE_TOO_LARGE", "too big")
    assert err.status == 413
    assert err.code == "FILE_TOO_LARGE"
    assert err.message == "too big"


def test_api_error_unknown_code_defaults_to_500() -> None:
    err = ApiError("NOT_A_REAL_CODE", "oops")
    assert err.status == 500


def test_api_error_explicit_status_override() -> None:
    err = ApiError("UPSTREAM_LLM_ERROR", "bad gateway", status=599)
    assert err.status == 599


# ---------------------------------------------------------------------------
# Handlers wired into a FastAPI app
# ---------------------------------------------------------------------------


def _build_app() -> FastAPI:
    app = FastAPI()
    register_exception_handlers(app)

    @app.get("/ok")
    def ok_route() -> dict:
        return ok({"hello": "world"})

    @app.get("/api-error")
    def api_error_route() -> None:
        raise ApiError("SESSION_NOT_FOUND", "expired")

    @app.get("/http-error")
    def http_error_route() -> None:
        # FastAPI's own HTTPException — should also be enveloped.
        raise HTTPException(status_code=429, detail="slow down")

    @app.get("/boom")
    def boom_route() -> None:
        raise RuntimeError("internal kaboom — should not reach the wire")

    return app


def test_success_route_returns_envelope() -> None:
    client = TestClient(_build_app())
    res = client.get("/ok")
    assert res.status_code == 200
    assert res.json() == {
        "status": "ok",
        "data": {"hello": "world"},
        "error": None,
    }


def test_api_error_returns_envelope_with_mapped_status() -> None:
    client = TestClient(_build_app())
    res = client.get("/api-error")
    assert res.status_code == 404
    assert res.json() == {
        "status": "error",
        "data": None,
        "error": {"code": "SESSION_NOT_FOUND", "message": "expired"},
    }


def test_http_exception_is_enveloped_with_known_code() -> None:
    client = TestClient(_build_app())
    res = client.get("/http-error")
    assert res.status_code == 429
    body = res.json()
    assert body["status"] == "error"
    assert body["data"] is None
    assert body["error"]["code"] == "RATE_LIMITED"
    assert body["error"]["message"] == "slow down"


def test_uncaught_exception_returns_generic_internal_error() -> None:
    client = TestClient(_build_app(), raise_server_exceptions=False)
    res = client.get("/boom")
    assert res.status_code == 500
    body = res.json()
    assert body == {
        "status": "error",
        "data": None,
        "error": {
            "code": "INTERNAL_ERROR",
            "message": "An unexpected error occurred.",
        },
    }
    # The original exception's message must not appear anywhere in the body.
    assert "kaboom" not in res.text
