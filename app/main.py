"""FastAPI application entrypoint.

Wires the application instance, CORS, and v1 router registration. Routers
themselves (health, memories, chat, demo) are added in subsequent tasks of the
`mvp-live-demo` spec.

Background lifecycle (Task 5.4 / Requirements 11.4, 11.5)
---------------------------------------------------------
On application startup we launch a single ``asyncio`` task that calls
:meth:`SessionManager.sweep_expired` every :data:`SWEEP_INTERVAL_SECONDS`
seconds. The loop swallows individual sweep exceptions so a transient Qdrant
or SQLite failure does not kill the worker.

On shutdown (e.g. ``SIGTERM`` from the container runtime) we:

1. Cancel the sweep task and await its termination.
2. Flush every **non-seed** session by invoking ``sweep_expired`` with a
   far-future timestamp — :func:`MetadataStore.list_expired_sessions`
   excludes seeded sessions, so the demo template survives restarts while
   user uploads are scrubbed before the process exits.

The loop and the flush are exposed as module-level helpers
(:func:`start_background_sweep`, :func:`flush_all_user_sessions`) so unit
tests can drive them directly without standing up a real FastAPI lifespan.
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1 import chat as chat_router
from app.api.v1 import demo as demo_router
from app.api.v1 import health as health_router
from app.api.v1 import memories as memories_router
from app.api.v1.dependencies import get_session_manager
from app.config import Settings, get_settings
from app.errors import register_exception_handlers
from app.infrastructure.session_manager import SessionManager

logger = logging.getLogger(__name__)


# --- Background sweep configuration ------------------------------------------
# Production cadence per the design (Requirement 11.5): every 5 minutes.
# Exposed as a module attribute so tests can monkeypatch a faster interval
# without rewiring the lifespan.
SWEEP_INTERVAL_SECONDS: float = 300.0


async def _sweep_loop(
    session_manager: SessionManager, interval_seconds: float
) -> None:
    """Run :meth:`SessionManager.sweep_expired` on a fixed cadence.

    The loop is structured so that:

    * ``asyncio.sleep`` is the cancellation point — when the lifespan
      cancels us during shutdown, ``CancelledError`` propagates and the
      task ends cleanly.
    * Any exception raised by ``sweep_expired`` itself is logged and
      swallowed so a single bad sweep (e.g. a transient SQLite lock or
      Qdrant hiccup) does not prevent future sweeps from running.
    """
    logger.info(
        "background sweep loop started (interval=%.1fs)", interval_seconds
    )
    while True:
        try:
            await asyncio.sleep(interval_seconds)
        except asyncio.CancelledError:
            logger.info("background sweep loop cancelled")
            raise
        try:
            swept = session_manager.sweep_expired()
            if swept:
                logger.info("background sweep removed %d session(s)", swept)
        except Exception:  # noqa: BLE001 - keep the loop alive
            logger.exception("sweep_expired raised; continuing loop")


def start_background_sweep(
    session_manager: SessionManager, interval_seconds: float
) -> "asyncio.Task[None]":
    """Schedule :func:`_sweep_loop` on the running event loop and return it.

    Extracted from the lifespan so unit tests can call it directly with a
    short interval and assert behavior without spinning up a FastAPI app.
    """
    return asyncio.create_task(
        _sweep_loop(session_manager, interval_seconds),
        name="echovault-session-sweep",
    )


def flush_all_user_sessions(session_manager: SessionManager) -> int:
    """Delete every non-seed session synchronously.

    Implementation note: ``MetadataStore.list_expired_sessions`` already
    filters out ``kind == "seed"``, so we can flush every user session by
    asking the manager to sweep with a timestamp far in the future. This
    keeps the cleanup logic in one place (``sweep_expired``) instead of
    duplicating the vector-store-then-metadata-store ordering here.

    Returns the number of sessions removed.
    """
    far_future = datetime.now(timezone.utc) + timedelta(days=365 * 100)
    return session_manager.sweep_expired(now=far_future)


async def _auto_seed(settings: Settings) -> None:
    """Build (or refresh) the demo seed session at startup.

    On hosts without persistent storage (Render free tier, etc.) the
    Qdrant + SQLite stores are empty on every cold boot. Without seed
    data, ``/api/v1/demo/initialize`` would return ``DEPENDENCY_DOWN``.
    Running the seed loader during the lifespan startup keeps the demo
    self-bootstrapping with no manual ``flyctl ssh ... seed_demo.py``
    step.

    This is opt-in (``AUTO_SEED_ON_BOOT=true``) because dev runs that
    already executed ``make seed`` shouldn't pay the cost on every reload.
    """
    # Local import keeps the heavy seed pipeline out of module-load.
    from app.api.v1.dependencies import (
        get_embedder,
        get_metadata_store,
        get_vector_store,
    )
    from app.services.demo_seed import (
        SEED_SESSION_ID,
        build_seed_session,
    )

    metadata_store = get_metadata_store()
    vector_store = get_vector_store()

    # If the seed already exists (e.g. mounted volume on a paid host),
    # short-circuit so we don't re-embed on every reload.
    existing = metadata_store.get_session(SEED_SESSION_ID)
    existing_chunks = metadata_store.list_chunks(SEED_SESSION_ID)
    if existing is not None and existing_chunks:
        logger.info(
            "Auto-seed: skipping (seed session already present, %d chunks).",
            len(existing_chunks),
        )
        return

    embedder = get_embedder()
    logger.info("Auto-seed: building demo seed session at boot…")
    started = datetime.now(timezone.utc)
    # `use_cache=False` forces a fresh enrich+embed pass, since the
    # gzipped cache lives in the image (read-only). We could honour the
    # cache, but on free hosts it's small enough that re-running keeps
    # things simple.
    await build_seed_session(
        embedder=embedder,
        vector_store=vector_store,
        metadata_store=metadata_store,
        use_cache=True,
    )
    elapsed = (datetime.now(timezone.utc) - started).total_seconds()
    logger.info("Auto-seed: complete in %.1fs.", elapsed)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Application lifespan: launch the sweep loop, flush on shutdown.

    See module docstring for the rationale. Wrapped as an
    ``asynccontextmanager`` so FastAPI can manage startup / shutdown via
    the modern lifespan protocol (the deprecated ``@app.on_event`` hooks
    are intentionally avoided).
    """
    session_manager = get_session_manager()
    sweep_task = start_background_sweep(session_manager, SWEEP_INTERVAL_SECONDS)

    # Auto-seed on boot when AUTO_SEED_ON_BOOT=true. Free hosts (Render's
    # 512 MB tier, etc.) don't keep a persistent disk between cold starts,
    # so the seed Qdrant + SQLite state must be rebuilt every wake-up.
    # The flag is opt-in so dev runs that already ran `make seed` don't
    # waste time rebuilding.
    settings = get_settings()
    if settings.auto_seed_on_boot:
        try:
            await _auto_seed(settings)
        except Exception:  # noqa: BLE001 - never block startup
            logger.exception("auto-seed on boot failed; /demo/initialize will return 503 until seeded")

    try:
        yield
    finally:
        # Cancel the loop and absorb the resulting CancelledError so
        # shutdown stays clean even if the task is mid-sleep.
        sweep_task.cancel()
        try:
            await sweep_task
        except asyncio.CancelledError:
            pass
        except Exception:  # noqa: BLE001 - never block shutdown
            logger.exception("background sweep task raised during shutdown")
        # Flush all user sessions before the process exits so we never
        # retain user uploads across a deploy (Requirement 11.5).
        try:
            flushed = flush_all_user_sessions(session_manager)
            if flushed:
                logger.info(
                    "flushed %d non-seed session(s) during shutdown", flushed
                )
        except Exception:  # noqa: BLE001 - never block shutdown
            logger.exception("flush_all_user_sessions failed during shutdown")


def create_app() -> FastAPI:
    """Build and configure the FastAPI application.

    Kept as a factory so tests can construct fresh instances with overridden
    settings if needed.
    """
    settings = get_settings()

    app = FastAPI(
        title="EchoVault AI — MVP Live Demo",
        version="0.1.0",
        description=(
            "Backend for the EchoVault AI Temporal Emotional RAG demo. "
            "Exposes a versioned REST API under /api/v1."
        ),
        lifespan=lifespan,
    )

    # CORS — allow the frontend origin(s) configured via FRONTEND_ORIGIN.
    # Accepts either a single origin or a comma-separated list, so a
    # production deploy can serve both apex and `www` subdomains without
    # an extra config field. Empty entries are filtered out.
    cors_origins = [
        origin.strip()
        for origin in settings.frontend_origin.split(",")
        if origin.strip()
    ]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins or [settings.frontend_origin],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Exception handlers — convert ApiError, HTTPException, and uncaught
    # exceptions into the standard `{ status, data, error }` envelope.
    register_exception_handlers(app)

    # --- v1 router registration -----------------------------------------------
    app.include_router(health_router.router, prefix="/api/v1")
    app.include_router(memories_router.router, prefix="/api/v1")
    app.include_router(chat_router.router, prefix="/api/v1")
    app.include_router(demo_router.router, prefix="/api/v1")

    return app


app = create_app()
