"""CLI entry point for ``make seed`` — builds the demo seed session.

Idempotent: re-running this script is safe. Both the vector store and the
metadata store upsert by UUID, and the enriched-chunks cache lets repeat
runs skip the LLM-heavy enrichment stage entirely.

Run via::

    make seed
    # or directly:
    python scripts/seed_demo.py

The heavy lifting lives in :mod:`app.services.demo_seed` so the API layer
(`/api/v1/demo/initialize`) and the integration tests can reuse the same
pipeline without shelling out.
"""

from __future__ import annotations

import asyncio
import logging
import sys
import time
from pathlib import Path

# Allow running the script directly (`python scripts/seed_demo.py`) by
# making the project root importable. The repo layout puts ``app/`` and
# ``scripts/`` as siblings, so we prepend the parent of this file's
# directory to ``sys.path`` before any ``app.*`` imports.
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from app.config import get_settings  # noqa: E402  - sys.path mutation above
from app.infrastructure.metadata_store import MetadataStore  # noqa: E402
from app.infrastructure.vector_store import VectorStore  # noqa: E402
from app.services.demo_seed import SEED_SESSION_ID, build_seed_session  # noqa: E402
from app.services.embedder import BGEEmbedder  # noqa: E402

logger = logging.getLogger("seed_demo")


def _configure_logging() -> None:
    """Set up minimal stdout logging tuned for a one-shot CLI."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


async def _run() -> None:
    settings = get_settings()
    logger.info("Seeding demo session %s", SEED_SESSION_ID)
    logger.info("  qdrant_path=%s", settings.qdrant_path)
    logger.info("  metadata_db=%s", settings.metadata_db_path)
    logger.info("  embed_model=%s", settings.embed_model)

    started = time.perf_counter()
    vector_store = VectorStore.from_settings(settings)
    metadata_store = MetadataStore.from_settings(settings)
    embedder = BGEEmbedder()

    try:
        session = await build_seed_session(
            embedder=embedder,
            vector_store=vector_store,
            metadata_store=metadata_store,
        )
        chunk_count = len(metadata_store.list_chunks(SEED_SESSION_ID))
    finally:
        # Release the embedded Qdrant directory lock and the SQLite engine
        # so subsequent processes (the FastAPI server, another seed run)
        # can take ownership without an "already locked" error.
        vector_store.close()
        metadata_store.close()

    elapsed = time.perf_counter() - started
    logger.info(
        "Seed complete in %.2fs. session_id=%s chunks=%d sources=%s",
        elapsed,
        session.session_id,
        chunk_count,
        ", ".join(session.sources) or "<none>",
    )


def main() -> None:
    _configure_logging()
    try:
        asyncio.run(_run())
    except Exception as exc:  # noqa: BLE001 - top-level CLI handler
        logger.exception("Seed failed: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
