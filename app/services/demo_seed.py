"""Demo seed loader.

Builds the canonical "seed" session pre-loaded with the synthetic sample
data shipped under ``app/data/seed/``. This module is the single source
of truth used by both ``scripts/seed_demo.py`` (the CLI seed) and
``app/api/v1/demo.py`` (the ``/demo/initialize`` endpoint).

Pipeline shape
--------------
The seed loader stitches three asset types into the same chunk pipeline:

* ``whatsapp_sample.txt`` — parsed by :class:`WhatsAppParser`, then
  chunked by :class:`TemporalChunker`, then enriched.
* ``journal_entries.json`` — each entry becomes a one-message
  :class:`MemoryChunk` directly (no parser/chunker needed). The chunk's
  ``source`` is ``"journal:<YYYY-MM-DD>"``.
* ``voice_note.json`` — converted into a single one-message chunk with
  ``source="voice:<YYYY-MM-DD>"``.

All chunks share the canonical :data:`SEED_SESSION_ID` so the demo
router can find them with a single ``list_chunks(SEED_SESSION_ID)``
lookup.

Idempotence + caching
---------------------
The loader writes a gzipped JSON cache of the enriched chunks at
:data:`SEED_CACHE_PATH`. Subsequent runs short-circuit the (LLM-heavy)
enrichment stage by replaying the cache. Embedding + storage still run
on every invocation because:

* the embedder is cheap on the demo dataset (~30 chunks), and
* upserts in both stores are keyed by UUID, so re-running produces no
  duplicates.

When :envvar:`GROQ_API_KEY` is unset *and* the cache is missing, the
loader falls back to a deterministic stub enricher (reflective / 0.5 /
growth) so a fresh checkout can build the demo seed offline.
"""

from __future__ import annotations

import gzip
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

from app.config import get_settings
from app.domain.enums import BoundaryReason
from app.domain.models import MemoryChunk, Message
from app.infrastructure.groq_client import GroqJsonClient
from app.infrastructure.metadata_store import MetadataStore, StoredSession
from app.infrastructure.vector_store import VectorStore
from app.services.chunker import TemporalChunker
from app.services.embedder import Embedder
from app.services.enricher import EmotionalEnricher
from app.services.parser import WhatsAppParser

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: Stable UUID stamped onto every seed chunk and the seed session row.
#: Sharing it across the loader and the demo router lets
#: ``/demo/initialize`` look up the seed deterministically without a
#: separate "seed" table or sentinel column.
SEED_SESSION_ID: UUID = UUID("00000000-0000-0000-0000-000000000001")

#: Directory holding the bundled seed assets (relative to this module).
SEED_DIR: Path = Path(__file__).resolve().parents[1] / "data" / "seed"

#: Gzipped cache of enriched chunks. Subsequent seed runs replay this
#: instead of calling Groq, which keeps the demo reproducible offline
#: and avoids burning tokens on every container restart.
SEED_CACHE_PATH: Path = SEED_DIR / ".cache" / "enriched_chunks.json.gz"

#: Far-future expiry for the seed session. The expiry sweep
#: (`SessionManager.sweep_expired`) already filters by ``kind != "seed"``,
#: so this is belt-and-braces: even if the kind filter ever regresses, a
#: 975-year clock skew is required to garbage-collect the seed by accident.
SEED_FAR_FUTURE: datetime = datetime(2999, 1, 1, tzinfo=timezone.utc)

#: Starter prompts surfaced as chips in the chat composer. Requirement 7.8
#: asks for 3–4; we ship four so the UI can render a 2x2 grid. The wording
#: is tuned to the seed's actual themes (uncertainty, work, change).
SUGGESTED_QUESTIONS: tuple[str, ...] = (
    "What patterns do you see in how I handle uncertainty?",
    "How has my relationship with my work evolved?",
    "What recurring themes show up across my reflections?",
    "What does my history say about how I face big decisions?",
)


# ---------------------------------------------------------------------------
# Stub Groq client (offline fallback)
# ---------------------------------------------------------------------------


class StubGroqClient:
    """Offline-friendly stand-in used when ``GROQ_API_KEY`` is unset.

    Returns the exact payload the enricher's parse-failure branch would
    apply, so the seed builds with a plausible (if unimaginative) emotional
    signature even without a Groq key. Producing it from a deliberate stub
    rather than the enricher's fallback path keeps the code path linear
    during seed bootstrap and makes the substitution obvious in logs.
    """

    async def chat_json(
        self,
        *,
        system: str,
        user: str,
        model: str | None = None,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        return {
            "primary_tone": "reflective",
            "intensity": 0.5,
            "themes": ["growth"],
        }


# ---------------------------------------------------------------------------
# Synthetic-asset → MemoryChunk helpers
# ---------------------------------------------------------------------------


def _to_utc(dt: datetime) -> datetime:
    """Normalize a parsed datetime to tz-aware UTC."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _journal_chunk(entry: dict[str, Any]) -> MemoryChunk:
    """Build a one-message :class:`MemoryChunk` from a journal entry.

    The journal pipeline does not run through the WhatsApp parser or the
    chunker — there is one entry, so there is one chunk. Time span is
    collapsed to the entry's timestamp.
    """
    ts = _to_utc(datetime.fromisoformat(entry["date"]))
    text = entry["text"]
    msg = Message(sender="Self", timestamp=ts, content=text)
    return MemoryChunk(
        chunk_id=uuid4(),
        session_id=SEED_SESSION_ID,
        source=f"journal:{ts.date().isoformat()}",
        text=text,
        messages=[msg],
        start_time=ts,
        end_time=ts,
        boundary_reason=BoundaryReason.end_of_stream,
    )


def _voice_chunk(entry: dict[str, Any]) -> MemoryChunk:
    """Build a one-message chunk from a voice-note transcript."""
    ts = _to_utc(datetime.fromisoformat(entry["date"]))
    text = entry["text"]
    msg = Message(sender="Self (voice note)", timestamp=ts, content=text)
    return MemoryChunk(
        chunk_id=uuid4(),
        session_id=SEED_SESSION_ID,
        source=f"voice:{ts.date().isoformat()}",
        text=text,
        messages=[msg],
        start_time=ts,
        end_time=ts,
        boundary_reason=BoundaryReason.end_of_stream,
    )


# ---------------------------------------------------------------------------
# Cache I/O
# ---------------------------------------------------------------------------


def _serialize_chunks(chunks: list[MemoryChunk]) -> bytes:
    """Encode chunks for the gzipped on-disk cache.

    ``model_dump(mode="json")`` produces ISO-8601 strings for datetimes and
    plain strings for UUIDs, so the cache is portable across Python
    versions and trivially diff-able if ever inspected by hand.
    """
    payload = json.dumps(
        [c.model_dump(mode="json") for c in chunks],
        ensure_ascii=False,
    )
    return gzip.compress(payload.encode("utf-8"))


def _deserialize_chunks(blob: bytes) -> list[MemoryChunk]:
    """Inverse of :func:`_serialize_chunks`."""
    raw = json.loads(gzip.decompress(blob).decode("utf-8"))
    return [MemoryChunk.model_validate(item) for item in raw]


# ---------------------------------------------------------------------------
# Pipeline stages
# ---------------------------------------------------------------------------


async def _build_chunks(
    *,
    parser: WhatsAppParser,
    chunker: TemporalChunker,
    enricher: EmotionalEnricher,
    seed_dir: Path,
) -> list[MemoryChunk]:
    """Run the full pipeline from raw seed assets through enrichment.

    Each asset is wired into the same ``EmotionalEnricher`` so the
    journal and voice chunks land in the same emotional vocabulary as the
    WhatsApp chunks (even though they bypass the parser/chunker stages).
    """
    chunks: list[MemoryChunk] = []

    whatsapp_path = seed_dir / "whatsapp_sample.txt"
    if whatsapp_path.exists():
        raw = whatsapp_path.read_bytes()
        messages = parser.parse(raw)
        chat_chunks = chunker.chunk(
            messages,
            session_id=SEED_SESSION_ID,
            source=f"whatsapp:{whatsapp_path.name}",
        )
        if chat_chunks:
            chat_chunks = await enricher.enrich_many(chat_chunks)
        chunks.extend(chat_chunks)
    else:  # pragma: no cover - guard for misconfigured deployments
        logger.warning("Seed: missing %s; skipping WhatsApp stage", whatsapp_path)

    journal_path = seed_dir / "journal_entries.json"
    if journal_path.exists():
        entries = json.loads(journal_path.read_text(encoding="utf-8"))
        journal_chunks = [_journal_chunk(e) for e in entries]
        if journal_chunks:
            journal_chunks = await enricher.enrich_many(journal_chunks)
        chunks.extend(journal_chunks)
    else:  # pragma: no cover
        logger.warning("Seed: missing %s; skipping journal stage", journal_path)

    voice_path = seed_dir / "voice_note.json"
    if voice_path.exists():
        entry = json.loads(voice_path.read_text(encoding="utf-8"))
        voice = _voice_chunk(entry)
        voice = (await enricher.enrich_many([voice]))[0]
        chunks.append(voice)
    else:  # pragma: no cover
        logger.warning("Seed: missing %s; skipping voice-note stage", voice_path)

    return chunks


def _persist_seed_session(
    chunks: list[MemoryChunk],
    *,
    embedder: Embedder,
    vector_store: VectorStore,
    metadata_store: MetadataStore,
) -> StoredSession:
    """Embed + upsert chunks for the seed session and record the row.

    Both stores upsert by UUID, so re-running this with the same chunk
    ids is a true no-op as far as the user-visible state is concerned.
    """
    sources = sorted({c.source for c in chunks})

    if chunks:
        embeddings = embedder.embed_batch([c.text for c in chunks])
        if len(embeddings) != len(chunks):
            raise RuntimeError(
                f"Embedder returned {len(embeddings)} vectors for "
                f"{len(chunks)} seed chunks"
            )
        for chunk, vec in zip(chunks, embeddings):
            vector_store.upsert_chunk(chunk, vec)
            metadata_store.upsert_chunk(chunk)

    return metadata_store.upsert_session(
        session_id=SEED_SESSION_ID,
        created_at=datetime.now(timezone.utc),
        expires_at=SEED_FAR_FUTURE,
        kind="seed",
        sources=sources,
    )


# ---------------------------------------------------------------------------
# Public surface
# ---------------------------------------------------------------------------


def _resolve_groq_client(explicit: GroqJsonClient | None) -> GroqJsonClient:
    """Pick a Groq client for the seed run.

    Priority order:

    1. An explicitly-passed client (tests use this to inject a fake).
    2. A real :class:`~app.infrastructure.groq_client.GroqClient` if
       ``GROQ_API_KEY`` is configured.
    3. :class:`StubGroqClient` (deterministic offline stub).
    """
    if explicit is not None:
        return explicit
    settings = get_settings()
    if settings.groq_api_key.strip():
        # Local import keeps `groq` an optional runtime dep when the stub
        # path suffices (e.g. CI seed).
        from app.infrastructure.groq_client import GroqClient

        return GroqClient()
    logger.warning(
        "Seed: GROQ_API_KEY not set and no cache present; "
        "using stub enricher (reflective / 0.5 / [growth])."
    )
    return StubGroqClient()


async def build_seed_session(
    *,
    embedder: Embedder,
    vector_store: VectorStore,
    metadata_store: MetadataStore,
    groq_client: GroqJsonClient | None = None,
    seed_dir: Path | None = None,
    cache_path: Path | None = None,
    use_cache: bool = True,
) -> StoredSession:
    """Build (or refresh) the seed session, idempotently.

    Parameters
    ----------
    embedder, vector_store, metadata_store:
        Concrete services. The seed loader does not own their lifecycle —
        callers (the script, the tests) are responsible for opening and
        closing them.
    groq_client:
        Optional override for the enricher's LLM client. Tests inject a
        ``FakeGroqClient`` here; production callers leave it as ``None``
        and rely on the env var probe in :func:`_resolve_groq_client`.
    seed_dir, cache_path:
        Path overrides for the bundled assets and the on-disk cache.
        Defaults point at :data:`SEED_DIR` / :data:`SEED_CACHE_PATH`.
    use_cache:
        When ``True`` (the default) the cache is consulted on read and
        written on miss. Tests that want to exercise the full LLM path
        pass ``False``.

    Returns
    -------
    StoredSession
        The persisted seed session row, with ``kind="seed"`` and the
        far-future expiry.
    """
    sd = seed_dir or SEED_DIR
    cp = cache_path or SEED_CACHE_PATH

    chunks: list[MemoryChunk]
    if use_cache and cp.exists():
        logger.info("Seed: loading enriched chunks from cache at %s", cp)
        chunks = _deserialize_chunks(cp.read_bytes())
        # Force the cached chunks onto the canonical seed session id —
        # protects against stale caches written before the seed id was
        # finalized during early dev iterations.
        chunks = [c.model_copy(update={"session_id": SEED_SESSION_ID}) for c in chunks]
    else:
        client = _resolve_groq_client(groq_client)
        parser = WhatsAppParser()
        chunker = TemporalChunker()
        enricher = EmotionalEnricher(client)
        chunks = await _build_chunks(
            parser=parser,
            chunker=chunker,
            enricher=enricher,
            seed_dir=sd,
        )
        if use_cache:
            cp.parent.mkdir(parents=True, exist_ok=True)
            cp.write_bytes(_serialize_chunks(chunks))
            logger.info("Seed: wrote enriched cache to %s", cp)

    return _persist_seed_session(
        chunks,
        embedder=embedder,
        vector_store=vector_store,
        metadata_store=metadata_store,
    )


def clone_seed_into_session(
    target_session_id: UUID,
    seed_chunks: list[MemoryChunk],
    *,
    embedder: Embedder,
    vector_store: VectorStore,
    metadata_store: MetadataStore,
) -> list[MemoryChunk]:
    """Clone *seed_chunks* under *target_session_id* and persist them.

    Each cloned chunk gets a fresh ``chunk_id`` so it never collides with
    the seed (or with another user session that's also been cloned).
    Embeddings are recomputed from the chunk text — the embedder is
    deterministic for a given input, and re-embedding is cheap on the
    seed's ~30 chunks; this is simpler than scrolling Qdrant for the
    seed's stored vectors and rebinding them to a new id.

    Returns the list of cloned chunks so the route handler can report a
    real ``chunk_count`` to the frontend.
    """
    cloned = [
        chunk.model_copy(
            update={
                "session_id": target_session_id,
                "chunk_id": uuid4(),
            }
        )
        for chunk in seed_chunks
    ]
    if not cloned:
        return cloned

    embeddings = embedder.embed_batch([c.text for c in cloned])
    if len(embeddings) != len(cloned):
        raise RuntimeError(
            f"Embedder returned {len(embeddings)} vectors for "
            f"{len(cloned)} cloned chunks"
        )
    for chunk, vec in zip(cloned, embeddings):
        vector_store.upsert_chunk(chunk, vec)
        metadata_store.upsert_chunk(chunk)
    return cloned


__all__ = [
    "SEED_SESSION_ID",
    "SEED_DIR",
    "SEED_CACHE_PATH",
    "SEED_FAR_FUTURE",
    "SUGGESTED_QUESTIONS",
    "StubGroqClient",
    "build_seed_session",
    "clone_seed_into_session",
]
