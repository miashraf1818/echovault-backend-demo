"""Unit tests for `app.services.pipeline.Pipeline`.

The pipeline is exercised end-to-end with real implementations of every
collaborator that doesn't need network access:

* `WhatsAppParser` — pure
* `TemporalChunker` — pure
* `VectorStore` / `MetadataStore` — embedded Qdrant + SQLite, both
  rooted under the test's ``tmp_path``

The two services that *would* require network are stubbed:

* `FakeGroqClient` — implements :class:`GroqJsonClient` and returns
  schema-valid JSON for the enricher.
* `FakeEmbedder` — the deterministic 384-dim hash projection embedder
  shipped alongside the real BGE wrapper.

The synthetic input is small (5 messages spanning ~10 minutes) so the
chunker emits exactly one chunk; that's plenty to exercise every stage.
"""

from __future__ import annotations

from typing import Any
from uuid import uuid4

import pytest

from app.domain.models import UploadResponse
from app.infrastructure.metadata_store import MetadataStore
from app.infrastructure.vector_store import VectorStore
from app.services.chunker import TemporalChunker
from app.services.embedder import FakeEmbedder
from app.services.enricher import EmotionalEnricher
from app.services.parser import WhatsAppParser
from app.services.pipeline import Pipeline


class FakeGroqClient:
    """In-process stand-in for the Groq JSON-mode client.

    Returns the same schema-valid payload for every call, which is enough
    for the enricher to populate every chunk with deterministic emotional
    metadata. Counts calls so the test can assert the enricher actually ran.
    """

    def __init__(self) -> None:
        self.calls = 0

    async def chat_json(
        self,
        *,
        system: str,
        user: str,
        model: str | None = None,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        self.calls += 1
        return {
            "primary_tone": "reflective",
            "intensity": 0.6,
            "themes": ["growth", "career"],
        }


_SAMPLE_EXPORT = (
    "[15/03/2024, 09:42:13] Asha: Morning Riya, hope today goes well\n"
    "[15/03/2024, 09:43:01] Riya: Thanks, I needed to hear that\n"
    "[15/03/2024, 09:45:22] Asha: We've talked about this — you're ready\n"
    "[15/03/2024, 09:48:10] Riya: I keep doubting myself though\n"
    "[15/03/2024, 09:51:44] Asha: That doubt is part of growing\n"
)


@pytest.fixture
def stores(tmp_path):
    vec = VectorStore(path=tmp_path / "qdrant")
    meta = MetadataStore(db_path=tmp_path / "metadata.db")
    yield vec, meta
    vec.close()
    meta.close()


@pytest.mark.asyncio
async def test_pipeline_run_upload_persists_and_returns_envelope(stores) -> None:
    vector_store, metadata_store = stores
    fake_groq = FakeGroqClient()

    pipeline = Pipeline(
        parser=WhatsAppParser(),
        chunker=TemporalChunker(),
        enricher=EmotionalEnricher(fake_groq),
        embedder=FakeEmbedder(),
        vector_store=vector_store,
        metadata_store=metadata_store,
    )

    session_id = uuid4()
    response: UploadResponse = await pipeline.run_upload(
        session_id=session_id,
        raw_bytes=_SAMPLE_EXPORT.encode("utf-8"),
        filename="demo.txt",
    )

    # ---- shape: parsed summary -------------------------------------------
    assert response.parsed.message_count == 5
    # date_range is (earliest, latest) — both timestamps come from the
    # exact lines in the synthetic export above.
    earliest, latest = response.parsed.date_range
    assert earliest < latest
    assert set(response.parsed.participants) == {"Asha", "Riya"}
    # First-seen order should be preserved.
    assert response.parsed.participants[0] == "Asha"

    # ---- shape: chunks ---------------------------------------------------
    assert len(response.chunks) >= 1
    for chunk in response.chunks:
        assert chunk.session_id == session_id
        assert chunk.source == "whatsapp:demo.txt"
        # Enricher populated the emotional metadata.
        assert chunk.primary_tone is not None
        assert 0.0 <= chunk.intensity <= 1.0
        assert len(chunk.themes) >= 1

    # The enricher should have been invoked once per chunk.
    assert fake_groq.calls == len(response.chunks)

    # ---- shape: pipeline timings ----------------------------------------
    timings = response.pipeline
    assert timings.parse_ms > 0
    assert timings.chunk_ms > 0
    assert timings.enrich_ms > 0
    assert timings.embed_ms > 0
    assert timings.store_ms > 0

    # ---- persistence: vector store --------------------------------------
    assert vector_store.count_session(session_id) == len(response.chunks)

    # ---- persistence: metadata store ------------------------------------
    persisted = metadata_store.list_chunks(session_id)
    assert len(persisted) == len(response.chunks)
    persisted_ids = {c.chunk_id for c in persisted}
    response_ids = {c.chunk_id for c in response.chunks}
    assert persisted_ids == response_ids
