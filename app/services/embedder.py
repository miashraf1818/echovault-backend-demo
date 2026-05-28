"""Embedding service.

Wraps the BGE-small-en-v1.5 sentence-transformers model behind a small
`Embedder` protocol so tests can substitute a deterministic `FakeEmbedder`.

The real implementation lazy-loads `sentence_transformers` (and downloads the
model on first use) so module import remains cheap. This matters for two
reasons:

* The `/api/v1/health` endpoint should not pay a ~130 MB model-download cost
  just to report status.
* Unit tests that don't actually need real embeddings must run fast.

Design ref: `.kiro/specs/mvp-live-demo/design.md`, Property 6.
"""

from __future__ import annotations

import hashlib
import math
import struct
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from app.config import get_settings

if TYPE_CHECKING:  # pragma: no cover — typing only
    from sentence_transformers import SentenceTransformer

EMBEDDING_DIM = 384


@runtime_checkable
class Embedder(Protocol):
    """Protocol describing the embedder surface.

    Implementations must produce 384-dimensional float vectors.
    """

    def embed(self, text: str) -> list[float]: ...

    def embed_batch(self, texts: list[str]) -> list[list[float]]: ...


class BGEEmbedder:
    """Real embedder backed by `sentence-transformers` BGE-small-en-v1.5.

    The underlying model is loaded lazily on the first call to `embed` /
    `embed_batch`. The model name comes from `settings.embed_model` by default
    so it can be overridden via the `EMBED_MODEL` env var.
    """

    def __init__(self, model_name: str | None = None) -> None:
        self._model_name = model_name or get_settings().embed_model
        self._model: "SentenceTransformer | None" = None

    @property
    def model_name(self) -> str:
        return self._model_name

    def _ensure_loaded(self) -> "SentenceTransformer":
        if self._model is None:
            # Local import keeps module-load cost (and `/health`) cheap.
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self._model_name)
        return self._model

    def embed(self, text: str) -> list[float]:
        model = self._ensure_loaded()
        vec = model.encode(
            text,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return [float(x) for x in vec.tolist()]

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._ensure_loaded()
        vecs = model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            batch_size=32,
        )
        return [[float(x) for x in v.tolist()] for v in vecs]


class FakeEmbedder:
    """Deterministic 384-dim hash-projection embedder for tests.

    Produces an L2-normalized vector derived from SHA-256 of the input string,
    so identical inputs always yield identical vectors and distinct inputs
    yield distinct vectors with extremely high probability.
    """

    def __init__(self, dim: int = EMBEDDING_DIM) -> None:
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, text: str) -> list[float]:
        return _hash_project(text, self._dim)

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [self.embed(t) for t in texts]


def _hash_project(text: str, dim: int) -> list[float]:
    """Project `text` into a deterministic L2-normalized float vector."""
    out: list[float] = []
    counter = 0
    # Each SHA-256 digest yields 32 bytes → 8 uint32 values → 8 floats in [-1, 1).
    while len(out) < dim:
        digest = hashlib.sha256(f"{counter}:{text}".encode("utf-8")).digest()
        for i in range(0, 32, 4):
            (n,) = struct.unpack(">I", digest[i : i + 4])
            out.append((n / 2**31) - 1.0)
            if len(out) >= dim:
                break
        counter += 1

    norm = math.sqrt(sum(x * x for x in out))
    if norm == 0.0:
        # Astronomically unlikely, but keep the function total.
        out[0] = 1.0
        norm = 1.0
    return [x / norm for x in out]


_default_embedder: Embedder | None = None


def get_embedder() -> Embedder:
    """Return a process-cached default `BGEEmbedder` instance.

    Construction is cheap (the heavy model is not loaded until first `embed`
    call), so this is safe to call from request handlers.
    """
    global _default_embedder
    if _default_embedder is None:
        _default_embedder = BGEEmbedder()
    return _default_embedder
