"""Embedding service.

Two real implementations sit behind the `Embedder` protocol:

* :class:`BGEEmbedder` — runs `sentence-transformers` BGE-small-en-v1.5
  in-process. Best for local dev and any host that can spare ~250 MB
  of RAM for the model.
* :class:`HFInferenceEmbedder` — calls HuggingFace's hosted Inference
  API. Same model, no torch in our memory. Used in production on free
  hosts (Render's 512 MB tier) where local inference would OOM.

A third :class:`FakeEmbedder` (deterministic SHA-256 hash projection)
exists for tests so unit + integration runs stay fast and offline.

The active provider is chosen by ``settings.embedding_provider``:

* ``local`` (default) → :class:`BGEEmbedder`
* ``huggingface``     → :class:`HFInferenceEmbedder`
                        (requires ``HUGGINGFACE_API_KEY`` to be set)

Module-load is cheap: heavy imports (`sentence_transformers`,
`requests`) happen lazily inside the chosen implementation, so the
``/api/v1/health`` endpoint and unit tests don't pay a download/cold-load
cost just to bind a dependency.

Design ref: ``.kiro/specs/mvp-live-demo/design.md``, Property 6.
"""

from __future__ import annotations

import hashlib
import logging
import math
import struct
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from app.config import get_settings
from app.errors import ApiError

if TYPE_CHECKING:  # pragma: no cover — typing only
    from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

EMBEDDING_DIM = 384

#: HuggingFace's Inference API endpoint. The legacy
#: ``api-inference.huggingface.co`` host was retired in 2024-2025; HF now
#: routes feature-extraction through the new "Inference Providers"
#: gateway at ``router.huggingface.co``. We pin the ``hf-inference``
#: provider explicitly so the call goes to HF's own free-tier hosting
#: rather than being silently dispatched to a paid third-party provider.
_HF_INFERENCE_URL_TEMPLATE = (
    "https://router.huggingface.co/hf-inference/models/{model}/pipeline/feature-extraction"
)

#: Cap on how long a single HF call can hang before we give up. The free
#: tier occasionally cold-starts a model and we'd rather surface a clear
#: error than block the upload pipeline indefinitely.
_HF_TIMEOUT_SECONDS = 30.0


@runtime_checkable
class Embedder(Protocol):
    """Protocol describing the embedder surface.

    Implementations must produce 384-dimensional float vectors.
    """

    def embed(self, text: str) -> list[float]: ...

    def embed_batch(self, texts: list[str]) -> list[list[float]]: ...


# ---------------------------------------------------------------------------
# Local: sentence-transformers in-process
# ---------------------------------------------------------------------------


class BGEEmbedder:
    """Real embedder backed by ``sentence-transformers`` BGE-small-en-v1.5.

    The underlying model is loaded lazily on the first call to ``embed`` /
    ``embed_batch``. The model name comes from ``settings.embed_model`` so
    it can be overridden via the ``EMBED_MODEL`` env var.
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


# ---------------------------------------------------------------------------
# Remote: HuggingFace Inference API (free tier)
# ---------------------------------------------------------------------------


class HFInferenceEmbedder:
    """Embedder that calls HuggingFace's Inference API instead of running
    the model in-process.

    The HF API returns one of two shapes for ``feature-extraction`` calls
    against BGE:

    * a flat ``list[float]`` (single input)
    * a list of ``list[float]`` (batch input), one row per input

    Both are normalized to a unit vector here so the rest of the pipeline
    can treat HF and local outputs identically.

    Network / SDK errors are translated to :class:`ApiError` with code
    ``UPSTREAM_LLM_ERROR`` so the request-layer middleware can surface a
    consistent envelope.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str | None = None,
    ) -> None:
        settings = get_settings()
        key = api_key if api_key is not None else settings.huggingface_api_key
        if not key:
            raise ValueError(
                "HUGGINGFACE_API_KEY is not set. "
                "Either configure the env var or switch EMBEDDING_PROVIDER=local."
            )
        self._api_key = key
        self._model_name = model_name or settings.embed_model
        self._endpoint = _HF_INFERENCE_URL_TEMPLATE.format(model=self._model_name)

    @property
    def model_name(self) -> str:
        return self._model_name

    def embed(self, text: str) -> list[float]:
        if not text:
            # HF returns a 400 on empty strings; emit a deterministic
            # zero-but-unit vector so the chunker's "empty chunk" edge case
            # never makes a network call.
            return _zero_unit_vector(EMBEDDING_DIM)
        result = self._call([text])
        if not result:
            return _zero_unit_vector(EMBEDDING_DIM)
        return _l2_normalize(result[0])

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        result = self._call(texts)
        return [_l2_normalize(vec) for vec in result]

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _call(self, inputs: list[str]) -> list[list[float]]:
        # Local import keeps `requests` out of the module-load path; it's
        # already a transitive dep of `huggingface_hub` which we always pull.
        import requests

        try:
            response = requests.post(
                self._endpoint,
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                },
                json={
                    "inputs": inputs,
                    # Legacy `options.wait_for_model` was retired with the
                    # router migration; the new gateway queues the request
                    # automatically when the model is cold. No options needed.
                },
                timeout=_HF_TIMEOUT_SECONDS,
            )
        except requests.RequestException as exc:
            logger.exception("HF Inference request failed")
            raise ApiError(
                "UPSTREAM_LLM_ERROR",
                "Embedding service unreachable (HuggingFace).",
            ) from exc

        if response.status_code >= 400:
            body_preview = (response.text or "")[:240]
            logger.warning(
                "HF Inference returned %s: %s", response.status_code, body_preview
            )
            raise ApiError(
                "UPSTREAM_LLM_ERROR",
                f"Embedding service error ({response.status_code}).",
            )

        try:
            payload = response.json()
        except ValueError as exc:
            raise ApiError(
                "UPSTREAM_LLM_ERROR",
                "Embedding service returned non-JSON.",
            ) from exc

        # HF returns either a single `list[float]` or a `list[list[float]]`,
        # depending on whether a single string or a list was sent. We always
        # send a list, so we expect the latter — but normalise defensively.
        if not isinstance(payload, list):
            raise ApiError(
                "UPSTREAM_LLM_ERROR",
                "Embedding service returned unexpected shape.",
            )
        if payload and isinstance(payload[0], (int, float)):
            # HF flattened a 1-element batch — re-wrap it.
            payload = [payload]
        return [list(map(float, row)) for row in payload]


# ---------------------------------------------------------------------------
# Test double
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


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
        out[0] = 1.0
        norm = 1.0
    return [x / norm for x in out]


def _l2_normalize(vec: list[float]) -> list[float]:
    """Return a unit-norm copy of *vec*; falls back to a deterministic
    canonical unit vector for the all-zeros input."""
    norm = math.sqrt(sum(x * x for x in vec))
    if norm == 0.0:
        return _zero_unit_vector(len(vec) or EMBEDDING_DIM)
    return [x / norm for x in vec]


def _zero_unit_vector(dim: int) -> list[float]:
    """A deterministic unit vector for empty / zero inputs."""
    out = [0.0] * dim
    if dim:
        out[0] = 1.0
    return out


# ---------------------------------------------------------------------------
# Default factory
# ---------------------------------------------------------------------------


_default_embedder: Embedder | None = None


def _build_default_embedder() -> Embedder:
    """Construct the embedder named by ``settings.embedding_provider``.

    Unknown providers fall back to ``local`` with a warning so a typo in
    the env var doesn't take the demo down. If ``local`` is requested but
    ``sentence-transformers`` isn't installed (the slim production image
    omits it), we fall through to HuggingFace when a key is present, and
    raise a clear configuration error otherwise.
    """
    settings = get_settings()
    provider = (settings.embedding_provider or "local").strip().lower()

    if provider == "huggingface":
        if not settings.huggingface_api_key:
            logger.warning(
                "EMBEDDING_PROVIDER=huggingface but HUGGINGFACE_API_KEY is "
                "empty; falling back to local BGE."
            )
            return _build_local_or_die(settings)
        logger.info(
            "Using HuggingFace Inference API for embeddings (%s)",
            settings.embed_model,
        )
        return HFInferenceEmbedder()

    if provider != "local":
        logger.warning(
            "Unknown EMBEDDING_PROVIDER=%r; falling back to local.", provider
        )
    return _build_local_or_die(settings)


def _build_local_or_die(settings) -> Embedder:
    """Build a local BGE embedder, or raise a clear error if torch is missing.

    The slim production image omits ``sentence-transformers`` to fit in
    Render's 512 MB free tier. A misconfigured deploy that flips
    ``EMBEDDING_PROVIDER`` back to ``local`` would otherwise crash deep
    in the embed call with a confusing ImportError; surfacing the issue
    here gives operators an actionable message.
    """
    try:
        import sentence_transformers  # noqa: F401 - presence check only
    except ImportError as exc:
        if settings.huggingface_api_key:
            logger.warning(
                "sentence-transformers is not installed; auto-switching to "
                "HuggingFace Inference API since HUGGINGFACE_API_KEY is set."
            )
            return HFInferenceEmbedder()
        raise RuntimeError(
            "EMBEDDING_PROVIDER=local but sentence-transformers is not "
            "installed in this image. Either install the [local] extra "
            "(`pip install '.[local]'`) or set EMBEDDING_PROVIDER=huggingface "
            "and supply HUGGINGFACE_API_KEY."
        ) from exc
    return BGEEmbedder()


def get_embedder() -> Embedder:
    """Return a process-cached embedder instance.

    The first call selects an implementation from the active settings
    (``EMBEDDING_PROVIDER`` env var). Subsequent calls return the same
    instance so the heavy local model isn't reloaded between requests.

    Tests that need a different provider should swap the FastAPI
    dependency override for ``get_embedder`` rather than mutating this
    module-level cache.
    """
    global _default_embedder
    if _default_embedder is None:
        _default_embedder = _build_default_embedder()
    return _default_embedder
