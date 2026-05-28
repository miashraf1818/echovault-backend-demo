"""Unit tests for the embedder service.

These tests focus on the deterministic `FakeEmbedder` surface and the
lazy-loading contract of `BGEEmbedder`. They intentionally avoid loading the
real `sentence-transformers` model so the suite stays fast and offline-safe.

Property-based tests for embedding dimensionality (Property 6) live in a
separate task (3.8) and are not implemented here.
"""

from __future__ import annotations

import math
import sys
from unittest.mock import MagicMock

import pytest

from app.services.embedder import (
    EMBEDDING_DIM,
    BGEEmbedder,
    Embedder,
    FakeEmbedder,
    get_embedder,
)


# ---------------------------------------------------------------------------
# FakeEmbedder
# ---------------------------------------------------------------------------


def test_fake_embedder_returns_384_dim_vector() -> None:
    fake = FakeEmbedder()
    vec = fake.embed("hello world")
    assert len(vec) == EMBEDDING_DIM
    assert all(isinstance(x, float) for x in vec)


def test_fake_embedder_is_deterministic() -> None:
    fake = FakeEmbedder()
    assert fake.embed("hello") == fake.embed("hello")
    assert fake.embed("hello") != fake.embed("world")


def test_fake_embedder_produces_unit_vector() -> None:
    fake = FakeEmbedder()
    vec = fake.embed("EchoVault AI")
    norm = math.sqrt(sum(x * x for x in vec))
    assert math.isclose(norm, 1.0, rel_tol=1e-9, abs_tol=1e-9)


def test_fake_embedder_handles_empty_string() -> None:
    fake = FakeEmbedder()
    vec = fake.embed("")
    assert len(vec) == EMBEDDING_DIM
    norm = math.sqrt(sum(x * x for x in vec))
    assert math.isclose(norm, 1.0, rel_tol=1e-9, abs_tol=1e-9)


def test_fake_embedder_batch_matches_individual_calls() -> None:
    fake = FakeEmbedder()
    texts = ["alpha", "beta", "gamma"]
    batch = fake.embed_batch(texts)
    assert len(batch) == 3
    assert all(len(v) == EMBEDDING_DIM for v in batch)
    assert batch == [fake.embed(t) for t in texts]


def test_fake_embedder_batch_empty_input() -> None:
    assert FakeEmbedder().embed_batch([]) == []


def test_fake_embedder_satisfies_protocol() -> None:
    fake: Embedder = FakeEmbedder()
    assert isinstance(fake, Embedder)


# ---------------------------------------------------------------------------
# BGEEmbedder
# ---------------------------------------------------------------------------


def test_bge_embedder_does_not_load_model_on_construction() -> None:
    """Creating a `BGEEmbedder` must not trigger the model download/load."""
    # If construction loaded the model, `_model` would be populated.
    embedder = BGEEmbedder(model_name="BAAI/bge-small-en-v1.5")
    assert embedder._model is None
    assert embedder.model_name == "BAAI/bge-small-en-v1.5"


def test_bge_embedder_uses_settings_default_when_unspecified() -> None:
    embedder = BGEEmbedder()
    # Default from `Settings.embed_model` per `app/config.py`.
    assert embedder.model_name == "BAAI/bge-small-en-v1.5"


def test_bge_embedder_lazy_loads_on_first_call(monkeypatch: pytest.MonkeyPatch) -> None:
    """`embed` must trigger a single model load, and subsequent calls reuse it."""
    fake_model = MagicMock()
    # `encode` returns an object with `.tolist()` returning a 384-length list.
    fake_array = MagicMock()
    fake_array.tolist.return_value = [0.0] * EMBEDDING_DIM
    fake_model.encode.return_value = fake_array

    fake_st_module = MagicMock()
    fake_st_module.SentenceTransformer = MagicMock(return_value=fake_model)
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_st_module)

    embedder = BGEEmbedder(model_name="test-model")
    assert embedder._model is None

    out = embedder.embed("hello")

    assert len(out) == EMBEDDING_DIM
    fake_st_module.SentenceTransformer.assert_called_once_with("test-model")
    fake_model.encode.assert_called_once()

    # Second call must not re-instantiate the model.
    embedder.embed("world")
    fake_st_module.SentenceTransformer.assert_called_once()


def test_bge_embedder_batch_returns_list_of_lists(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_model = MagicMock()

    class _FakeRow(list):  # behaves like a numpy row with `.tolist()`
        def tolist(self) -> list[float]:
            return list(self)

    fake_array = [
        _FakeRow([0.1] * EMBEDDING_DIM),
        _FakeRow([0.2] * EMBEDDING_DIM),
    ]
    fake_model.encode.return_value = fake_array

    fake_st_module = MagicMock()
    fake_st_module.SentenceTransformer = MagicMock(return_value=fake_model)
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_st_module)

    embedder = BGEEmbedder(model_name="test-model")
    out = embedder.embed_batch(["a", "b"])

    assert len(out) == 2
    assert all(len(v) == EMBEDDING_DIM for v in out)
    assert all(isinstance(x, float) for v in out for x in v)


def test_bge_embedder_batch_short_circuits_on_empty_input() -> None:
    """Empty batches must not trigger model loading."""
    embedder = BGEEmbedder(model_name="should-not-load")
    assert embedder.embed_batch([]) == []
    assert embedder._model is None


# ---------------------------------------------------------------------------
# Module-level helper
# ---------------------------------------------------------------------------


def test_get_embedder_returns_singleton() -> None:
    a = get_embedder()
    b = get_embedder()
    assert a is b
    assert isinstance(a, BGEEmbedder)
