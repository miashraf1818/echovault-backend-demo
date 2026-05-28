"""Property-based tests for the embedder service.

Implements Property 6 from the `mvp-live-demo` design document:
"For any non-empty input string passed to the `Embedder`, the returned vector
has exactly 384 floating-point components and a finite L2 norm."

The test uses the deterministic `FakeEmbedder` (a 384-dim SHA-256 hash
projection) so it runs fast and offline — no real BGE model is loaded.
"""

from __future__ import annotations

import math

from hypothesis import given, settings
from hypothesis import strategies as st

from app.services.embedder import EMBEDDING_DIM, FakeEmbedder


# Feature: mvp-live-demo, Property 6: Embedding has fixed dimensionality
# Validates: Requirements 5.1
@settings(max_examples=100)
@given(text=st.text(min_size=1))
def test_embedding_has_fixed_dimensionality(text: str) -> None:
    """For any non-empty string, `embed` returns a 384-dim vector with a finite L2 norm."""
    embedder = FakeEmbedder()
    vec = embedder.embed(text)

    assert len(vec) == EMBEDDING_DIM, (
        f"Expected {EMBEDDING_DIM}-dim vector, got {len(vec)} dims for input {text!r}"
    )

    norm_sq = sum(x * x for x in vec)
    norm = math.sqrt(norm_sq)
    assert math.isfinite(norm), f"L2 norm must be finite, got {norm} for input {text!r}"
