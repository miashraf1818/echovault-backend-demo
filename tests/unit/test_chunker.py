"""Property-based tests for the Temporal Emotional Chunker.

These tests exercise three invariants of `app.services.chunker.chunk_messages`
using `hypothesis` to generate diverse `Message[]` inputs:

* **Property 2** — chunker preserves message membership (no drops, dups, or
  reorders);
* **Property 3** — non-final chunks live in `[MIN_CHUNK_SIZE, MAX_CHUNK_SIZE]`,
  with the documented carve-out that the trailing `end_of_stream` chunk may
  be smaller than `MIN_CHUNK_SIZE`;
* **Property 4** — for any pair of consecutive messages with a gap exceeding
  `TIME_GAP_MINUTES`, the chunker places a `time_gap` boundary between them.

Each property uses the shared `messages_strategy` generator, which produces
non-empty `Message` lists with chronologically ordered timestamps. Per-pair
gaps span 0–7200 seconds so each run exercises both sub-threshold and
super-threshold time gaps. Message contents are drawn from a small neutral
token set so the chunker's lexical pre-filter never fires; this keeps
boundaries limited to `time_gap`, `size_limit`, and `end_of_stream`, which is
what these properties care about.

Hypothesis is run with `derandomize=True` so failures reproduce exactly across
CI invocations.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from uuid import uuid4

from hypothesis import given, settings, strategies as st

from app.domain import BoundaryReason, MemoryChunk, Message
from app.services.chunker import (
    MAX_CHUNK_SIZE,
    MIN_CHUNK_SIZE,
    TIME_GAP_MINUTES,
    chunk_messages,
)


# ---------------------------------------------------------------------------
# Shared strategy
# ---------------------------------------------------------------------------

# Neutral content tokens: none of these appear in the chunker's positive or
# negative lexicons, so `_emotional_shift_detected` always returns False.
# That isolates these tests from the (fuzzy) emotional-shift heuristic and
# leaves only the deterministic time/size signals to reason about.
_NEUTRAL_TOKENS: tuple[str, ...] = (
    "foo", "bar", "baz", "qux", "lorem", "ipsum", "alpha", "beta", "gamma",
)
_SENDERS: tuple[str, ...] = ("Asha", "Riya", "Marco")
_BASE_TIME = datetime(2024, 1, 1, 12, 0, 0, tzinfo=timezone.utc)


@st.composite
def messages_strategy(
    draw: st.DrawFn,
    *,
    min_size: int = 1,
    max_size: int = 60,
) -> list[Message]:
    """Generate non-empty `Message[]` with chronologically ordered timestamps.

    Per-pair gaps are drawn uniformly from 0–7200 seconds (0 .. 2h) so each
    test pulls a healthy mix of within-window (≤30 min) and across-window
    (>30 min) transitions. Sender names and content tokens are sampled from
    small fixed alphabets to keep the input space tractable for shrinking.
    """
    n = draw(st.integers(min_value=min_size, max_value=max_size))

    # Build chronologically ordered timestamps via cumulative gaps.
    pair_count = max(n - 1, 0)
    gap_seconds = draw(
        st.lists(
            st.integers(min_value=0, max_value=7200),
            min_size=pair_count,
            max_size=pair_count,
        )
    )
    timestamps: list[datetime] = [_BASE_TIME]
    for g in gap_seconds:
        timestamps.append(timestamps[-1] + timedelta(seconds=g))

    senders = draw(
        st.lists(st.sampled_from(_SENDERS), min_size=n, max_size=n)
    )
    contents = draw(
        st.lists(
            st.lists(
                st.sampled_from(_NEUTRAL_TOKENS), min_size=1, max_size=8
            ).map(" ".join),
            min_size=n,
            max_size=n,
        )
    )

    return [
        Message(sender=s, content=c, timestamp=t)
        for s, c, t in zip(senders, contents, timestamps)
    ]


# ---------------------------------------------------------------------------
# Property 2: Chunker preserves message membership
# ---------------------------------------------------------------------------

# Feature: mvp-live-demo, Property 2: Chunker preserves message membership
@given(messages=messages_strategy())
@settings(max_examples=100, derandomize=True)
def test_chunker_preserves_message_membership(messages: list[Message]) -> None:
    """Validates: Requirements 3.1, 3.2.

    The union of `messages` across all returned `MemoryChunk[]` must equal
    the input list, preserving order. No message is dropped, duplicated, or
    reordered.
    """
    chunks = chunk_messages(messages, session_id=uuid4(), source="test:property-2")

    flattened: list[Message] = [m for chunk in chunks for m in chunk.messages]
    assert flattened == messages, (
        "Concatenated chunk messages must equal the input message list "
        "(no drops, no duplicates, no reordering)."
    )


# ---------------------------------------------------------------------------
# Property 3: Chunker respects size bounds
# ---------------------------------------------------------------------------

# Feature: mvp-live-demo, Property 3: Chunker respects size bounds
@given(messages=messages_strategy(min_size=MIN_CHUNK_SIZE, max_size=120))
@settings(max_examples=100, derandomize=True)
def test_chunker_respects_size_bounds(messages: list[Message]) -> None:
    """Validates: Requirements 3.2.

    For inputs of length ≥ `MIN_CHUNK_SIZE`, every returned `MemoryChunk`
    contains between `MIN_CHUNK_SIZE` (3) and `MAX_CHUNK_SIZE` (50) messages,
    with the documented carve-out that the trailing `end_of_stream` chunk
    may be smaller than `MIN_CHUNK_SIZE`.
    """
    chunks = chunk_messages(messages, session_id=uuid4(), source="test:property-3")

    assert chunks, "Non-empty input must yield at least one chunk."

    # All non-final chunks must satisfy the full [MIN, MAX] bound.
    for chunk in chunks[:-1]:
        size = len(chunk.messages)
        assert MIN_CHUNK_SIZE <= size <= MAX_CHUNK_SIZE, (
            f"Non-final chunk has {size} messages, outside "
            f"[{MIN_CHUNK_SIZE}, {MAX_CHUNK_SIZE}] (boundary_reason="
            f"{chunk.boundary_reason})."
        )

    # The trailing chunk is `end_of_stream` and may be smaller than MIN, but
    # it must still respect the upper bound and be non-empty.
    trailing = chunks[-1]
    trailing_size = len(trailing.messages)
    assert 1 <= trailing_size <= MAX_CHUNK_SIZE, (
        f"Trailing chunk has {trailing_size} messages, outside [1, "
        f"{MAX_CHUNK_SIZE}]."
    )
    if trailing_size < MIN_CHUNK_SIZE:
        # The carve-out only applies when the trailing chunk is the
        # end-of-stream chunk; any other reason at this size would be a bug.
        assert trailing.boundary_reason == BoundaryReason.end_of_stream, (
            f"Trailing chunk smaller than MIN_CHUNK_SIZE must be tagged "
            f"end_of_stream; got {trailing.boundary_reason}."
        )


# ---------------------------------------------------------------------------
# Property 4: Time-gap boundaries are correctly detected
# ---------------------------------------------------------------------------

# Feature: mvp-live-demo, Property 4: Time-gap boundaries are correctly detected
@given(messages=messages_strategy(min_size=2, max_size=60))
@settings(max_examples=100, derandomize=True)
def test_chunker_detects_time_gap_boundaries(messages: list[Message]) -> None:
    """Validates: Requirements 3.1, 3.5.

    For any pair of consecutive messages whose timestamp gap exceeds
    `TIME_GAP_MINUTES` (30), one of the following must hold:

    * a non-terminal chunk boundary exists between them and the chunk ending
      at the earlier message carries ``boundary_reason=time_gap``; OR
    * the boundary was intentionally suppressed by the chunker's
      ``MIN_CHUNK_SIZE`` gate — i.e. when the chunker processed the pair,
      the in-progress chunk (from the start of the chunk containing message
      ``i`` up to and including ``i``) had fewer than ``MIN_CHUNK_SIZE``
      messages and therefore was not eligible to be closed.

    This mirrors the trailing-chunk carve-out applied to Property 3: the
    ``MIN_CHUNK_SIZE`` gate can override an otherwise-valid boundary signal,
    and the test must accept that suppression when (and only when) it is
    justified by the gate.
    """
    chunks: list[MemoryChunk] = chunk_messages(
        messages, session_id=uuid4(), source="test:property-4"
    )

    # Map each input message index to (chunk index, position within chunk).
    # The position lets us reconstruct the size of the in-progress chunk at
    # the moment the chunker considered the boundary signal at message `i`:
    # that size is `position + 1` (messages from the start of the chunk
    # through `i`, inclusive).
    index_to_chunk_pos: dict[int, tuple[int, int]] = {}
    flat_idx = 0
    for ci, chunk in enumerate(chunks):
        for pos in range(len(chunk.messages)):
            index_to_chunk_pos[flat_idx] = (ci, pos)
            flat_idx += 1

    threshold = timedelta(minutes=TIME_GAP_MINUTES)
    last_chunk_idx = len(chunks) - 1

    for i in range(len(messages) - 1):
        gap = messages[i + 1].timestamp - messages[i].timestamp
        if gap <= threshold:
            continue

        ci, pos = index_to_chunk_pos[i]
        chunk_containing_i = chunks[ci]
        is_last_of_chunk = pos == len(chunk_containing_i.messages) - 1
        is_trailing_chunk = ci == last_chunk_idx
        in_progress_size_at_i = pos + 1

        if is_last_of_chunk and not is_trailing_chunk:
            # Boundary was honored: message i closed a non-trailing chunk,
            # which therefore must be tagged time_gap.
            assert (
                chunk_containing_i.boundary_reason == BoundaryReason.time_gap
            ), (
                f"Boundary after message index {i} (gap={gap} > {threshold}) "
                f"has boundary_reason={chunk_containing_i.boundary_reason}; "
                "expected time_gap."
            )
        else:
            # Boundary was suppressed: message i is mid-chunk (or, defensively,
            # in the trailing chunk). The only valid reason for suppression is
            # the MIN_CHUNK_SIZE gate, which fires when the in-progress chunk
            # from its start through i has fewer than MIN_CHUNK_SIZE messages.
            assert in_progress_size_at_i < MIN_CHUNK_SIZE, (
                f"Boundary after message index {i} (gap={gap} > {threshold}) "
                "was suppressed, but the in-progress chunk had "
                f"{in_progress_size_at_i} messages "
                f"(>= MIN_CHUNK_SIZE={MIN_CHUNK_SIZE}); suppression is only "
                "valid when the MIN_CHUNK_SIZE gate justifies it."
            )
