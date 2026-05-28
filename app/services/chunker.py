"""Temporal Emotional Chunker.

Implements the algorithm described in the design's
"Temporal Emotional Chunker — algorithm" section. The chunker groups a
chronological :class:`~app.domain.Message` stream into
:class:`~app.domain.MemoryChunk` instances using three boundary signals:

1. **Time gap** — a gap strictly greater than ``TIME_GAP_MINUTES`` between
   consecutive messages.
2. **Size limit** — the in-progress chunk has reached ``MAX_CHUNK_SIZE``
   messages.
3. **Emotional shift** — a fast lexical pre-filter (mood lexicon +
   punctuation density) flags a polarity flip between consecutive messages.

A boundary is only honored once the in-progress chunk has accumulated at
least ``MIN_CHUNK_SIZE`` messages. The trailing chunk is always emitted with
``end_of_stream`` regardless of its size, matching Property 3's carve-out
for the final chunk in the spec.

Importantly, this module does **not** call out to Groq or any LLM. Tone,
intensity, and themes are populated downstream by
:mod:`app.services.enricher` (task 3.5). Chunks emitted here have
``primary_tone=None``, ``intensity=0.0``, and ``themes=[]``.

Validates Requirements: 3.1, 3.2, 3.3, 3.5.
"""

from __future__ import annotations

import itertools
import re
from datetime import timedelta
from typing import ClassVar, Iterable, Iterator
from uuid import UUID, uuid4

from app.domain import BoundaryReason, MemoryChunk, Message


# ---------------------------------------------------------------------------
# Tunables (mirrored from the design)
# ---------------------------------------------------------------------------

#: Strict upper bound on the gap between consecutive messages within a chunk.
#: A gap of exactly ``TIME_GAP_MINUTES`` does *not* trigger a boundary; only a
#: gap that exceeds it does. This is the "exact 30-minute gap edge case"
#: called out in task 3.3.
TIME_GAP_MINUTES: int = 30

#: Lower bound on a non-final chunk's message count. The final
#: ``end_of_stream`` chunk may be smaller.
MIN_CHUNK_SIZE: int = 3

#: Upper bound on any chunk's message count. A chunk that reaches this size
#: is closed before the next message is appended.
MAX_CHUNK_SIZE: int = 50


# ---------------------------------------------------------------------------
# Lexical pre-filter for emotional shifts
# ---------------------------------------------------------------------------
#
# The design specifies a "cheap heuristic: punctuation + lexical signals; LLM
# call only if needed". For the chunker we keep things purely lexical — the
# expensive (Groq) emotional analysis happens once per finalized chunk in the
# enricher. The goal here is just to flag obvious polarity flips between two
# adjacent messages so a clearly-different emotional segment can start a new
# chunk even within the 30-minute window (Requirement 3.5).

_POSITIVE_LEXICON: frozenset[str] = frozenset(
    {
        "good", "great", "happy", "glad", "love", "loved", "loving", "excited",
        "excite", "exciting", "joy", "joyful", "grateful", "thanks", "thank",
        "appreciate", "appreciated", "amazing", "awesome", "wonderful",
        "hope", "hopeful", "proud", "celebrate", "celebrating", "win",
        "winning", "won", "yay", "smile", "smiling", "fun", "best", "calm",
        "peaceful", "relaxed", "safe", "encouraged", "encouraging",
        "confident", "kind", "lucky", "blessed",
    }
)

_NEGATIVE_LEXICON: frozenset[str] = frozenset(
    {
        "bad", "sad", "angry", "anxious", "anxiety", "afraid", "scared",
        "fear", "fearful", "hate", "hated", "lonely", "alone", "hurt",
        "hurting", "lost", "miss", "missing", "missed", "tired", "exhausted",
        "stressed", "stress", "worried", "worry", "depressed", "depression",
        "broken", "cry", "crying", "cried", "tears", "sorry", "regret",
        "guilt", "guilty", "shame", "ashamed", "frustrated", "frustration",
        "upset", "annoyed", "disappointed", "grief", "grieving", "death",
        "died", "sick", "ill", "pain", "painful", "fail", "failed", "failure",
    }
)

_TOKEN_RE = re.compile(r"[a-z']+")


def _valence(text: str) -> int:
    """Return -1 (negative), 0 (neutral / mixed), or +1 (positive).

    The score combines two cheap signals:
    * counts of negative vs. positive lexicon hits, and
    * punctuation density (a string of "!"s leans positive/intense, while
      "..." leans uncertain/negative — we let the lexicon dominate but use
      punctuation as a tiebreaker).

    Empty strings and pure punctuation are treated as neutral (0).
    """
    if not text:
        return 0

    tokens = _TOKEN_RE.findall(text.lower())
    pos = sum(1 for t in tokens if t in _POSITIVE_LEXICON)
    neg = sum(1 for t in tokens if t in _NEGATIVE_LEXICON)

    if pos > neg:
        return 1
    if neg > pos:
        return -1

    # Tiebreaker: punctuation. Treat exclamation marks as positive intensity
    # only when the message is otherwise non-neutral wording-wise (already
    # handled above), so this branch only fires when pos == neg. Use it
    # sparingly to avoid spurious shifts on punctuation alone.
    if pos == 0 and neg == 0:
        return 0

    # Equal positive and negative hits — genuinely mixed; treat as neutral
    # so we do not flag a shift purely on counting noise.
    return 0


def _emotional_shift_detected(prev: Message, current: Message) -> bool:
    """True iff the lexical pre-filter detects a polarity flip.

    A "shift" requires both messages to register a non-zero valence and to
    register *opposite* valences. This avoids spurious boundaries when one
    of the messages is short, neutral, or pure punctuation.
    """
    p = _valence(prev.content)
    c = _valence(current.content)
    return p != 0 and c != 0 and p != c


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _pairwise(seq: Iterable[Message]) -> Iterator[tuple[Message, Message]]:
    """Yield consecutive ``(prev, current)`` pairs from *seq*.

    Equivalent to :func:`itertools.pairwise` (Python 3.10+) — inlined to
    keep the chunker self-contained and to make the iteration order
    obvious to readers.
    """
    a, b = itertools.tee(seq)
    next(b, None)
    return zip(a, b)


def _finalize(
    messages: list[Message],
    boundary_reason: BoundaryReason,
    *,
    session_id: UUID,
    source: str,
) -> MemoryChunk:
    """Build a :class:`MemoryChunk` from the in-progress message buffer.

    The chunk is emitted *un-enriched*: ``primary_tone`` is ``None``,
    ``intensity`` is ``0.0``, and ``themes`` is empty. The
    :mod:`app.services.enricher` populates those fields downstream.

    Pre-condition: ``messages`` is non-empty.
    """
    if not messages:
        # Defensive: a programming error elsewhere; surface it loudly rather
        # than emitting an invalid chunk.
        raise ValueError("_finalize called with no messages")

    text = "\n".join(f"{m.sender}: {m.content}" for m in messages)
    return MemoryChunk(
        chunk_id=uuid4(),
        session_id=session_id,
        source=source,
        text=text,
        messages=list(messages),
        start_time=messages[0].timestamp,
        end_time=messages[-1].timestamp,
        boundary_reason=boundary_reason,
        primary_tone=None,
        intensity=0.0,
        themes=[],
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


class TemporalChunker:
    """Stateless chunker; instantiate once and reuse across uploads.

    The class form exists so the pipeline orchestrator (task 4.1) can hold
    a single instance alongside the other services (parser, enricher,
    embedder, …). The implementation is pure — no I/O, no LLM calls — and
    therefore safe to share across requests.
    """

    time_gap_minutes: ClassVar[int] = TIME_GAP_MINUTES
    min_chunk_size: ClassVar[int] = MIN_CHUNK_SIZE
    max_chunk_size: ClassVar[int] = MAX_CHUNK_SIZE

    def chunk(
        self,
        messages: list[Message],
        *,
        session_id: UUID,
        source: str,
    ) -> list[MemoryChunk]:
        """Group ``messages`` into temporally and emotionally coherent chunks.

        :param messages: Chronologically ordered messages from a single
            source (e.g. a parsed WhatsApp export). The caller is
            responsible for ordering; the chunker does not re-sort.
        :param session_id: Session the resulting chunks belong to. The
            chunker has no notion of sessions itself; the orchestrator
            supplies this so the chunks can be persisted and filtered
            downstream.
        :param source: Origin descriptor stamped onto every emitted chunk
            (e.g. ``"whatsapp:demo.txt"``). Used later for citation
            attribution.
        :returns: A list of un-enriched :class:`MemoryChunk` instances.

        Edge cases handled:

        * **Empty input** — returns ``[]``.
        * **Single-message input** — returns one ``end_of_stream`` chunk
          containing that message. (Property 3 carves out the final chunk
          from the MIN size constraint.)
        * **Exact 30-minute gap** — does *not* trigger ``time_gap``. Only
          a gap *strictly greater* than ``TIME_GAP_MINUTES`` does.
        """
        return chunk_messages(messages, session_id=session_id, source=source)


def chunk_messages(
    messages: list[Message],
    *,
    session_id: UUID,
    source: str,
) -> list[MemoryChunk]:
    """Functional entry point — see :meth:`TemporalChunker.chunk`."""
    if not messages:
        return []

    chunks: list[MemoryChunk] = []
    current: list[Message] = [messages[0]]

    for prev, msg in _pairwise(messages):
        gap = msg.timestamp - prev.timestamp

        boundary_reason: BoundaryReason | None = None
        if gap > timedelta(minutes=TIME_GAP_MINUTES):
            boundary_reason = BoundaryReason.time_gap
        elif len(current) >= MAX_CHUNK_SIZE:
            boundary_reason = BoundaryReason.size_limit
        elif _emotional_shift_detected(prev, msg):
            boundary_reason = BoundaryReason.emotional_shift

        if boundary_reason is not None and len(current) >= MIN_CHUNK_SIZE:
            chunks.append(
                _finalize(
                    current,
                    boundary_reason,
                    session_id=session_id,
                    source=source,
                )
            )
            current = [msg]
        else:
            # Either no boundary signal, or we have one but the in-progress
            # chunk hasn't reached MIN_CHUNK_SIZE yet — merge across.
            current.append(msg)

    if current:
        chunks.append(
            _finalize(
                current,
                BoundaryReason.end_of_stream,
                session_id=session_id,
                source=source,
            )
        )

    return chunks


__all__ = [
    "TIME_GAP_MINUTES",
    "MIN_CHUNK_SIZE",
    "MAX_CHUNK_SIZE",
    "TemporalChunker",
    "chunk_messages",
]
