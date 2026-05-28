"""Grounding Validator.

Takes a draft answer from the Reflector plus the retrieval context that
produced it, and returns a :class:`~app.domain.models.ReflectionAnswer`
where every confident factual claim is backed by a :class:`Citation` and
every weakly-grounded claim is preserved with an ``[INFERENCE]`` prefix.

Algorithm (per the design's "Grounding Validator" section and Task 4.4):

1. Split the draft into sentences using a simple punctuation-aware regex
   (no spaCy dependency for the MVP).
2. For each sentence, ask the LLM (JSON mode) which chunk best supports
   the claim and with what confidence in ``[0, 1]``. Expected payload::

       {"chunk_id": "<uuid>" | null, "confidence": 0.85}

3. If ``confidence ≥ 0.7`` AND ``chunk_id`` matches one of the supplied
   context chunks: emit a :class:`Citation` carrying the chunk's source,
   timestamp, and a short excerpt; the sentence flows into the final
   answer unchanged.
4. Otherwise: keep the sentence in the answer with an ``[INFERENCE]``
   prefix so the reader can see it isn't grounded. (We intentionally do
   not drop sentences in the MVP — preserving the model's reasoning, even
   when ungrounded, is more transparent than silent removal.)

Validates Requirements: 7.4, 7.5, 7.6, 11.1, 11.3.
"""

from __future__ import annotations

import logging
import re
from typing import Any
from uuid import UUID

from app.domain.models import Citation, MemoryChunk, ReflectionAnswer
from app.errors import ApiError
from app.infrastructure.groq_client import GroqJsonClient

logger = logging.getLogger(__name__)


# Confidence floor below which a claim is marked ``[INFERENCE]`` rather than
# emitted as a citation. Lifted directly from Requirement 7.4 / Property 10.
CONFIDENCE_FLOOR: float = 0.7

# Maximum chars of chunk text to forward to the validator LLM. Keeps the
# per-sentence prompt small and predictable; the validator only needs enough
# context to judge grounding, not the full transcript.
_CHUNK_TEXT_BUDGET: int = 600

# Length of the excerpt we surface in the Citation badge UI.
_EXCERPT_CHARS: int = 180

# ``[INFERENCE]`` marker prepended to sub-threshold sentences.
_INFERENCE_TAG: str = "[INFERENCE]"

# Pre-compiled splitter for sentence boundaries. Simple but adequate for the
# kinds of drafts Groq produces with our system prompt.
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


VALIDATOR_SYSTEM_PROMPT: str = (
    "You are a grounding validator. Given a single sentence from a larger "
    "answer and a list of available source chunks, decide whether the "
    "sentence is supported by exactly one chunk.\n"
    "Return ONLY a JSON object with these keys:\n"
    '  "chunk_id" — the chunk_id (UUID string) of the single best supporting '
    "chunk, or null if no chunk supports the sentence.\n"
    '  "confidence" — a number in [0, 1] expressing how confident you are '
    "that the chosen chunk supports the sentence.\n"
    "If the sentence is a generic statement, opinion, hedge, refusal, or "
    "framing rather than a factual claim about the user's memories, return "
    "chunk_id=null with low confidence.\n"
    "Never invent chunk_ids. If you are unsure, return null."
)


class GroundingValidator:
    """Validates a draft answer against its retrieval context.

    The validator depends only on the small :class:`GroqJsonClient`
    protocol so tests can inject a deterministic ``FakeGroqClient`` without
    bringing the SDK along.
    """

    def __init__(
        self,
        groq: GroqJsonClient,
        *,
        confidence_floor: float = CONFIDENCE_FLOOR,
        model: str | None = None,
    ) -> None:
        if not (0.0 <= confidence_floor <= 1.0):
            raise ValueError("confidence_floor must be in [0, 1]")
        self._groq = groq
        self._confidence_floor = confidence_floor
        self._model = model

    async def validate(
        self,
        draft: str,
        context_chunks: list[MemoryChunk],
    ) -> ReflectionAnswer:
        """Return a grounded :class:`ReflectionAnswer` for *draft*.

        Empty or whitespace-only drafts short-circuit to an empty answer
        with no citations. This is the right shape for the corner cases
        listed in Task 6.5 (no claims, all-claims-below-threshold).
        """
        sentences = _split_sentences(draft)
        if not sentences:
            return ReflectionAnswer(answer="", citations=[], rejected_claims=[])

        chunk_lookup: dict[UUID, MemoryChunk] = {c.chunk_id: c for c in context_chunks}
        context_blob = _format_context(context_chunks)

        rendered: list[str] = []
        citations: list[Citation] = []
        rejected: list[str] = []
        seen_chunk_ids: set[UUID] = set()

        for sentence in sentences:
            # Strip any pre-existing [INFERENCE] tag so we don't double-mark.
            stripped, was_pre_marked = _strip_inference_tag(sentence)
            chunk_id, confidence = await self._score_sentence(
                stripped, context_blob
            )

            grounded = (
                chunk_id is not None
                and chunk_id in chunk_lookup
                and confidence >= self._confidence_floor
                and not was_pre_marked
            )
            if grounded:
                # mypy: chunk_id is non-None because of the guard above.
                assert chunk_id is not None
                chunk = chunk_lookup[chunk_id]
                if chunk_id not in seen_chunk_ids:
                    citations.append(_build_citation(chunk, confidence))
                    seen_chunk_ids.add(chunk_id)
                rendered.append(stripped)
            else:
                rendered.append(f"{_INFERENCE_TAG} {stripped}")
                rejected.append(stripped)

        return ReflectionAnswer(
            answer=" ".join(rendered),
            citations=citations,
            rejected_claims=rejected,
        )

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #

    async def _score_sentence(
        self,
        sentence: str,
        context_blob: str,
    ) -> tuple[UUID | None, float]:
        """Ask the LLM to score grounding for a single sentence.

        Any failure — network/SDK error, parse error, missing key,
        invalid UUID — degrades to ``(None, 0.0)`` so the sentence falls
        through to the ``[INFERENCE]`` path rather than aborting the
        whole validation.
        """
        user_prompt = (
            f"Sentence:\n{sentence}\n\n"
            f"Available chunks:\n{context_blob}\n\n"
            "Return JSON with keys chunk_id and confidence."
        )
        try:
            payload = await self._groq.chat_json(
                system=VALIDATOR_SYSTEM_PROMPT,
                user=user_prompt,
                model=self._model,
            )
        except ApiError as e:
            logger.warning("Validator Groq call failed (%s); treating as ungrounded", e.code)
            return None, 0.0
        except Exception:  # noqa: BLE001 - any failure → fall back to ungrounded
            logger.exception("Unexpected validator error; treating as ungrounded")
            return None, 0.0

        return _coerce_score_payload(payload)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _split_sentences(draft: str) -> list[str]:
    """Split *draft* into trimmed, non-empty sentences."""
    if not draft or not draft.strip():
        return []
    parts = _SENTENCE_SPLIT_RE.split(draft.strip())
    return [p.strip() for p in parts if p and p.strip()]


def _strip_inference_tag(sentence: str) -> tuple[str, bool]:
    """Remove a leading ``[INFERENCE]`` marker if the LLM already added one.

    Returns the cleaned sentence plus a flag indicating whether the marker
    was present. We treat pre-marked sentences as ungrounded so the LLM's
    self-attribution survives validation untouched.
    """
    s = sentence.lstrip()
    if s.upper().startswith(_INFERENCE_TAG):
        return s[len(_INFERENCE_TAG):].lstrip(), True
    return sentence, False


def _format_context(chunks: list[MemoryChunk]) -> str:
    """Serialize chunks as ``[chunk_id=<uuid>] <text>`` lines for the prompt."""
    if not chunks:
        return "(no chunks available)"
    lines: list[str] = []
    for c in chunks:
        text = c.text.strip().replace("\n", " ")
        if len(text) > _CHUNK_TEXT_BUDGET:
            text = text[:_CHUNK_TEXT_BUDGET].rstrip() + "…"
        lines.append(f"[chunk_id={c.chunk_id}] {text}")
    return "\n".join(lines)


def _build_citation(chunk: MemoryChunk, confidence: float) -> Citation:
    """Build a :class:`Citation` from a chunk and a confidence score."""
    excerpt = chunk.text.strip().replace("\n", " ")
    if len(excerpt) > _EXCERPT_CHARS:
        excerpt = excerpt[:_EXCERPT_CHARS].rstrip() + "…"
    if not excerpt:
        # Citation.excerpt has min_length=1; fall back to a placeholder so
        # the citation still validates rather than dropping a real ground.
        excerpt = "(no excerpt available)"
    return Citation(
        chunk_id=chunk.chunk_id,
        source=chunk.source,
        date=chunk.start_time,
        confidence=max(0.0, min(1.0, float(confidence))),
        excerpt=excerpt,
    )


def _coerce_score_payload(payload: dict[str, Any]) -> tuple[UUID | None, float]:
    """Project a validator LLM response onto ``(chunk_id, confidence)``.

    The function is intentionally lenient: a missing or malformed field
    degrades to ``(None, 0.0)`` rather than raising, because the calling
    site treats that as the "ungrounded" signal.
    """
    raw_id = payload.get("chunk_id")
    chunk_id: UUID | None
    if raw_id is None or raw_id == "":
        chunk_id = None
    elif isinstance(raw_id, str):
        try:
            chunk_id = UUID(raw_id)
        except ValueError:
            chunk_id = None
    else:
        chunk_id = None

    raw_conf = payload.get("confidence")
    if isinstance(raw_conf, bool) or not isinstance(raw_conf, (int, float)):
        confidence = 0.0
    else:
        confidence = float(raw_conf)
        if confidence < 0.0:
            confidence = 0.0
        elif confidence > 1.0:
            confidence = 1.0
    return chunk_id, confidence


__all__ = [
    "CONFIDENCE_FLOOR",
    "GroundingValidator",
    "VALIDATOR_SYSTEM_PROMPT",
]
