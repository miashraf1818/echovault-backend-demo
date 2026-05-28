"""Emotional Enricher.

Issues a single Groq JSON-mode call per `MemoryChunk` to assign:

* ``primary_tone`` — one of :class:`app.domain.enums.EmotionalTone`
* ``intensity`` — float in ``[0, 1]``
* ``themes`` — 1–3 of :class:`app.domain.enums.ThematicTag`

The system prompt mirrors the design's "Emotional Enricher — prompt shape"
section. Fan-out happens via :func:`asyncio.gather` with a semaphore cap of
5 concurrent calls so we stay within Groq's per-key quotas while still
processing a 30-chunk demo set in well under a second of LLM time.

Resilience: any failure to parse the LLM's response — empty body, malformed
JSON, missing keys, out-of-range values, unknown enum members — degrades to
the documented fallback (``reflective`` / ``0.5`` / ``["growth"]``) for that
single chunk rather than aborting the whole upload. Network/SDK errors from
Groq are caught and treated the same way; the design notes this as the
correct trade-off for the demo, where one flaky enrichment call should never
break the visible pipeline.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from app.domain.enums import EmotionalTone, ThematicTag
from app.domain.models import MemoryChunk
from app.errors import ApiError
from app.infrastructure.groq_client import GroqJsonClient

logger = logging.getLogger(__name__)


# Defaults applied when the LLM response can't be parsed/validated. Keep these
# in sync with the design doc's "LLM-specific failure modes" section.
_FALLBACK_TONE: EmotionalTone = EmotionalTone.reflective
_FALLBACK_INTENSITY: float = 0.5
_FALLBACK_THEMES: tuple[ThematicTag, ...] = (ThematicTag.growth,)

# Concurrency cap for batched enrichment. Five is the design value; raising it
# beyond Groq's per-key burst quota produces 429s without speeding things up.
_DEFAULT_CONCURRENCY: int = 5

# Hard cap on the user-message size. The chunker can produce chunks up to 50
# messages, which in pathological cases can exceed Groq's context budget for
# a single short JSON-mode call. Truncating here is preferable to letting the
# SDK reject the request.
_MAX_USER_CHARS: int = 2000


SYSTEM_PROMPT: str = (
    "You analyze a short conversation segment and return JSON with:\n"
    "  primary_tone (one of: reflective, encouraging, anxious, grateful, "
    "uncertain, joyful, grieving, determined),\n"
    "  intensity   (float 0..1),\n"
    "  themes      (1-3 of: career, relationships, growth, loss, creativity, "
    "health, family, identity)\n"
    "Return ONLY a JSON object with exactly those three keys."
)


class EmotionalEnricher:
    """Assigns ``primary_tone``, ``intensity``, and ``themes`` to memory chunks.

    The enricher depends on the small :class:`GroqJsonClient` protocol so tests
    can inject a deterministic ``FakeGroqClient`` without bringing the SDK
    along. A semaphore caps concurrent in-flight Groq calls to avoid bursting
    past quota; downstream callers can lower the cap by passing
    ``concurrency=...`` if they're sharing a key with another workload.
    """

    def __init__(
        self,
        groq: GroqJsonClient,
        *,
        concurrency: int = _DEFAULT_CONCURRENCY,
        model: str | None = None,
    ) -> None:
        if concurrency < 1:
            raise ValueError("concurrency must be >= 1")
        self._groq = groq
        self._semaphore = asyncio.Semaphore(concurrency)
        self._model = model

    async def enrich(self, chunk: MemoryChunk) -> MemoryChunk:
        """Return an enriched copy of *chunk*.

        On any failure — network, SDK, parse, or validation — the chunk is
        returned with the documented fallback emotional metadata. Failures are
        logged at WARNING so operators can see degraded enrichments without
        the request failing.
        """
        user_text = chunk.text[:_MAX_USER_CHARS]
        try:
            async with self._semaphore:
                payload = await self._groq.chat_json(
                    system=SYSTEM_PROMPT,
                    user=user_text,
                    model=self._model,
                )
        except ApiError as e:
            logger.warning(
                "Groq enrichment failed for chunk %s (%s); applying fallback",
                chunk.chunk_id,
                e.code,
            )
            return _apply_fallback(chunk)
        except Exception:  # noqa: BLE001 - any unexpected failure → fallback
            logger.exception(
                "Unexpected enrichment error for chunk %s; applying fallback",
                chunk.chunk_id,
            )
            return _apply_fallback(chunk)

        try:
            tone, intensity, themes = _coerce_payload(payload)
        except ValueError as e:
            logger.warning(
                "Enrichment payload invalid for chunk %s: %s; applying fallback",
                chunk.chunk_id,
                e,
            )
            return _apply_fallback(chunk)

        return chunk.model_copy(
            update={
                "primary_tone": tone,
                "intensity": intensity,
                "themes": themes,
            }
        )

    async def enrich_many(self, chunks: list[MemoryChunk]) -> list[MemoryChunk]:
        """Enrich a batch of chunks concurrently (capped by ``concurrency``).

        Order is preserved: result ``[i]`` corresponds to input ``[i]``. The
        semaphore lives on the enricher instance, so this method can be
        called multiple times in sequence without bursting past the cap.
        """
        if not chunks:
            return []
        return list(await asyncio.gather(*(self.enrich(c) for c in chunks)))


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _coerce_payload(
    payload: dict[str, Any],
) -> tuple[EmotionalTone, float, list[ThematicTag]]:
    """Validate and coerce the LLM response into the three enrichment fields.

    Raises :class:`ValueError` if any field is missing, of the wrong type,
    or contains values outside the allowed enums/range. The caller treats
    that as the trigger for the fallback path.
    """
    raw_tone = payload.get("primary_tone")
    if not isinstance(raw_tone, str):
        raise ValueError("primary_tone missing or not a string")
    try:
        tone = EmotionalTone(raw_tone.strip().lower())
    except ValueError as e:
        raise ValueError(f"primary_tone {raw_tone!r} is not a known tone") from e

    raw_intensity = payload.get("intensity")
    if not isinstance(raw_intensity, (int, float)) or isinstance(raw_intensity, bool):
        raise ValueError("intensity missing or not numeric")
    intensity = float(raw_intensity)
    if not (0.0 <= intensity <= 1.0):
        raise ValueError(f"intensity {intensity!r} outside [0, 1]")

    raw_themes = payload.get("themes")
    if not isinstance(raw_themes, list) or not raw_themes:
        raise ValueError("themes missing or empty")
    themes: list[ThematicTag] = []
    seen: set[ThematicTag] = set()
    for item in raw_themes:
        if not isinstance(item, str):
            continue
        try:
            tag = ThematicTag(item.strip().lower())
        except ValueError:
            continue
        if tag in seen:
            continue
        seen.add(tag)
        themes.append(tag)
        if len(themes) == 3:  # MemoryChunk caps themes at 3
            break
    if not themes:
        raise ValueError("themes contained no recognized tags")
    return tone, intensity, themes


def _apply_fallback(chunk: MemoryChunk) -> MemoryChunk:
    """Return *chunk* with the documented fallback emotional metadata."""
    return chunk.model_copy(
        update={
            "primary_tone": _FALLBACK_TONE,
            "intensity": _FALLBACK_INTENSITY,
            "themes": list(_FALLBACK_THEMES),
        }
    )


__all__ = ["EmotionalEnricher", "SYSTEM_PROMPT"]
