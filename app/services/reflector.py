"""Reflection Engine.

Drives the ``/api/v1/chat/reflect`` flow:

1. Embed the user's message.
2. Search the session-scoped vector store for the top-5 most relevant
   :class:`~app.domain.models.MemoryChunk` instances.
3. Hydrate the full chunks (with messages and metadata) from the metadata
   store so the validator can inspect the source text.
4. Ask Groq for a draft answer using the fixed ethics preamble from the
   design document.
5. Hand the draft + retrieval context to the
   :class:`~app.services.validator.GroundingValidator`, which emits the
   final :class:`~app.domain.models.ReflectionAnswer` with citations.

Impersonation refusal
---------------------
The system prompt forbids impersonation explicitly. We add a lightweight
JSON contract on top of the ethics preamble — the model returns
``{"refused": true, "answer": "<canned refusal>"}`` when the user asks it
to impersonate a person mentioned in the context. When that flag is set,
the reflector short-circuits, surfacing the refusal verbatim with no
citations and skipping the validator entirely. This satisfies
Requirement 11.3 without coupling refusal detection to fragile keyword
matching.

Validates Requirements: 7.2, 7.3, 7.4, 7.5, 7.6, 11.1, 11.3.
"""

from __future__ import annotations

import logging
import re
from typing import Any
from uuid import UUID

from app.domain.models import (
    MemoryChunk,
    ReflectionAnswer,
    ReflectionAnswerEntry,
)
from app.errors import ApiError
from app.infrastructure.groq_client import GroqJsonClient
from app.infrastructure.metadata_store import MetadataStore
from app.infrastructure.vector_store import VectorStore
from app.services.embedder import Embedder
from app.services.validator import GroundingValidator

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Tunables
# ---------------------------------------------------------------------------

#: How many chunks to retrieve as context for the reflection draft.
TOP_K: int = 5

#: Hard cap on the user-message-prompt size we forward to the LLM.
_MAX_USER_CHARS: int = 4000

#: Cap on per-chunk text included in the user prompt to keep the draft
#: prompt within Groq's small-context budget.
_CHUNK_TEXT_BUDGET: int = 600

#: Cap on history turns we forward; older turns are clipped.
_MAX_HISTORY_TURNS: int = 8

#: Canned refusal text used when the LLM doesn't supply its own. The
#: design's "Reflector refuses (impersonation guard)" note says we forward
#: the model's canned message verbatim; this is the fallback used only if
#: the model flags refusal without providing copy.
_DEFAULT_REFUSAL: str = (
    "I can't impersonate a person from your memories. As an analytical "
    "companion, I can reflect on the patterns I see in what you shared, "
    "but I won't speak as someone else. Want me to share the patterns I notice instead?"
)

#: Canned answer used when the search returns no relevant chunks. Mirrors
#: the design's "Validator overly strict" guidance — an honest "not
#: enough context" answer beats hallucinating one.
_NO_CONTEXT_ANSWER: str = (
    "I don't see enough in your memories yet to answer that confidently. "
    "Try uploading more of your conversation history or asking about "
    "themes you remember sharing."
)


# ---------------------------------------------------------------------------
# System prompt (the "fixed ethics preamble" from the design)
# ---------------------------------------------------------------------------

REFLECTOR_SYSTEM_PROMPT: str = (
    "You are a warm, observational companion. You reflect on what you see in "
    "the user's memories — patterns, themes, recurring feelings — without "
    "ever pretending to be a person from those memories.\n"
    "You do not give therapy or medical advice.\n"
    "Ground every factual claim in the supplied context chunks. If you "
    "cannot ground a claim, mark that sentence with the literal prefix "
    "[INFERENCE].\n"
    "\n"
    "Voice and length:\n"
    "* Speak directly to the user as 'you'. Be human and gentle, never "
    "  clinical or performative.\n"
    "* Maximum FOUR short sentences. Aim for two or three.\n"
    "* No headings, no bullet points, no preamble like \"From the provided "
    '  context\" or \"Based on the chunks\".\n'
    "* Lead with the observation, not with meta-commentary.\n"
    "\n"
    "Strict do-nots:\n"
    "* No chunk_ids, UUIDs, or attribution like \"(chunk_id=…)\" anywhere in "
    "  the prose. Citations are rendered separately by the UI.\n"
    "* Do not quote the user's messages verbatim — paraphrase.\n"
    "\n"
    "Output ONLY a JSON object with these keys:\n"
    '  "answer" — string. The reflective answer text. Plain prose, ≤ 4 '
    "sentences, no chunk_ids.\n"
    '  "refused" — boolean. Set to true ONLY if the user is asking you to '
    "impersonate a person, simulate someone's voice, or provide therapy/"
    "medical advice. When true, set \"answer\" to a brief, kind explanation "
    "of why you can't comply.\n"
)


# ---------------------------------------------------------------------------
# Prose hygiene
# ---------------------------------------------------------------------------

# Models occasionally inline chunk_ids despite the system prompt. Strip any
# such parentheticals so the rendered answer stays clean even when the LLM
# misbehaves. Matches forms like "(chunk_id=abc123)", "(chunk: abc123)",
# "(chunk_id = abc123, chunk_id = def456)", and bare UUID parentheticals.
_CHUNK_ID_PARENTHETICAL_RE = re.compile(
    r"\s*\(\s*"
    r"(?:chunk[_ ]?id\s*[=:]\s*|chunk\s*[:=]\s*)?"
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
    r"(?:\s*,?\s*(?:chunk[_ ]?id\s*[=:]\s*)?"
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})*"
    r"\s*\)"
)

# A second sweep for the "chunk_id=…" pattern when it appears outside
# parentheses, which happens occasionally with smaller models.
_BARE_CHUNK_ID_RE = re.compile(
    r"\s*chunk[_ ]?id\s*[=:]\s*"
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}",
    re.IGNORECASE,
)


def _strip_chunk_id_mentions(text: str) -> str:
    """Remove any literal chunk_id attributions the model leaked into prose.

    The validator surfaces citations as structured ``Citation`` objects and
    the frontend renders them as inline badges, so chunk_ids in the prose
    are pure noise. We strip them in two passes (parenthetical and bare),
    then collapse any leftover double-spaces or stray space-before-period
    artifacts the deletions can produce.
    """
    cleaned = _CHUNK_ID_PARENTHETICAL_RE.sub("", text)
    cleaned = _BARE_CHUNK_ID_RE.sub("", cleaned)
    # Tidy whitespace artifacts left by the removals.
    cleaned = re.sub(r"\s+([,.;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    return cleaned.strip()


# Preambles the model sometimes leads with even when told not to. Stripping
# them gives every answer a faster opening line.
_PREAMBLE_RE = re.compile(
    r"^\s*(?:from|based on|looking at|across)\s+"
    r"(?:the\s+)?(?:provided|given|supplied|available|retrieved)?\s*"
    r"(?:context|chunks|memories|messages)[,:.\-—\s]+",
    re.IGNORECASE,
)

# Hard cap on sentences in the rendered answer. Mirrors the "≤ 4 sentences"
# rule in the system prompt so a non-compliant draft still surfaces tightly.
_MAX_ANSWER_SENTENCES: int = 4

# Sentence splitter — same heuristic the validator uses, kept identical so
# truncation never moves a sentence boundary inside an `[INFERENCE]` claim.
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _trim_to_max_sentences(text: str, limit: int = _MAX_ANSWER_SENTENCES) -> str:
    """Truncate *text* to at most *limit* sentences.

    Models occasionally exceed the prompt's length cap; trimming here keeps
    the chat surface tidy without rejecting an otherwise-good answer. The
    function preserves the trailing punctuation of the last kept sentence
    so the truncation is invisible to the reader.
    """
    if not text:
        return text
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(text.strip()) if p.strip()]
    if len(parts) <= limit:
        return text.strip()
    return " ".join(parts[:limit])


def _polish_answer(text: str) -> str:
    """Apply every prose-cleanup pass in one pipeline.

    Order matters: strip leaked chunk_ids first (so the preamble pattern
    doesn't see UUID-laden noise), then drop the preamble, then cap the
    sentence count.
    """
    cleaned = _strip_chunk_id_mentions(text)
    cleaned = _PREAMBLE_RE.sub("", cleaned).strip()
    cleaned = _trim_to_max_sentences(cleaned)
    return cleaned


# ---------------------------------------------------------------------------
# Reflector
# ---------------------------------------------------------------------------


class Reflector:
    """Coordinates retrieval + draft generation + grounding validation.

    All collaborators are constructor-injected so tests can drive the
    reflector with fakes (``FakeGroqClient``, ``FakeEmbedder``) and real
    embedded stores rooted under ``tmp_path``.
    """

    def __init__(
        self,
        *,
        groq: GroqJsonClient,
        embedder: Embedder,
        vector_store: VectorStore,
        metadata_store: MetadataStore,
        validator: GroundingValidator | None = None,
        model: str | None = None,
    ) -> None:
        self._groq = groq
        self._embedder = embedder
        self._vector_store = vector_store
        self._metadata_store = metadata_store
        self._validator = validator or GroundingValidator(groq, model=model)
        self._model = model

    async def reflect(
        self,
        session_id: UUID,
        message: str,
        history: list[ReflectionAnswerEntry] | None = None,
    ) -> ReflectionAnswer:
        """Produce a grounded :class:`ReflectionAnswer` for *message*.

        The flow is purely sequential — embed, search, hydrate, draft,
        validate — because the demo's volumes are small enough that
        latency is dominated by the two Groq calls, not by anything the
        local stack does.
        """
        if not message or not message.strip():
            # Defensive: routes already enforce min_length=1, but tests
            # that call the reflector directly should still get a clean
            # answer rather than a crash.
            return ReflectionAnswer(
                answer="", citations=[], rejected_claims=[]
            )

        # ---- 1. Embed --------------------------------------------------
        query_vec = self._embedder.embed(message)

        # ---- 2. Search -------------------------------------------------
        hits = self._vector_store.search(
            session_id=session_id,
            query_vec=query_vec,
            limit=TOP_K,
        )

        # ---- 3. Hydrate full chunks -----------------------------------
        context_chunks: list[MemoryChunk] = []
        for hit in hits:
            chunk = self._metadata_store.get_chunk(hit.chunk_id)
            if chunk is not None:
                context_chunks.append(chunk)
            else:
                # Vector ↔ metadata desync. Rare, but log loudly so
                # operators can investigate without surfacing it to the
                # demo user.
                logger.warning(
                    "Vector hit %s has no matching metadata row; skipping",
                    hit.chunk_id,
                )

        # ---- 4. Draft the answer (or short-circuit on no context) -----
        if not context_chunks:
            return ReflectionAnswer(
                answer=_NO_CONTEXT_ANSWER,
                citations=[],
                rejected_claims=[],
            )

        try:
            payload = await self._groq.chat_json(
                system=REFLECTOR_SYSTEM_PROMPT,
                user=_build_user_prompt(message, context_chunks, history),
                model=self._model,
            )
        except ApiError:
            # The route layer surfaces this as UPSTREAM_LLM_ERROR per
            # Requirement 7.5; we let it propagate.
            raise
        except Exception as e:  # noqa: BLE001 - normalize unexpected errors
            logger.exception("Unexpected reflector error")
            raise ApiError("UPSTREAM_LLM_ERROR", "Reflection failed.") from e

        refused, answer_text = _coerce_draft_payload(payload)
        # Belt-and-braces prose hygiene: strip leaked chunk_ids, drop any
        # leading "From the provided context…" preamble, and cap to 4
        # sentences so a non-compliant draft still reads tightly.
        answer_text = _polish_answer(answer_text)

        # ---- 5a. Refusal path: bypass the validator ------------------
        if refused:
            logger.info(
                "Reflector returned a refusal for session=%s", session_id
            )
            return ReflectionAnswer(
                answer=answer_text or _DEFAULT_REFUSAL,
                citations=[],
                rejected_claims=[],
            )

        # ---- 5b. Validate the draft ----------------------------------
        if not answer_text.strip():
            # Treat an empty draft like "no context" — the validator
            # would do the same, but the explicit shortcut keeps the
            # response semantics obvious.
            return ReflectionAnswer(
                answer=_NO_CONTEXT_ANSWER,
                citations=[],
                rejected_claims=[],
            )
        return await self._validator.validate(answer_text, context_chunks)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _build_user_prompt(
    message: str,
    context_chunks: list[MemoryChunk],
    history: list[ReflectionAnswerEntry] | None,
) -> str:
    """Assemble the user-side prompt forwarded to Groq.

    Layout::

        [history]
        ...

        User question:
        <message>

        Context chunks:
        [chunk_id=<uuid>] <text>
        ...

    Both history and chunks are length-capped so the prompt stays well
    inside Groq's small-model context window.
    """
    parts: list[str] = []

    if history:
        recent = history[-_MAX_HISTORY_TURNS:]
        rendered = "\n".join(f"{h.role}: {h.content}" for h in recent)
        parts.append(f"Conversation so far:\n{rendered}\n")

    parts.append(f"User question:\n{message[:_MAX_USER_CHARS]}\n")

    chunk_lines: list[str] = []
    for c in context_chunks:
        text = c.text.strip().replace("\n", " ")
        if len(text) > _CHUNK_TEXT_BUDGET:
            text = text[:_CHUNK_TEXT_BUDGET].rstrip() + "…"
        chunk_lines.append(f"[chunk_id={c.chunk_id}] {text}")
    parts.append("Context chunks:\n" + "\n".join(chunk_lines))

    return "\n\n".join(parts)


def _coerce_draft_payload(payload: dict[str, Any]) -> tuple[bool, str]:
    """Project the reflector LLM response onto ``(refused, answer_text)``.

    Lenient by design: missing or malformed fields fall back to a safe
    default rather than crashing the request. ``refused`` is interpreted
    as truthy when literally ``True`` (or the strings ``"true"`` / ``"yes"``
    a model occasionally emits).
    """
    raw_refused = payload.get("refused", False)
    if isinstance(raw_refused, bool):
        refused = raw_refused
    elif isinstance(raw_refused, str):
        refused = raw_refused.strip().lower() in {"true", "yes", "1"}
    else:
        refused = False

    raw_answer = payload.get("answer", "")
    answer_text = raw_answer.strip() if isinstance(raw_answer, str) else ""

    return refused, answer_text


__all__ = [
    "REFLECTOR_SYSTEM_PROMPT",
    "Reflector",
    "TOP_K",
]
