"""WhatsApp export parser.

Turns the raw bytes of a WhatsApp ``.txt`` export into a list of
:class:`app.domain.models.Message`. Both the iOS and Android export formats
are supported; multi-line message bodies are joined; system messages
("Messages and calls are end-to-end encrypted", "Asha added Riya", forwarded
notices, etc.) are filtered out.

Format reference
----------------

WhatsApp emits one of two line shapes per message, depending on the platform
that produced the export:

* **iOS**::

      [15/03/2024, 09:42:13] Asha: Hello world
      [3/15/24, 9:42:13 AM] Asha: Hello world

* **Android**::

      15/03/2024, 09:42 - Asha: Hello world
      3/15/24, 9:42 AM - Asha: Hello world

Subsequent lines without a timestamp prefix belong to the previous message
(multi-line bodies). System messages are produced with the same timestamp
prefix but no ``Sender: `` segment; we drop those.

This module is intentionally dependency-free (no ``dateutil``) so the
parser stays pure and fast — easy to property-test in isolation
(see Property 1 in the design doc).
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Final

from app.domain.models import Message
from app.errors import ApiError

__all__ = ["WhatsAppParser"]


# ---------------------------------------------------------------------------
# Character normalization
# ---------------------------------------------------------------------------

# WhatsApp inserts these for RTL/LTR layout. They confuse downstream code and
# break naive substring matches; we strip them on every line.
_BIDI_MARKS_RE: Final = re.compile(r"[\u200e\u200f\u202a-\u202e\u2066-\u2069]")

# Narrow no-break space (U+202F) is inserted between time and "AM"/"PM" by
# iOS exports on some locales; non-breaking space (U+00A0) shows up too.
_NARROW_NBSP: Final = "\u202f"
_NBSP: Final = "\u00a0"


# ---------------------------------------------------------------------------
# Line-shape detection
# ---------------------------------------------------------------------------

# Matches dd/mm/yyyy, mm/dd/yy, yyyy-mm-dd, dd.mm.yyyy and friends. We don't
# disambiguate day-first vs month-first here — that happens in `_parse_dt`
# by trying multiple format strings.
_DATE: Final = r"\d{1,4}[\/.\-]\d{1,2}[\/.\-]\d{1,4}"

# 24-hour or 12-hour times, with optional seconds and optional AM/PM marker
# in any of the common forms (AM, am, A.M., a.m., Am).
_TIME: Final = r"\d{1,2}:\d{2}(?::\d{2})?(?:\s?[APap]\.?[Mm]\.?)?"

# A single regex covers both iOS (bracketed) and Android (dash-separated)
# layouts. Brackets and the Android dash are independently optional, which
# is permissive but safe given the tightly-anchored date/time fragments.
_LINE_RE: Final = re.compile(
    rf"^\s*\[?\s*"
    rf"(?P<date>{_DATE}),\s*(?P<time>{_TIME})\s*"
    rf"\]?\s*[-\u2013\u2014]?\s*"
    rf"(?P<rest>.*)$"
)

# Tried in order. Day-first formats come first because the international
# WhatsApp default is dd/mm/yyyy; the US-style mm/dd variants follow as a
# fallback, then ISO and dotted-European. ``strptime`` is strict, so a
# wrong-shape attempt is cheap (raises immediately).
_DATE_FORMATS: Final[tuple[str, ...]] = (
    # Day-first, 24-hour
    "%d/%m/%Y %H:%M:%S",
    "%d/%m/%y %H:%M:%S",
    "%d/%m/%Y %H:%M",
    "%d/%m/%y %H:%M",
    # Day-first, 12-hour
    "%d/%m/%Y %I:%M:%S %p",
    "%d/%m/%y %I:%M:%S %p",
    "%d/%m/%Y %I:%M %p",
    "%d/%m/%y %I:%M %p",
    # Month-first, 12-hour (US)
    "%m/%d/%Y %I:%M:%S %p",
    "%m/%d/%y %I:%M:%S %p",
    "%m/%d/%Y %I:%M %p",
    "%m/%d/%y %I:%M %p",
    # Month-first, 24-hour
    "%m/%d/%Y %H:%M:%S",
    "%m/%d/%y %H:%M:%S",
    "%m/%d/%Y %H:%M",
    "%m/%d/%y %H:%M",
    # ISO
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%d %H:%M",
    # Dotted European
    "%d.%m.%Y %H:%M:%S",
    "%d.%m.%Y %H:%M",
)


# ---------------------------------------------------------------------------
# System / noise filters
# ---------------------------------------------------------------------------

# Content bodies that WhatsApp emits as standalone "system" annotations and
# that we want to discard rather than surface as Message instances. The
# colon-presence rule below already filters out most system events
# (group join/leave, encryption notices); this list catches the few that
# DO have a sender prefix and a colon, like a message that is *just* the
# "Forwarded" indicator.
_SYSTEM_CONTENT_RE: Final = re.compile(
    r"^("
    r"forwarded(\s+many\s+times)?"
    r"|messages?\s+and\s+calls?\s+are\s+end-to-end\s+encrypted.*"
    r")$",
    re.IGNORECASE,
)


def _strip_bidi(s: str) -> str:
    """Remove RTL/LTR layout marks WhatsApp injects into exports."""

    return _BIDI_MARKS_RE.sub("", s)


def _normalize_time(time_str: str) -> str:
    """Canonicalize time so it matches one of :data:`_DATE_FORMATS`.

    Replaces narrow/non-breaking spaces with ASCII space and rewrites
    locale-y AM/PM markers (``a.m.``, ``A.M.``) into the strict ``AM`` /
    ``PM`` that ``strptime('%p')`` expects.
    """

    s = time_str.replace(_NARROW_NBSP, " ").replace(_NBSP, " ")
    s = re.sub(
        r"\s*([AaPp])\.?[Mm]\.?\s*$",
        lambda m: " " + m.group(1).upper() + "M",
        s,
    )
    return " ".join(s.split())  # collapse internal whitespace


def _parse_dt(date_str: str, time_str: str) -> datetime | None:
    """Try each known date/time format; return the first that parses."""

    combined = f"{date_str} {time_str}"
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(combined, fmt)
        except ValueError:
            continue
    return None


def _looks_like_system_event(rest: str) -> bool:
    """A line whose post-timestamp portion has no ``:`` is a system event.

    WhatsApp formats system messages without the ``Sender: Content`` shape,
    so the absence of a colon is a reliable signal in practice.
    """

    return ":" not in rest


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------


class WhatsAppParser:
    """Parses WhatsApp ``.txt`` exports into :class:`Message` instances.

    Usage::

        parser = WhatsAppParser()
        messages = parser.parse(uploaded_bytes)

    The parser raises :class:`~app.errors.ApiError` with code
    ``INVALID_FILE_FORMAT`` when the input does not contain any line that
    looks like a WhatsApp timestamped entry — that's our signal that the
    user uploaded the wrong file (Requirement 2.4).
    """

    def parse(self, raw: bytes) -> list[Message]:
        """Convert raw export bytes into an ordered list of messages.

        Parameters
        ----------
        raw:
            The full byte content of an uploaded ``.txt`` file. UTF-8 with
            optional BOM is the common case; UTF-16 (which WhatsApp on
            Windows occasionally emits) is also tolerated.

        Returns
        -------
        list[Message]
            Messages in original chronological order. System events,
            forwarded-only notices, and the encryption banner are filtered
            out. Multi-line message bodies are joined with ``\\n``.

        Raises
        ------
        ApiError
            With ``code="INVALID_FILE_FORMAT"`` when the input cannot be
            decoded or contains no recognizable WhatsApp timestamp lines.
        """

        text = self._decode(raw)

        messages: list[Message] = []
        # In-progress message buffer; flushed when we hit the next timestamp
        # line or end-of-file.
        current_sender: str | None = None
        current_ts: datetime | None = None
        current_content: list[str] = []
        matched_any_prefix = False

        for raw_line in text.split("\n"):
            line = _strip_bidi(raw_line)

            match = _LINE_RE.match(line)
            if match is not None:
                matched_any_prefix = True

                # Flush whatever message we were assembling before starting
                # the new one.
                if current_sender is not None and current_ts is not None:
                    messages.append(
                        Message(
                            sender=current_sender,
                            timestamp=current_ts,
                            content="\n".join(current_content).strip(),
                        )
                    )
                    current_sender = None
                    current_ts = None
                    current_content = []

                date_str = match.group("date")
                time_str = _normalize_time(match.group("time"))
                rest = match.group("rest").strip()

                ts = _parse_dt(date_str, time_str)
                if ts is None:
                    # The line shape matched but the timestamp didn't parse
                    # under any known format. Skip it — better to lose one
                    # entry than to abort the whole upload.
                    continue

                if _looks_like_system_event(rest):
                    continue

                colon_idx = rest.find(":")
                sender = rest[:colon_idx].strip()
                content = rest[colon_idx + 1 :].strip()

                if not sender:
                    # Defensive: malformed sender ("[date,time] : content")
                    # is treated as system noise.
                    continue

                if _SYSTEM_CONTENT_RE.match(content):
                    # Standalone "Forwarded" indicator etc. — drop it.
                    continue

                current_sender = sender
                current_ts = ts
                current_content = [content]
            else:
                # No timestamp prefix: either a continuation of the previous
                # message body, or a blank line we silently ignore.
                if current_sender is None:
                    continue
                # Preserve the original (non-bidi-stripped) line so that
                # punctuation and indentation in multi-line bodies survive.
                stripped_continuation = raw_line.rstrip()
                if not stripped_continuation:
                    # Blank lines between paragraphs are uncommon in
                    # WhatsApp exports; skip them to avoid producing
                    # accidental trailing newlines.
                    continue
                current_content.append(stripped_continuation)

        # Flush the trailing message, if any.
        if current_sender is not None and current_ts is not None:
            messages.append(
                Message(
                    sender=current_sender,
                    timestamp=current_ts,
                    content="\n".join(current_content).strip(),
                )
            )

        if not matched_any_prefix:
            raise ApiError(
                "INVALID_FILE_FORMAT",
                (
                    "File does not look like a WhatsApp export. Expected "
                    "lines like '[15/03/2024, 09:42:13] Asha: Hello' or "
                    "'15/03/2024, 09:42 - Asha: Hello'."
                ),
            )

        return messages

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    @staticmethod
    def _decode(raw: bytes) -> str:
        """Decode the upload bytes into text and normalize whitespace."""

        for encoding in ("utf-8-sig", "utf-16", "latin-1"):
            try:
                decoded = raw.decode(encoding)
                break
            except UnicodeDecodeError:
                continue
        else:  # pragma: no cover - latin-1 never raises in practice
            raise ApiError(
                "INVALID_FILE_FORMAT",
                "Could not decode the upload as text. Expected a UTF-8 "
                "WhatsApp .txt export.",
            )

        # Normalize line endings and the awkward whitespace iOS likes to
        # insert before AM/PM. We do this once on the whole document so
        # downstream regexes can stay simple.
        decoded = decoded.replace("\r\n", "\n").replace("\r", "\n")
        decoded = decoded.replace(_NARROW_NBSP, " ").replace(_NBSP, " ")
        return decoded
