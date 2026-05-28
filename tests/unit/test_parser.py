"""Property-based tests for the WhatsApp parser.

Implements Property 1 from the ``mvp-live-demo`` design document:
"WhatsApp parser round-trip preserves messages."

Strategy
--------

We generate a list of single-line :class:`Message` instances with safe
sender / content strings, format each one into the canonical iOS-style
WhatsApp line shape (``[DD/MM/YYYY, HH:MM] sender: content``), feed the
resulting bytes to :class:`WhatsAppParser`, and assert that the parsed
output equals the input exactly (line count, sender, timestamp at minute
precision, content).

Why 24-hour day-first, 4-digit year?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The parser tries several ``strptime`` formats in priority order. With
``%d/%m/%Y %H:%M`` (day-first, 4-digit year, no AM/PM) the parse is
unambiguous for any valid (day, month) pair, which means there is exactly
one canonical string for a given ``datetime`` and the round-trip is
deterministic for hypothesis to explore.

Excluded inputs (and why)
~~~~~~~~~~~~~~~~~~~~~~~~~

* ``":"`` in sender/content — splits the line into the wrong tokens.
* ``"\n"``/``"\r"`` — would be treated as multi-line continuation or
  re-decoded into ``\n``, splitting the message.
* leading/trailing whitespace — the parser ``.strip()`` s sender and
  content; round-trip would lose those edges.
* leading ``-``/``\u2013``/``\u2014`` on senders — consumed by the
  optional Android dash separator in ``_LINE_RE``.
* content matching the parser's system-message filter
  (``forwarded`` / ``end-to-end encrypted``) — those messages are
  intentionally dropped.
"""

from __future__ import annotations

import re
from datetime import datetime

from hypothesis import given, settings
from hypothesis import strategies as st

from app.domain.models import Message
from app.services.parser import WhatsAppParser


# Mirrors :data:`app.services.parser._SYSTEM_CONTENT_RE` so we can filter
# generated content that the parser would intentionally drop. Kept inline
# (rather than imported) to keep the test independent of parser internals.
_SYSTEM_CONTENT_PAT = re.compile(
    r"^("
    r"forwarded(\s+many\s+times)?"
    r"|messages?\s+and\s+calls?\s+are\s+end-to-end\s+encrypted.*"
    r")$",
    re.IGNORECASE,
)

# Printable ASCII (space..tilde) minus ``:`` (the sender/content delimiter).
# Restricting to printable ASCII keeps the property space tractable and
# avoids edge cases around Unicode whitespace, bidi marks, and the
# narrow/non-breaking-space normalization the parser performs on decode.
_token_alphabet = st.characters(
    min_codepoint=0x20,
    max_codepoint=0x7E,
    blacklist_characters=":",
)


def _is_safe_token(s: str) -> bool:
    """Token must survive the parser's strip-and-normalize pass intact."""
    if not s:
        return False
    if s.strip() != s:
        return False
    return True


_safe_token = st.text(alphabet=_token_alphabet, min_size=1, max_size=60).filter(
    _is_safe_token
)

# Senders cannot start with a character that the parser would treat as the
# optional Android dash separator between the timestamp and the rest.
_DASH_CHARS = ("-", "\u2013", "\u2014")
_sender_strategy = _safe_token.filter(
    lambda s: not s.startswith(_DASH_CHARS)
)

_content_strategy = _safe_token.filter(
    lambda s: _SYSTEM_CONTENT_PAT.match(s) is None
)

# Minute-precision timestamps in a reasonable range. Seconds and microseconds
# are zeroed because the canonical format we emit only carries minutes.
_minute_timestamp = st.datetimes(
    min_value=datetime(2000, 1, 1, 0, 0),
    max_value=datetime(2030, 12, 31, 23, 59),
).map(lambda dt: dt.replace(second=0, microsecond=0))


@st.composite
def messages_strategy(draw) -> list[Message]:
    """A list of 1–20 well-formed, single-line :class:`Message` objects."""
    n = draw(st.integers(min_value=1, max_value=20))
    return [
        Message(
            sender=draw(_sender_strategy),
            timestamp=draw(_minute_timestamp),
            content=draw(_content_strategy),
        )
        for _ in range(n)
    ]


def _format_message(m: Message) -> str:
    """Format a single :class:`Message` into the canonical WhatsApp line."""
    ts = m.timestamp
    return (
        f"[{ts.day:02d}/{ts.month:02d}/{ts.year:04d}, "
        f"{ts.hour:02d}:{ts.minute:02d}] "
        f"{m.sender}: {m.content}"
    )


def whatsapp_export_strategy() -> st.SearchStrategy[tuple[list[Message], bytes]]:
    """Pairs of (input messages, formatted export bytes) for round-trip tests."""

    return messages_strategy().map(
        lambda msgs: (msgs, "\n".join(_format_message(m) for m in msgs).encode("utf-8"))
    )


# Feature: mvp-live-demo, Property 1: WhatsApp parser round-trip preserves messages
# Validates: Requirements 2.2
@settings(max_examples=100)
@given(payload=whatsapp_export_strategy())
def test_parser_round_trip_preserves_messages(
    payload: tuple[list[Message], bytes],
) -> None:
    """For any well-formed export, parsing it returns the exact input messages."""
    original, raw = payload

    parsed = WhatsAppParser().parse(raw)

    assert len(parsed) == len(original), (
        f"Expected {len(original)} parsed messages, got {len(parsed)}"
    )

    for src, got in zip(original, parsed):
        assert got.sender == src.sender, (
            f"sender mismatch: parsed={got.sender!r} expected={src.sender!r}"
        )
        assert got.timestamp == src.timestamp, (
            f"timestamp mismatch: parsed={got.timestamp.isoformat()} "
            f"expected={src.timestamp.isoformat()}"
        )
        assert got.content == src.content, (
            f"content mismatch: parsed={got.content!r} expected={src.content!r}"
        )
