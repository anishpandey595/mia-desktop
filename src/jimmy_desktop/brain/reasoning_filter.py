"""Streaming-safe filter that strips LLM reasoning/thinking blocks.

Removes ``<think>...</think>``, ``<thinking>...</thinking>``, and
``<reasoning>...</reasoning>`` blocks (case-insensitive) even when opening or
closing tags are split across SSE chunks. Any unclosed reasoning block at
stream end is dropped cleanly on ``flush()``, and whitespace left behind by a
stripped block is trimmed without altering normal text chunks.
"""

from __future__ import annotations

_TAG_NAMES: tuple[str, ...] = ("think", "thinking", "reasoning")
_OPEN_TAGS: dict[str, str] = {f"<{name}>": name for name in _TAG_NAMES}
_MAX_OPEN_LEN: int = max(len(t) for t in _OPEN_TAGS)


def _longest_prefix_tail(lower_text: str, candidates: tuple[str, ...]) -> int:
    """Return length of longest suffix of ``lower_text`` that prefixes any candidate tag."""
    max_check = min(len(lower_text), max(len(c) for c in candidates) - 1)
    for k in range(max_check, 0, -1):
        suffix = lower_text[-k:]
        if any(cand.startswith(suffix) for cand in candidates):
            return k
    return 0


class ReasoningFilter:
    """Incremental state machine that strips reasoning blocks from text streams."""

    def __init__(self) -> None:
        self._in_tag: str | None = None
        self._pending: str = ""
        self._lead_ws: str = ""
        self._post_tag_ws: str = ""
        self._after_tag: bool = False
        self._emitted_any: bool = False
        self._last_emitted_ws: bool = False
        self._saw_reasoning: bool = False

    @property
    def in_reasoning(self) -> bool:
        """Whether the filter is currently inside an unclosed reasoning block."""
        return self._in_tag is not None

    @property
    def saw_reasoning(self) -> bool:
        """Whether any reasoning open tag was observed so far."""
        return self._saw_reasoning

    def _emit_plain(self, text: str, out: list[str]) -> None:
        if not text:
            return
        for idx, ch in enumerate(text):
            if self._after_tag:
                if ch.isspace():
                    self._post_tag_ws += ch
                    continue
                had_ws = bool(self._post_tag_ws)
                self._post_tag_ws = ""
                self._after_tag = False
                if had_ws and self._emitted_any and not self._last_emitted_ws:
                    out.append(" ")
                    self._last_emitted_ws = True
                rest = text[idx:]
                out.append(rest)
                self._emitted_any = True
                self._last_emitted_ws = rest[-1].isspace()
                return

            if not self._emitted_any:
                if ch.isspace():
                    self._lead_ws += ch
                    continue
                if self._lead_ws:
                    out.append(self._lead_ws)
                    self._lead_ws = ""
                rest = text[idx:]
                out.append(rest)
                self._emitted_any = True
                self._last_emitted_ws = rest[-1].isspace()
                return

            rest = text[idx:]
            out.append(rest)
            self._emitted_any = True
            self._last_emitted_ws = rest[-1].isspace()
            return

    def feed(self, chunk: str) -> str:
        """Process one incoming chunk and return guaranteed-clean text."""
        if not chunk:
            return ""

        data = self._pending + chunk
        self._pending = ""
        out: list[str] = []
        pos = 0
        n = len(data)

        while pos < n:
            if self._in_tag is not None:
                close_tag = f"</{self._in_tag}>"
                lower_rem = data[pos:].lower()
                rel_idx = lower_rem.find(close_tag)
                if rel_idx != -1:
                    pos += rel_idx + len(close_tag)
                    self._in_tag = None
                    self._after_tag = True
                    self._post_tag_ws = ""
                    continue
                tail_len = _longest_prefix_tail(lower_rem, (close_tag,))
                if tail_len:
                    self._pending = data[n - tail_len :]
                break

            lt_idx = data.find("<", pos)
            if lt_idx == -1:
                self._emit_plain(data[pos:], out)
                break

            if lt_idx > pos:
                self._emit_plain(data[pos:lt_idx], out)
                pos = lt_idx

            rem = data[pos:]
            rem_lower = rem.lower()
            matched_tag: str | None = None
            matched_len = 0
            for open_tag, name in _OPEN_TAGS.items():
                if rem_lower.startswith(open_tag):
                    matched_tag = name
                    matched_len = len(open_tag)
                    break

            if matched_tag is not None:
                self._in_tag = matched_tag
                self._saw_reasoning = True
                # Leading whitespace strictly before an opening tag at stream start belongs
                # around the stripped block; drop it so clean content begins flush.
                if not self._emitted_any:
                    self._lead_ws = ""
                self._post_tag_ws = ""
                self._after_tag = False
                pos += matched_len
                continue

            if len(rem) < _MAX_OPEN_LEN and any(tag.startswith(rem_lower) for tag in _OPEN_TAGS):
                self._pending = rem
                break

            # '<' cannot start a reasoning open tag; emit literal '<' and advance 1 char.
            self._emit_plain("<", out)
            pos += 1

        return "".join(out)

    def flush(self) -> str:
        """Finalize stream: drop unclosed reasoning or trailing tag-leftover whitespace."""
        out: list[str] = []
        if self._in_tag is not None:
            # Drop unclosed reasoning block completely.
            self._in_tag = None
            self._pending = ""
            self._post_tag_ws = ""
            self._lead_ws = ""
            self._after_tag = False
            return ""

        pending = self._pending
        self._pending = ""
        if pending:
            self._emit_plain(pending, out)

        # Preserve pure leading whitespace ONLY if no reasoning tag was ever seen;
        # otherwise drop whitespace left behind around stripped tags.
        if self._lead_ws:
            if not self._saw_reasoning and not self._emitted_any:
                out.append(self._lead_ws)
                self._emitted_any = True
            self._lead_ws = ""

        self._post_tag_ws = ""
        self._after_tag = False
        return "".join(out)


def strip_reasoning(text: str) -> str:
    """Remove all reasoning blocks from a complete response string."""
    if not text:
        return ""
    filt = ReasoningFilter()
    cleaned = filt.feed(text) + filt.flush()
    if filt.saw_reasoning:
        return cleaned.strip()
    return cleaned


__all__ = ["ReasoningFilter", "strip_reasoning"]
