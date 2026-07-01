"""Text normalization and cleaning utilities applied after raw ingestion."""
from __future__ import annotations

import re
import unicodedata


def clean_text(raw_text: str) -> str:
    """Normalize whitespace/unicode and strip OCR/transcription noise.

    Steps:
      1. Unicode NFKC normalization (fixes ligatures, fullwidth chars, etc).
      2. Replace non-breaking spaces and tabs with regular spaces.
      3. Collapse runs of 3+ blank lines down to a single blank line.
      4. Collapse runs of horizontal whitespace.
      5. Strip control characters except newlines/tabs.
      6. Trim leading/trailing whitespace.
    """
    if not raw_text:
        return ""

    text = unicodedata.normalize("NFKC", raw_text)
    text = text.replace("\u00a0", " ").replace("\t", " ")

    # Strip non-printable control characters (keep \n)
    text = "".join(ch for ch in text if ch == "\n" or (ch.isprintable() or ch == " "))

    # Collapse horizontal whitespace
    text = re.sub(r"[ \u200b]{2,}", " ", text)

    # Collapse 3+ newlines to exactly 2 (one blank line)
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Remove trailing whitespace on each line
    lines = [line.rstrip() for line in text.split("\n")]
    text = "\n".join(lines)

    return text.strip()


def truncate_for_llm(text: str, max_chars: int) -> str:
    """Truncate text to a maximum character budget, preferring to cut at a
    paragraph boundary near the limit so the LLM sees coherent context."""
    if len(text) <= max_chars:
        return text

    truncated = text[:max_chars]
    last_break = truncated.rfind("\n\n")
    if last_break > max_chars * 0.5:
        truncated = truncated[:last_break]
    return truncated.strip() + "\n\n[...truncated...]"


def word_count(text: str) -> int:
    return len(text.split()) if text.strip() else 0


def char_count(text: str) -> int:
    return len(text)
