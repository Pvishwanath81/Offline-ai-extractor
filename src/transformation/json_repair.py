"""Best-effort repair of malformed JSON commonly produced by small local LLMs.

Handles: markdown code fences, leading/trailing prose, trailing commas,
single-quoted keys/strings, unquoted keys, smart quotes, truncated/unbalanced
braces, and stray control characters.
"""
from __future__ import annotations

import json
import re


class JsonRepairError(ValueError):
    """Raised when JSON could not be parsed even after repair attempts."""


def _strip_code_fences(text: str) -> str:
    text = text.strip()
    fence_match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.DOTALL)
    if fence_match:
        return fence_match.group(1).strip()
    # Handle unterminated fences (model cut off before closing ```)
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?", "", text).strip()
    return text


def _extract_outer_json_object(text: str) -> str:
    """Extract the substring spanning the first '{' to the matching/last '}'."""
    start = text.find("{")
    end = text.rfind("}")
    if start == -1:
        raise JsonRepairError("No '{' found in model output.")
    if end == -1 or end < start:
        # Truncated output with no closing brace at all — try to close it.
        return text[start:] 
    return text[start : end + 1]


def _balance_braces(text: str) -> str:
    """Append missing closing braces/brackets if the JSON was truncated."""
    open_curly = text.count("{")
    close_curly = text.count("}")
    open_square = text.count("[")
    close_square = text.count("[")
    close_square = text.count("]")
    if open_curly > close_curly:
        text += "}" * (open_curly - close_curly)
    if open_square > close_square:
        text += "]" * (open_square - close_square)
    return text


def _fix_trailing_commas(text: str) -> str:
    return re.sub(r",\s*([}\]])", r"\1", text)


def _fix_smart_quotes(text: str) -> str:
    return (
        text.replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2018", "'")
        .replace("\u2019", "'")
    )


def _fix_single_quoted_strings(text: str) -> str:
    """Convert ' delimited keys/values to " — conservative, only when the
    text contains no double quotes already broken by this transformation."""
    if '"' in text:
        return text  # Likely already double-quoted; avoid corrupting it.
    return re.sub(r"'([^']*)'", r'"\1"', text)


def _fix_unquoted_keys(text: str) -> str:
    return re.sub(r"([{,]\s*)([A-Za-z_][A-Za-z0-9_ ]*)\s*:", r'\1"\2":', text)


def _remove_control_chars(text: str) -> str:
    return "".join(ch for ch in text if ch == "\n" or ch == "\t" or ord(ch) >= 32)


def repair_and_parse_json(raw_text: str) -> dict:
    """Attempt to parse `raw_text` as JSON, applying progressively more
    aggressive repair heuristics. Raises `JsonRepairError` if all attempts fail.
    """
    candidate = raw_text

    # Attempt 0: parse as-is.
    try:
        return json.loads(candidate)
    except (json.JSONDecodeError, TypeError):
        pass

    candidate = _strip_code_fences(candidate)
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        pass

    candidate = _extract_outer_json_object(candidate)
    candidate = _fix_smart_quotes(candidate)
    candidate = _remove_control_chars(candidate)
    candidate = _fix_trailing_commas(candidate)

    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        pass

    candidate = _fix_unquoted_keys(candidate)
    candidate = _fix_single_quoted_strings(candidate)
    candidate = _fix_trailing_commas(candidate)

    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        pass

    candidate = _balance_braces(candidate)
    candidate = _fix_trailing_commas(candidate)

    try:
        return json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise JsonRepairError(
            f"Could not repair JSON after all attempts. Last error: {exc}. "
            f"Raw (truncated): {raw_text[:300]!r}"
        ) from exc
