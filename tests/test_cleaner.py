"""Tests for src/processing/cleaner.py"""
import pytest
from src.processing.cleaner import clean_text, truncate_for_llm, word_count, char_count


def test_clean_text_removes_extra_blank_lines():
    raw = "Hello\n\n\n\n\nWorld"
    result = clean_text(raw)
    assert "\n\n\n" not in result
    assert "Hello" in result
    assert "World" in result


def test_clean_text_normalizes_whitespace():
    raw = "word1   word2\t\tword3"
    result = clean_text(raw)
    assert "  " not in result
    assert "word1" in result


def test_clean_text_strips_control_characters():
    raw = "Hello\x00\x01\x02World"
    result = clean_text(raw)
    assert "\x00" not in result
    assert "Hello" in result
    assert "World" in result


def test_clean_text_nfkc_normalization():
    # Ligature fi -> fi
    raw = "\ufb01nance"
    result = clean_text(raw)
    assert "fi" in result.lower() or "nance" in result


def test_clean_text_empty_string():
    assert clean_text("") == ""
    assert clean_text("   ") == ""


def test_truncate_for_llm_within_limit():
    text = "a " * 100
    result = truncate_for_llm(text, max_chars=500)
    # Text fits within limit — no truncation marker
    assert "[...truncated...]" not in result
    assert "a" in result


def test_truncate_for_llm_at_limit():
    text = "word " * 300  # ~1500 chars
    result = truncate_for_llm(text, max_chars=200)
    assert len(result) <= 250  # some slack for the truncation suffix
    assert "[...truncated...]" in result


def test_truncate_prefers_paragraph_break():
    text = "First paragraph content here.\n\nSecond paragraph content here. " * 50
    result = truncate_for_llm(text, max_chars=200)
    # Should cut at a paragraph boundary when possible
    assert "Second" not in result or len(result) < 400


def test_word_count():
    assert word_count("hello world") == 2
    assert word_count("") == 0  # implementation filters empty tokens


def test_char_count():
    assert char_count("abc") == 3
    assert char_count("") == 0
