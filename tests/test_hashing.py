"""Tests for src/utils/hashing.py"""
import tempfile
from pathlib import Path

import pytest

from src.utils.hashing import sha256_file, sha256_bytes, cache_key


def test_sha256_bytes_known_value():
    # SHA-256 of b"" is known
    result = sha256_bytes(b"")
    assert result == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"


def test_sha256_bytes_differs_for_different_input():
    a = sha256_bytes(b"hello")
    b = sha256_bytes(b"world")
    assert a != b


def test_sha256_file_matches_bytes():
    content = b"test content 12345"
    with tempfile.NamedTemporaryFile(delete=False) as tf:
        tf.write(content)
        tf_path = Path(tf.name)

    try:
        file_hash = sha256_file(tf_path)
        bytes_hash = sha256_bytes(content)
        assert file_hash == bytes_hash
    finally:
        tf_path.unlink(missing_ok=True)


def test_sha256_file_large_file():
    """Ensure streaming works for larger content without memory issues."""
    content = b"x" * (1024 * 1024)  # 1 MB
    with tempfile.NamedTemporaryFile(delete=False) as tf:
        tf.write(content)
        tf_path = Path(tf.name)
    try:
        h = sha256_file(tf_path)
        assert len(h) == 64
    finally:
        tf_path.unlink(missing_ok=True)


def test_cache_key_is_deterministic():
    k1 = cache_key("abc123", "qwen2.5:3b", "invoice")
    k2 = cache_key("abc123", "qwen2.5:3b", "invoice")
    assert k1 == k2


def test_cache_key_differs_with_different_model():
    k1 = cache_key("abc123", "qwen2.5:3b", "invoice")
    k2 = cache_key("abc123", "llama3:8b", "invoice")
    assert k1 != k2


def test_cache_key_differs_with_different_schema():
    k1 = cache_key("abc123", "qwen2.5:3b", "invoice")
    k2 = cache_key("abc123", "qwen2.5:3b", "receipt")
    assert k1 != k2


def test_cache_key_differs_with_different_hash():
    k1 = cache_key("abc123", "qwen2.5:3b", "invoice")
    k2 = cache_key("xyz999", "qwen2.5:3b", "invoice")
    assert k1 != k2
