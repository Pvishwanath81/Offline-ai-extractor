"""File hashing utilities used for caching and deduplication."""
from __future__ import annotations

import hashlib
from pathlib import Path


def sha256_file(path: Path, chunk_size: int = 65536) -> str:
    """Compute the SHA-256 hex digest of a file's contents, streaming in chunks."""
    hasher = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def sha256_bytes(data: bytes) -> str:
    """Compute the SHA-256 hex digest of an in-memory bytes object."""
    return hashlib.sha256(data).hexdigest()


def cache_key(file_hash: str, model_name: str, schema_name: str) -> str:
    """Build a deterministic cache key from file hash + model + schema.

    Ensures cache entries are invalidated automatically if the user switches
    the configured Ollama model or the target schema, since results may
    differ.
    """
    raw = f"{file_hash}:{model_name}:{schema_name}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()
