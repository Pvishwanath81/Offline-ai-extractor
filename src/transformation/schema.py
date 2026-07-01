"""JSON Schema loading and validation utilities."""
from __future__ import annotations

import json
from pathlib import Path

import jsonschema

VALID_SCHEMA_NAMES = ("invoice", "receipt", "resume", "generic")


class SchemaRegistry:
    """Loads and caches JSON Schemas from the `schemas/` directory."""

    def __init__(self, schemas_dir: Path) -> None:
        self._schemas_dir = schemas_dir
        self._cache: dict[str, dict] = {}

    def get_schema(self, schema_name: str) -> dict:
        if schema_name not in VALID_SCHEMA_NAMES:
            raise ValueError(
                f"Unknown schema '{schema_name}'. Valid options: {VALID_SCHEMA_NAMES}"
            )
        if schema_name not in self._cache:
            path = self._schemas_dir / f"{schema_name}.json"
            with open(path, "r", encoding="utf-8") as fh:
                self._cache[schema_name] = json.load(fh)
        return self._cache[schema_name]

    def list_schema_names(self) -> tuple[str, ...]:
        return VALID_SCHEMA_NAMES


def validate_against_schema(data: dict, schema: dict) -> list[str]:
    """Validate `data` against a JSON Schema; return a list of human-readable
    error messages (empty list = valid)."""
    validator = jsonschema.Draft7Validator(schema)
    errors = sorted(validator.iter_errors(data), key=lambda e: list(e.path))
    messages = []
    for err in errors:
        path = ".".join(str(p) for p in err.path) or "<root>"
        messages.append(f"{path}: {err.message}")
    return messages
