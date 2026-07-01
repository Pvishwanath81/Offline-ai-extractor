"""Dataclasses representing rows in the SQLite database."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass
class ExtractionRecord:
    """One processed document — stored in the `extractions` table."""
    id: int | None
    file_name: str
    file_hash: str
    file_size_bytes: int
    source_type: str          # pdf | image | audio | video
    doc_type: str             # invoice | receipt | resume | generic
    schema_name: str
    model_used: str
    raw_text: str
    json_result: dict
    validation_errors: list[str]
    success: bool
    inference_seconds: float
    total_seconds: float
    cpu_percent: float
    ram_used_mb: float
    attempts: int
    cache_hit: bool
    error_message: str | None
    created_at: datetime = field(default_factory=datetime.utcnow)

    # ── serialisation helpers ────────────────────────────────────────────────

    def json_result_str(self) -> str:
        return json.dumps(self.json_result, ensure_ascii=False, indent=2)

    def validation_errors_str(self) -> str:
        return json.dumps(self.validation_errors)

    @classmethod
    def from_row(cls, row: dict) -> "ExtractionRecord":
        return cls(
            id=row["id"],
            file_name=row["file_name"],
            file_hash=row["file_hash"],
            file_size_bytes=row["file_size_bytes"],
            source_type=row["source_type"],
            doc_type=row["doc_type"],
            schema_name=row["schema_name"],
            model_used=row["model_used"],
            raw_text=row["raw_text"],
            json_result=json.loads(row["json_result"] or "{}"),
            validation_errors=json.loads(row["validation_errors"] or "[]"),
            success=bool(row["success"]),
            inference_seconds=float(row["inference_seconds"] or 0),
            total_seconds=float(row["total_seconds"] or 0),
            cpu_percent=float(row["cpu_percent"] or 0),
            ram_used_mb=float(row["ram_used_mb"] or 0),
            attempts=int(row["attempts"] or 0),
            cache_hit=bool(row["cache_hit"]),
            error_message=row["error_message"],
            created_at=datetime.fromisoformat(row["created_at"])
            if isinstance(row["created_at"], str)
            else row["created_at"],
        )


@dataclass
class CacheEntry:
    """Cached LLM result keyed by content-hash + model + schema."""
    cache_key: str
    file_hash: str
    schema_name: str
    model_used: str
    json_result: str        # raw JSON string
    created_at: datetime = field(default_factory=datetime.utcnow)


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0
    total_entries: int = 0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0
