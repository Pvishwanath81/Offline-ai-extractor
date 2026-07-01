"""Export helpers: flatten ExtractionRecord lists to CSV or JSON for download."""
from __future__ import annotations

import csv
import io
import json
from typing import Any

from src.db.models import ExtractionRecord


def records_to_json_bytes(records: list[ExtractionRecord]) -> bytes:
    """Serialise a list of extraction records to a pretty JSON bytes object."""
    data = [
        {
            "id": r.id,
            "file_name": r.file_name,
            "file_hash": r.file_hash,
            "source_type": r.source_type,
            "doc_type": r.doc_type,
            "schema_name": r.schema_name,
            "model_used": r.model_used,
            "success": r.success,
            "cache_hit": r.cache_hit,
            "inference_seconds": r.inference_seconds,
            "total_seconds": r.total_seconds,
            "cpu_percent": r.cpu_percent,
            "ram_used_mb": r.ram_used_mb,
            "created_at": r.created_at.isoformat(),
            "json_result": r.json_result,
            "validation_errors": r.validation_errors,
            "error_message": r.error_message,
        }
        for r in records
    ]
    return json.dumps(data, indent=2, ensure_ascii=False).encode("utf-8")


def single_record_json_bytes(record: ExtractionRecord) -> bytes:
    """Export just the extracted JSON result for a single record."""
    return json.dumps(record.json_result, indent=2, ensure_ascii=False).encode("utf-8")


def records_to_csv_bytes(records: list[ExtractionRecord]) -> bytes:
    """Flatten extraction records to CSV (one row per record, JSON flattened
    to a single quoted string column)."""
    if not records:
        return b""

    buf = io.StringIO()
    fieldnames = [
        "id", "file_name", "file_hash", "source_type", "doc_type",
        "schema_name", "model_used", "success", "cache_hit",
        "inference_seconds", "total_seconds", "cpu_percent", "ram_used_mb",
        "attempts", "created_at", "error_message", "json_result_summary",
    ]
    writer = csv.DictWriter(buf, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()

    for r in records:
        # Provide a 200-char summary of the JSON to avoid huge cells
        json_str = json.dumps(r.json_result, ensure_ascii=False)
        summary = json_str[:200] + ("…" if len(json_str) > 200 else "")
        writer.writerow(
            {
                "id": r.id,
                "file_name": r.file_name,
                "file_hash": r.file_hash[:12] + "…",
                "source_type": r.source_type,
                "doc_type": r.doc_type,
                "schema_name": r.schema_name,
                "model_used": r.model_used,
                "success": r.success,
                "cache_hit": r.cache_hit,
                "inference_seconds": round(r.inference_seconds, 3),
                "total_seconds": round(r.total_seconds, 3),
                "cpu_percent": round(r.cpu_percent, 2),
                "ram_used_mb": round(r.ram_used_mb, 2),
                "attempts": r.attempts,
                "created_at": r.created_at.isoformat(),
                "error_message": r.error_message or "",
                "json_result_summary": summary,
            }
        )

    return buf.getvalue().encode("utf-8")
