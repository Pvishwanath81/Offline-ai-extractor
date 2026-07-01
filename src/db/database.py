"""SQLite storage layer: schema creation, CRUD, cache, and search/filter queries.

Design principles:
  - Uses the standard-library `sqlite3` module (zero extra dependencies).
  - All connections use `row_factory = sqlite3.Row` for dict-like access.
  - WAL journal mode for better concurrent read performance.
  - Parameterised queries throughout (no string interpolation into SQL).
  - Thread-safe via `check_same_thread=False` + explicit serialisation at the
    application level (Streamlit runs in a single process, no true concurrent
    writers).
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

from src.db.models import CacheEntry, CacheStats, ExtractionRecord
from src.utils.logger import get_logger

logger = get_logger("db.database")

DDL = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS extractions (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    file_name         TEXT    NOT NULL,
    file_hash         TEXT    NOT NULL,
    file_size_bytes   INTEGER NOT NULL DEFAULT 0,
    source_type       TEXT    NOT NULL,
    doc_type          TEXT    NOT NULL,
    schema_name       TEXT    NOT NULL,
    model_used        TEXT    NOT NULL,
    raw_text          TEXT    NOT NULL DEFAULT '',
    json_result       TEXT    NOT NULL DEFAULT '{}',
    validation_errors TEXT    NOT NULL DEFAULT '[]',
    success           INTEGER NOT NULL DEFAULT 0,
    inference_seconds REAL    NOT NULL DEFAULT 0,
    total_seconds     REAL    NOT NULL DEFAULT 0,
    cpu_percent       REAL    NOT NULL DEFAULT 0,
    ram_used_mb       REAL    NOT NULL DEFAULT 0,
    attempts          INTEGER NOT NULL DEFAULT 0,
    cache_hit         INTEGER NOT NULL DEFAULT 0,
    error_message     TEXT,
    created_at        TEXT    NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_extractions_hash      ON extractions(file_hash);
CREATE INDEX IF NOT EXISTS idx_extractions_doc_type  ON extractions(doc_type);
CREATE INDEX IF NOT EXISTS idx_extractions_created   ON extractions(created_at);

CREATE TABLE IF NOT EXISTS result_cache (
    cache_key   TEXT PRIMARY KEY,
    file_hash   TEXT NOT NULL,
    schema_name TEXT NOT NULL,
    model_used  TEXT NOT NULL,
    json_result TEXT NOT NULL,
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS processing_history (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    extraction_id   INTEGER NOT NULL REFERENCES extractions(id) ON DELETE CASCADE,
    stage           TEXT    NOT NULL,
    elapsed_seconds REAL    NOT NULL,
    recorded_at     TEXT    NOT NULL
);
"""


class Database:
    """All interactions with the local SQLite database."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()
        logger.info("SQLite database opened at %s", db_path)

    # ── Schema init ─────────────────────────────────────────────────────────

    def _init_schema(self) -> None:
        with self._conn:
            for statement in DDL.strip().split(";"):
                stmt = statement.strip()
                if stmt:
                    self._conn.execute(stmt)

    # ── Extractions ─────────────────────────────────────────────────────────

    def save_extraction(self, rec: ExtractionRecord) -> int:
        """Insert a new extraction record and return its auto-incremented id."""
        sql = """
        INSERT INTO extractions (
            file_name, file_hash, file_size_bytes, source_type, doc_type,
            schema_name, model_used, raw_text, json_result, validation_errors,
            success, inference_seconds, total_seconds, cpu_percent, ram_used_mb,
            attempts, cache_hit, error_message, created_at
        ) VALUES (
            :file_name, :file_hash, :file_size_bytes, :source_type, :doc_type,
            :schema_name, :model_used, :raw_text, :json_result, :validation_errors,
            :success, :inference_seconds, :total_seconds, :cpu_percent, :ram_used_mb,
            :attempts, :cache_hit, :error_message, :created_at
        )
        """
        params = {
            "file_name": rec.file_name,
            "file_hash": rec.file_hash,
            "file_size_bytes": rec.file_size_bytes,
            "source_type": rec.source_type,
            "doc_type": rec.doc_type,
            "schema_name": rec.schema_name,
            "model_used": rec.model_used,
            "raw_text": rec.raw_text,
            "json_result": rec.json_result_str(),
            "validation_errors": rec.validation_errors_str(),
            "success": int(rec.success),
            "inference_seconds": rec.inference_seconds,
            "total_seconds": rec.total_seconds,
            "cpu_percent": rec.cpu_percent,
            "ram_used_mb": rec.ram_used_mb,
            "attempts": rec.attempts,
            "cache_hit": int(rec.cache_hit),
            "error_message": rec.error_message,
            "created_at": rec.created_at.isoformat(),
        }
        with self._conn:
            cursor = self._conn.execute(sql, params)
        row_id = cursor.lastrowid
        logger.debug("Saved extraction id=%s for file=%s", row_id, rec.file_name)
        return row_id

    def get_extraction(self, extraction_id: int) -> ExtractionRecord | None:
        row = self._conn.execute(
            "SELECT * FROM extractions WHERE id = ?", (extraction_id,)
        ).fetchone()
        return ExtractionRecord.from_row(dict(row)) if row else None

    def list_extractions(
        self,
        doc_type: str | None = None,
        source_type: str | None = None,
        search_text: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        success_only: bool = False,
        limit: int = 500,
        offset: int = 0,
    ) -> list[ExtractionRecord]:
        """Flexible query with optional filters. Returns records newest-first."""
        conditions: list[str] = []
        params: list[Any] = []

        if doc_type:
            conditions.append("doc_type = ?")
            params.append(doc_type)
        if source_type:
            conditions.append("source_type = ?")
            params.append(source_type)
        if search_text:
            conditions.append(
                "(file_name LIKE ? OR json_result LIKE ? OR raw_text LIKE ?)"
            )
            like = f"%{search_text}%"
            params.extend([like, like, like])
        if date_from:
            conditions.append("created_at >= ?")
            params.append(date_from)
        if date_to:
            conditions.append("created_at <= ?")
            params.append(date_to + "T23:59:59")
        if success_only:
            conditions.append("success = 1")

        where = ("WHERE " + " AND ".join(conditions)) if conditions else ""
        sql = f"""
            SELECT * FROM extractions {where}
            ORDER BY created_at DESC
            LIMIT ? OFFSET ?
        """
        params.extend([limit, offset])
        rows = self._conn.execute(sql, params).fetchall()
        return [ExtractionRecord.from_row(dict(r)) for r in rows]

    def count_extractions(self) -> int:
        return self._conn.execute("SELECT COUNT(*) FROM extractions").fetchone()[0]

    def delete_extraction(self, extraction_id: int) -> None:
        with self._conn:
            self._conn.execute("DELETE FROM extractions WHERE id = ?", (extraction_id,))
        logger.info("Deleted extraction id=%s", extraction_id)

    # ── Cache ────────────────────────────────────────────────────────────────

    def cache_get(self, cache_key: str) -> dict | None:
        """Return cached JSON dict if present, else None."""
        row = self._conn.execute(
            "SELECT json_result FROM result_cache WHERE cache_key = ?", (cache_key,)
        ).fetchone()
        if row:
            try:
                return json.loads(row[0])
            except json.JSONDecodeError:
                return None
        return None

    def cache_set(self, entry: CacheEntry) -> None:
        sql = """
        INSERT OR REPLACE INTO result_cache
            (cache_key, file_hash, schema_name, model_used, json_result, created_at)
        VALUES (?, ?, ?, ?, ?, ?)
        """
        with self._conn:
            self._conn.execute(
                sql,
                (
                    entry.cache_key,
                    entry.file_hash,
                    entry.schema_name,
                    entry.model_used,
                    entry.json_result,
                    entry.created_at.isoformat(),
                ),
            )

    def cache_stats(self) -> CacheStats:
        total = self._conn.execute(
            "SELECT COUNT(*) FROM result_cache"
        ).fetchone()[0]
        hits = self._conn.execute(
            "SELECT COUNT(*) FROM extractions WHERE cache_hit = 1"
        ).fetchone()[0]
        misses = self._conn.execute(
            "SELECT COUNT(*) FROM extractions WHERE cache_hit = 0"
        ).fetchone()[0]
        return CacheStats(hits=hits, misses=misses, total_entries=total)

    def clear_cache(self) -> int:
        with self._conn:
            n = self._conn.execute("DELETE FROM result_cache").rowcount
        logger.info("Cleared %s cache entries", n)
        return n

    # ── Processing history ───────────────────────────────────────────────────

    def save_stage_timings(
        self, extraction_id: int, stage_timings: dict[str, float]
    ) -> None:
        rows = [
            (extraction_id, stage, elapsed, datetime.utcnow().isoformat())
            for stage, elapsed in stage_timings.items()
        ]
        with self._conn:
            self._conn.executemany(
                "INSERT INTO processing_history (extraction_id, stage, elapsed_seconds, recorded_at) "
                "VALUES (?, ?, ?, ?)",
                rows,
            )

    def get_stage_timings(self, extraction_id: int) -> list[dict]:
        rows = self._conn.execute(
            "SELECT stage, elapsed_seconds FROM processing_history WHERE extraction_id = ? ORDER BY rowid",
            (extraction_id,),
        ).fetchall()
        return [{"stage": r[0], "elapsed_seconds": r[1]} for r in rows]

    # ── Aggregate stats for dashboard ────────────────────────────────────────

    def aggregate_stats(self) -> dict:
        row = self._conn.execute("""
            SELECT
                COUNT(*)                          AS total,
                SUM(success)                      AS total_success,
                COUNT(*) - SUM(success)           AS total_failure,
                AVG(total_seconds)                AS avg_total_secs,
                AVG(inference_seconds)            AS avg_inference_secs,
                AVG(cpu_percent)                  AS avg_cpu,
                AVG(ram_used_mb)                  AS avg_ram_mb,
                SUM(cache_hit)                    AS cache_hits
            FROM extractions
        """).fetchone()
        doc_type_counts = self._conn.execute("""
            SELECT doc_type, COUNT(*) as cnt
            FROM extractions GROUP BY doc_type ORDER BY cnt DESC
        """).fetchall()
        source_type_counts = self._conn.execute("""
            SELECT source_type, COUNT(*) as cnt
            FROM extractions GROUP BY source_type ORDER BY cnt DESC
        """).fetchall()
        return {
            "total": row[0] or 0,
            "total_success": row[1] or 0,
            "total_failure": row[2] or 0,
            "avg_total_secs": round(row[3] or 0, 3),
            "avg_inference_secs": round(row[4] or 0, 3),
            "avg_cpu": round(row[5] or 0, 2),
            "avg_ram_mb": round(row[6] or 0, 2),
            "cache_hits": row[7] or 0,
            "doc_type_counts": {r[0]: r[1] for r in doc_type_counts},
            "source_type_counts": {r[0]: r[1] for r in source_type_counts},
        }

    # ── Raw SQL for browser tab ───────────────────────────────────────────────

    def run_safe_query(self, sql: str) -> tuple[list[str], list[tuple]]:
        """Execute a user-supplied read-only SQL query and return (columns, rows).
        Raises ValueError if the statement is not a SELECT."""
        stripped = sql.strip().upper()
        if not stripped.startswith("SELECT") and not stripped.startswith("PRAGMA"):
            raise ValueError("Only SELECT and PRAGMA statements are permitted.")
        cursor = self._conn.execute(sql)
        cols = [d[0] for d in cursor.description] if cursor.description else []
        rows = cursor.fetchall()
        return cols, [tuple(r) for r in rows]

    def close(self) -> None:
        self._conn.close()
