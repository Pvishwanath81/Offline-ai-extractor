"""Tests for src/db/database.py — all run against a temporary in-memory DB."""
import json
import tempfile
from datetime import datetime
from pathlib import Path

import pytest

from src.db.database import Database
from src.db.models import CacheEntry, ExtractionRecord


@pytest.fixture
def tmp_db(tmp_path: Path) -> Database:
    db = Database(tmp_path / "test.db")
    yield db
    db.close()


def _make_record(**overrides) -> ExtractionRecord:
    defaults = dict(
        id=None,
        file_name="test.pdf",
        file_hash="abc123",
        file_size_bytes=1024,
        source_type="pdf",
        doc_type="invoice",
        schema_name="invoice",
        model_used="qwen2.5:3b",
        raw_text="Invoice number 001",
        json_result={"invoice_number": "001", "total_amount": 100.0},
        validation_errors=[],
        success=True,
        inference_seconds=2.5,
        total_seconds=3.1,
        cpu_percent=45.0,
        ram_used_mb=512.0,
        attempts=1,
        cache_hit=False,
        error_message=None,
        created_at=datetime.utcnow(),
    )
    defaults.update(overrides)
    return ExtractionRecord(**defaults)


# ── Save & retrieve ───────────────────────────────────────────────────────────

def test_save_and_get_extraction(tmp_db):
    rec = _make_record()
    row_id = tmp_db.save_extraction(rec)
    assert row_id > 0

    fetched = tmp_db.get_extraction(row_id)
    assert fetched is not None
    assert fetched.file_name == "test.pdf"
    assert fetched.json_result["invoice_number"] == "001"
    assert fetched.success is True


def test_get_nonexistent_returns_none(tmp_db):
    assert tmp_db.get_extraction(9999) is None


def test_count_extractions(tmp_db):
    assert tmp_db.count_extractions() == 0
    tmp_db.save_extraction(_make_record())
    assert tmp_db.count_extractions() == 1
    tmp_db.save_extraction(_make_record())
    assert tmp_db.count_extractions() == 2


def test_delete_extraction(tmp_db):
    row_id = tmp_db.save_extraction(_make_record())
    tmp_db.delete_extraction(row_id)
    assert tmp_db.get_extraction(row_id) is None


# ── List / filter ─────────────────────────────────────────────────────────────

def test_list_all(tmp_db):
    tmp_db.save_extraction(_make_record(doc_type="invoice"))
    tmp_db.save_extraction(_make_record(doc_type="receipt"))
    records = tmp_db.list_extractions()
    assert len(records) == 2


def test_filter_by_doc_type(tmp_db):
    tmp_db.save_extraction(_make_record(doc_type="invoice"))
    tmp_db.save_extraction(_make_record(doc_type="receipt"))
    invoices = tmp_db.list_extractions(doc_type="invoice")
    assert len(invoices) == 1
    assert invoices[0].doc_type == "invoice"


def test_filter_success_only(tmp_db):
    tmp_db.save_extraction(_make_record(success=True))
    tmp_db.save_extraction(_make_record(success=False))
    results = tmp_db.list_extractions(success_only=True)
    assert all(r.success for r in results)


def test_search_text(tmp_db):
    tmp_db.save_extraction(_make_record(file_name="report.pdf"))
    tmp_db.save_extraction(_make_record(file_name="invoice_q3.pdf"))
    results = tmp_db.list_extractions(search_text="invoice")
    assert any("invoice" in r.file_name for r in results)


# ── Cache ─────────────────────────────────────────────────────────────────────

def test_cache_miss_returns_none(tmp_db):
    assert tmp_db.cache_get("nonexistent_key") is None


def test_cache_set_and_get(tmp_db):
    entry = CacheEntry(
        cache_key="testkey123",
        file_hash="abc",
        schema_name="invoice",
        model_used="qwen2.5:3b",
        json_result=json.dumps({"total_amount": 99.99}),
        created_at=datetime.utcnow(),
    )
    tmp_db.cache_set(entry)
    result = tmp_db.cache_get("testkey123")
    assert result is not None
    assert result["total_amount"] == 99.99


def test_cache_overwrite_on_duplicate_key(tmp_db):
    for val in [10, 20]:
        entry = CacheEntry(
            cache_key="same_key",
            file_hash="abc",
            schema_name="invoice",
            model_used="qwen2.5:3b",
            json_result=json.dumps({"total_amount": val}),
            created_at=datetime.utcnow(),
        )
        tmp_db.cache_set(entry)
    result = tmp_db.cache_get("same_key")
    assert result["total_amount"] == 20  # last write wins


def test_clear_cache(tmp_db):
    for i in range(3):
        tmp_db.cache_set(CacheEntry(
            cache_key=f"key_{i}", file_hash="x", schema_name="generic",
            model_used="m", json_result="{}", created_at=datetime.utcnow()
        ))
    n = tmp_db.clear_cache()
    assert n == 3
    assert tmp_db.cache_get("key_0") is None


def test_cache_stats(tmp_db):
    tmp_db.save_extraction(_make_record(cache_hit=True))
    tmp_db.save_extraction(_make_record(cache_hit=False))
    tmp_db.cache_set(CacheEntry(
        cache_key="k1", file_hash="x", schema_name="invoice",
        model_used="m", json_result="{}", created_at=datetime.utcnow()
    ))
    stats = tmp_db.cache_stats()
    assert stats.hits == 1
    assert stats.misses == 1
    assert stats.total_entries == 1


# ── Stage timings ─────────────────────────────────────────────────────────────

def test_save_and_get_stage_timings(tmp_db):
    row_id = tmp_db.save_extraction(_make_record())
    timings = {"hashing": 0.001, "ingestion": 0.5, "llm_inference": 2.3}
    tmp_db.save_stage_timings(row_id, timings)
    result = tmp_db.get_stage_timings(row_id)
    assert len(result) == 3
    stage_names = {r["stage"] for r in result}
    assert "llm_inference" in stage_names


# ── Aggregate stats ───────────────────────────────────────────────────────────

def test_aggregate_stats_empty(tmp_db):
    stats = tmp_db.aggregate_stats()
    assert stats["total"] == 0


def test_aggregate_stats_populated(tmp_db):
    tmp_db.save_extraction(_make_record(doc_type="invoice", total_seconds=2.0, success=True))
    tmp_db.save_extraction(_make_record(doc_type="receipt", total_seconds=3.0, success=False))
    stats = tmp_db.aggregate_stats()
    assert stats["total"] == 2
    assert stats["total_success"] == 1
    assert stats["total_failure"] == 1
    assert "invoice" in stats["doc_type_counts"]


# ── Safe SQL ──────────────────────────────────────────────────────────────────

def test_safe_select_query(tmp_db):
    tmp_db.save_extraction(_make_record())
    cols, rows = tmp_db.run_safe_query("SELECT id, file_name FROM extractions")
    assert "id" in cols
    assert len(rows) == 1


def test_safe_query_blocks_insert(tmp_db):
    with pytest.raises(ValueError):
        tmp_db.run_safe_query("INSERT INTO extractions (file_name) VALUES ('x')")


def test_safe_query_blocks_drop(tmp_db):
    with pytest.raises(ValueError):
        tmp_db.run_safe_query("DROP TABLE extractions")
