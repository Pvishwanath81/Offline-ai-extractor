"""Integration-style tests for the pipeline, using mocks for Ollama and ingestion."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.db.database import Database
from src.ingestion.base import IngestionResult
from src.pipeline import DocumentPipeline, PipelineResult
from src.transformation.extractor import ExtractionResult


@pytest.fixture
def tmp_db(tmp_path: Path) -> Database:
    db = Database(tmp_path / "test.db")
    yield db
    db.close()


@pytest.fixture
def mock_config(tmp_path: Path):
    """Minimal config-like object for testing."""
    cfg = MagicMock()
    cfg.paths.uploads_dir = tmp_path / "uploads"
    cfg.paths.schemas_dir = Path("schemas")
    cfg.paths.db_path = tmp_path / "test.db"
    cfg.ollama.model = "qwen2.5:3b"
    cfg.ollama.fallback_model = "qwen2.5:1.5b"
    cfg.ollama.host = "http://localhost:11434"
    cfg.ollama.temperature = 0.0
    cfg.ollama.num_ctx = 4096
    cfg.ollama.max_retries = 1
    cfg.ollama.timeout_seconds = 60
    cfg.whisper.binary_path = "whisper.cpp/main"
    cfg.whisper.model_path = "whisper.cpp/models/ggml-base.en.bin"
    cfg.whisper.language = "en"
    cfg.tesseract.cmd_path = "tesseract"
    cfg.tesseract.lang = "eng"
    cfg.processing.max_text_chars_for_llm = 6000
    cfg.processing.min_text_length = 5
    cfg.cache.enabled = True
    return cfg


def _make_pdf(path: Path, text: str = "INVOICE\nInvoice Number: INV-001\nTotal: $100.00") -> Path:
    """Create a minimal valid text file named .pdf (for path/extension detection only)."""
    p = path / "test_invoice.pdf"
    p.write_bytes(b"%PDF-1.4 test content")  # fake PDF bytes
    return p


@patch("src.pipeline.PdfIngestor.extract")
@patch("src.pipeline.StructuredExtractor.extract")
def test_pipeline_success_pdf(mock_extract, mock_ingest, tmp_db, mock_config, tmp_path):
    # Setup mock ingestion
    mock_ingest.return_value = IngestionResult(
        success=True,
        raw_text="INVOICE\nInvoice Number: INV-001\nVendor: Acme\nTotal: $100.00\nDate: 2024-01-01",
        source_type="pdf",
        page_count=1,
    )
    # Setup mock LLM extraction
    mock_extract.return_value = ExtractionResult(
        success=True,
        json_data={
            "invoice_number": "INV-001",
            "invoice_date": "2024-01-01",
            "vendor_name": "Acme",
            "total_amount": 100.0,
            "line_items": [],
        },
        validation_errors=[],
        model_used="qwen2.5:3b",
        inference_seconds=1.5,
        attempts=1,
    )

    pipeline = DocumentPipeline(config=mock_config, db=tmp_db)
    pdf_path = _make_pdf(tmp_path)

    result = pipeline.process_file(pdf_path)

    assert result.success
    assert result.source_type == "pdf"
    assert result.doc_type == "invoice"
    assert result.json_result["invoice_number"] == "INV-001"
    assert result.extraction_id is not None


@patch("src.pipeline.PdfIngestor.extract")
def test_pipeline_fails_gracefully_on_ingestion_error(mock_ingest, tmp_db, mock_config, tmp_path):
    mock_ingest.return_value = IngestionResult(
        success=False,
        raw_text="",
        source_type="pdf",
        error_message="Corrupted PDF",
    )

    pipeline = DocumentPipeline(config=mock_config, db=tmp_db)
    pdf_path = _make_pdf(tmp_path)
    result = pipeline.process_file(pdf_path)

    assert not result.success
    assert "Corrupted PDF" in (result.error_message or "")


@patch("src.pipeline.PdfIngestor.extract")
@patch("src.pipeline.StructuredExtractor.extract")
def test_pipeline_cache_hit(mock_extract, mock_ingest, tmp_db, mock_config, tmp_path):
    """Second call with same file content should be a cache hit (no LLM call)."""
    mock_ingest.return_value = IngestionResult(
        success=True,
        raw_text="INVOICE\nInvoice Number: INV-002\nVendor: Beta Corp\nTotal: $200.00\nDate: 2024-02-01",
        source_type="pdf",
    )
    mock_extract.return_value = ExtractionResult(
        success=True,
        json_data={"invoice_number": "INV-002", "invoice_date": "2024-02-01",
                   "vendor_name": "Beta Corp", "total_amount": 200.0, "line_items": []},
        validation_errors=[],
        model_used="qwen2.5:3b",
        inference_seconds=2.0,
        attempts=1,
    )

    pipeline = DocumentPipeline(config=mock_config, db=tmp_db)
    pdf_path = _make_pdf(tmp_path)

    # First call — cache miss
    r1 = pipeline.process_file(pdf_path)
    assert not r1.cache_hit
    assert mock_extract.call_count == 1

    # Second call with same file — cache hit, extractor should NOT be called again
    r2 = pipeline.process_file(pdf_path)
    assert r2.cache_hit
    assert mock_extract.call_count == 1  # still 1, not 2


def test_pipeline_rejects_unknown_extension(tmp_db, mock_config, tmp_path):
    unknown_file = tmp_path / "file.xyz"
    unknown_file.write_text("hello")
    pipeline = DocumentPipeline(config=mock_config, db=tmp_db)
    result = pipeline.process_file(unknown_file)
    assert not result.success
    assert "Unsupported" in (result.error_message or "")


def test_pipeline_rejects_too_short_text(tmp_db, mock_config, tmp_path):
    with patch("src.pipeline.PdfIngestor.extract") as mock_ingest:
        mock_ingest.return_value = IngestionResult(
            success=True, raw_text="ok", source_type="pdf"
        )
        pipeline = DocumentPipeline(config=mock_config, db=tmp_db)
        pdf_path = _make_pdf(tmp_path)
        result = pipeline.process_file(pdf_path)
        assert not result.success
        assert "too short" in (result.error_message or "").lower()
