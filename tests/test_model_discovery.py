"""Tests for model discovery (ollama_client) and active_model pipeline override."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from src.transformation.ollama_client import LocalModel, discover_models


# ── discover_models ───────────────────────────────────────────────────────────

def _mock_tags_response(models_payload: list[dict]):
    """Return a mock requests.Response whose .json() gives the Ollama tags payload."""
    resp = MagicMock()
    resp.raise_for_status.return_value = None
    resp.json.return_value = {"models": models_payload}
    return resp


@patch("src.transformation.ollama_client.requests.get")
def test_discover_models_returns_sorted_list(mock_get):
    mock_get.return_value = _mock_tags_response([
        {"name": "qwen2.5:3b", "size": 2_000_000_000,
         "details": {"parameter_size": "3B", "quantization_level": "Q4_K_M", "family": "qwen2"}},
        {"name": "llama3.2:1b", "size": 800_000_000,
         "details": {"parameter_size": "1B", "quantization_level": "Q8_0", "family": "llama"}},
    ])
    models = discover_models("http://localhost:11434")
    assert len(models) == 2
    # Sorted by name: llama < qwen
    assert models[0].name == "llama3.2:1b"
    assert models[1].name == "qwen2.5:3b"


@patch("src.transformation.ollama_client.requests.get")
def test_discover_models_parses_metadata(mock_get):
    mock_get.return_value = _mock_tags_response([
        {"name": "qwen2.5:3b", "size": 2_147_483_648,
         "details": {"parameter_size": "3.1B", "quantization_level": "Q4_K_M", "family": "qwen2"}},
    ])
    models = discover_models("http://localhost:11434")
    m = models[0]
    assert m.name == "qwen2.5:3b"
    assert m.size_gb == pytest.approx(2.0, abs=0.1)
    assert m.parameter_size == "3.1B"
    assert m.quantization == "Q4_K_M"
    assert m.family == "qwen2"


@patch("src.transformation.ollama_client.requests.get")
def test_discover_models_returns_empty_on_server_error(mock_get):
    import requests as req_lib
    mock_get.side_effect = req_lib.ConnectionError("refused")
    models = discover_models("http://localhost:11434")
    assert models == []


@patch("src.transformation.ollama_client.requests.get")
def test_discover_models_returns_empty_when_no_models(mock_get):
    mock_get.return_value = _mock_tags_response([])
    models = discover_models("http://localhost:11434")
    assert models == []


@patch("src.transformation.ollama_client.requests.get")
def test_discover_models_skips_entries_without_name(mock_get):
    mock_get.return_value = _mock_tags_response([
        {"name": "", "size": 0, "details": {}},
        {"name": "phi3:mini", "size": 1_000_000_000, "details": {}},
    ])
    models = discover_models("http://localhost:11434")
    assert len(models) == 1
    assert models[0].name == "phi3:mini"


# ── LocalModel.display_label ──────────────────────────────────────────────────

def test_display_label_full():
    m = LocalModel(name="qwen2.5:3b", size_gb=2.0, parameter_size="3.1B", quantization="Q4_K_M")
    label = m.display_label
    assert "qwen2.5:3b" in label
    assert "3.1B" in label
    assert "Q4_K_M" in label
    assert "2.0 GB" in label


def test_display_label_minimal():
    m = LocalModel(name="my-model:latest")
    assert m.display_label == "my-model:latest"


# ── active_model flows through the pipeline ───────────────────────────────────

@patch("src.pipeline.PdfIngestor.extract")
@patch("src.pipeline.StructuredExtractor.extract")
def test_active_model_passed_to_extractor(mock_extract, mock_ingest, tmp_path):
    """active_model from the UI should reach StructuredExtractor.extract()."""
    from src.db.database import Database
    from src.ingestion.base import IngestionResult
    from src.pipeline import DocumentPipeline
    from src.transformation.extractor import ExtractionResult

    mock_ingest.return_value = IngestionResult(
        success=True,
        raw_text="INVOICE Number INV-999 Vendor Corp Total $50.00 Date 2024-01-01",
        source_type="pdf",
    )
    mock_extract.return_value = ExtractionResult(
        success=True,
        json_data={"invoice_number": "INV-999", "invoice_date": "2024-01-01",
                   "vendor_name": "Vendor Corp", "total_amount": 50.0, "line_items": []},
        validation_errors=[],
        model_used="phi3:mini",
        inference_seconds=0.5,
        attempts=1,
    )

    cfg = MagicMock()
    cfg.paths.uploads_dir = tmp_path
    cfg.paths.schemas_dir = __import__("pathlib").Path("schemas")
    cfg.paths.db_path = tmp_path / "t.db"
    cfg.ollama.model = "qwen2.5:3b"
    cfg.ollama.fallback_model = "qwen2.5:1.5b"
    cfg.ollama.host = "http://localhost:11434"
    cfg.ollama.temperature = 0.0
    cfg.ollama.num_ctx = 4096
    cfg.ollama.max_retries = 1
    cfg.ollama.timeout_seconds = 60
    cfg.whisper.binary_path = "nope"
    cfg.whisper.model_path = "nope"
    cfg.whisper.language = "en"
    cfg.tesseract.cmd_path = "tesseract"
    cfg.tesseract.lang = "eng"
    cfg.processing.max_text_chars_for_llm = 6000
    cfg.processing.min_text_length = 5
    cfg.cache.enabled = False  # disable cache so extractor is always called

    db = Database(tmp_path / "t.db")
    pipeline = DocumentPipeline(config=cfg, db=db)

    pdf = tmp_path / "inv.pdf"
    pdf.write_bytes(b"%PDF fake")

    result = pipeline.process_file(pdf, active_model="phi3:mini")

    # Verify the keyword arg reached the extractor
    assert mock_extract.called
    call_kwargs = mock_extract.call_args
    assert call_kwargs.kwargs.get("active_model") == "phi3:mini"

    # Verify result records the model that was actually used
    assert result.model_used == "phi3:mini"
    db.close()


@patch("src.pipeline.PdfIngestor.extract")
@patch("src.pipeline.StructuredExtractor.extract")
def test_active_model_used_in_cache_key(mock_extract, mock_ingest, tmp_path):
    """Identical files processed with different active_model values must NOT
    share cache entries."""
    from src.db.database import Database
    from src.ingestion.base import IngestionResult
    from src.pipeline import DocumentPipeline
    from src.transformation.extractor import ExtractionResult

    def _make_result(model):
        return ExtractionResult(
            success=True,
            json_data={"invoice_number": "INV-1", "invoice_date": "2024-01-01",
                       "vendor_name": "X", "total_amount": 1.0, "line_items": []},
            validation_errors=[],
            model_used=model,
            inference_seconds=0.1,
            attempts=1,
        )

    mock_ingest.return_value = IngestionResult(
        success=True,
        raw_text="INVOICE Number INV-1 Vendor X Total $1.00 Date 2024-01-01",
        source_type="pdf",
    )

    cfg = MagicMock()
    cfg.paths.uploads_dir = tmp_path
    cfg.paths.schemas_dir = __import__("pathlib").Path("schemas")
    cfg.paths.db_path = tmp_path / "t2.db"
    cfg.ollama.model = "qwen2.5:3b"
    cfg.ollama.fallback_model = "qwen2.5:1.5b"
    cfg.ollama.host = "http://localhost:11434"
    cfg.ollama.temperature = 0.0
    cfg.ollama.num_ctx = 4096
    cfg.ollama.max_retries = 1
    cfg.ollama.timeout_seconds = 60
    cfg.whisper.binary_path = "nope"
    cfg.whisper.model_path = "nope"
    cfg.whisper.language = "en"
    cfg.tesseract.cmd_path = "tesseract"
    cfg.tesseract.lang = "eng"
    cfg.processing.max_text_chars_for_llm = 6000
    cfg.processing.min_text_length = 5
    cfg.cache.enabled = True

    db = Database(tmp_path / "t2.db")
    pipeline = DocumentPipeline(config=cfg, db=db)

    pdf = tmp_path / "inv2.pdf"
    pdf.write_bytes(b"%PDF fake2")

    mock_extract.return_value = _make_result("model-A")
    r1 = pipeline.process_file(pdf, active_model="model-A")
    assert not r1.cache_hit

    # Same file, different model → must NOT be a cache hit
    mock_extract.return_value = _make_result("model-B")
    r2 = pipeline.process_file(pdf, active_model="model-B")
    assert not r2.cache_hit, "Different model should produce a cache miss"

    # Same file, same model again → must BE a cache hit
    r3 = pipeline.process_file(pdf, active_model="model-A")
    assert r3.cache_hit, "Same file + same model should hit the cache"

    db.close()
