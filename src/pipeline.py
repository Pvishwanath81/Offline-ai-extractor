"""End-to-end document processing pipeline.

Ties together: ingestion → cleaning → feature extraction → classification →
optional cache lookup → LLM extraction → validation → SQLite storage.

This module is the single entry point called by the Streamlit UI for every
document (single or batch). It is intentionally free of any UI logic so it
can also be exercised directly in tests or CLI scripts.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

from src.config import AppConfig
from src.db.database import Database
from src.db.models import CacheEntry, ExtractionRecord
from src.ingestion.audio_ingest import AudioIngestor
from src.ingestion.base import IngestionResult, detect_file_kind
from src.ingestion.image_ingest import ImageIngestor
from src.ingestion.pdf_ingest import PdfIngestor
from src.ingestion.video_ingest import VideoIngestor
from src.processing.cleaner import clean_text, truncate_for_llm
from src.processing.doc_classifier import classify_document
from src.processing.feature_extractor import ExtractedFeatures, extract_features
from src.transformation.extractor import ExtractionResult, StructuredExtractor
from src.transformation.ollama_client import OllamaClient
from src.transformation.schema import SchemaRegistry
from src.utils.hashing import cache_key, sha256_file
from src.utils.logger import get_logger
from src.utils.monitor import RunMetrics, snapshot_resources, timed_stage

logger = get_logger("pipeline")


@dataclass
class PipelineResult:
    """Complete output of running one file through the pipeline."""
    success: bool
    file_name: str
    file_hash: str = ""
    source_type: str = ""
    doc_type: str = ""
    schema_name: str = ""
    raw_text: str = ""
    cleaned_text: str = ""
    features: ExtractedFeatures | None = None
    json_result: dict = field(default_factory=dict)
    validation_errors: list[str] = field(default_factory=list)
    model_used: str = ""
    inference_seconds: float = 0.0
    total_seconds: float = 0.0
    cpu_percent: float = 0.0
    ram_used_mb: float = 0.0
    attempts: int = 0
    cache_hit: bool = False
    extraction_id: int | None = None
    error_message: str | None = None
    metrics: RunMetrics = field(default_factory=RunMetrics)


class DocumentPipeline:
    """Fully wired pipeline instance — create once per app session."""

    def __init__(self, config: AppConfig, db: Database) -> None:
        self._config = config
        self._db = db

        # --- Ingestion backends ---
        image_ingestor = ImageIngestor(
            tesseract_cmd_path=config.tesseract.cmd_path,
            lang=config.tesseract.lang,
        )
        audio_ingestor = AudioIngestor(
            binary_path=config.whisper.binary_path,
            model_path=config.whisper.model_path,
            language=config.whisper.language,
        )
        self._pdf_ingestor = PdfIngestor(ocr_fallback=image_ingestor.ocr_pil_image)
        self._image_ingestor = image_ingestor
        self._audio_ingestor = audio_ingestor
        self._video_ingestor = VideoIngestor(audio_ingestor=audio_ingestor)

        # --- Transformation ---
        ollama_client = OllamaClient(
            host=config.ollama.host,
            timeout_seconds=config.ollama.timeout_seconds,
        )
        schema_registry = SchemaRegistry(schemas_dir=config.paths.schemas_dir)
        self._extractor = StructuredExtractor(
            ollama_client=ollama_client,
            schema_registry=schema_registry,
            model=config.ollama.model,
            fallback_model=config.ollama.fallback_model,
            temperature=config.ollama.temperature,
            num_ctx=config.ollama.num_ctx,
            max_retries=config.ollama.max_retries,
        )
        self._ollama_client = ollama_client
        self._schema_registry = schema_registry

    # ── Public API ───────────────────────────────────────────────────────────

    def process_file(
        self,
        file_path: Path,
        force_schema: str | None = None,
        progress_cb: Callable[[str], None] | None = None,
        active_model: str | None = None,
    ) -> PipelineResult:
        """Process a single file through the full pipeline.

        Args:
            file_path:    Path to the uploaded file on disk.
            force_schema: If provided, skip auto-detection and use this schema.
            progress_cb:  Optional callable(status_message) called at each stage
                          so a UI can update a progress indicator.
            active_model: Model name selected by the user in the UI.  When set,
                          overrides the model in config.yaml for this run and is
                          used as part of the cache key so results are never
                          confused across models.
        """
        run_start = time.perf_counter()
        metrics = RunMetrics(start_snapshot=snapshot_resources())

        def _progress(msg: str) -> None:
            logger.debug("[pipeline] %s", msg)
            if progress_cb:
                progress_cb(msg)

        file_name = file_path.name
        _progress(f"Hashing {file_name}…")

        # ── 1. Hash ─────────────────────────────────────────────────────────
        with timed_stage(metrics, "hashing"):
            try:
                file_hash = sha256_file(file_path)
                file_size = file_path.stat().st_size
            except OSError as exc:
                return self._fail(file_name, f"Cannot read file: {exc}", metrics, run_start)

        # ── 2. Ingestion ────────────────────────────────────────────────────
        _progress("Detecting file type…")
        source_type = detect_file_kind(file_path)
        if source_type == "unknown":
            return self._fail(
                file_name, f"Unsupported file extension: {file_path.suffix}", metrics, run_start
            )

        _progress(f"Extracting text ({source_type})…")
        with timed_stage(metrics, "ingestion"):
            ingestion_result = self._run_ingestion(file_path, source_type)

        if not ingestion_result.success:
            return self._fail(
                file_name,
                ingestion_result.error_message or "Ingestion failed",
                metrics,
                run_start,
                source_type=source_type,
            )

        # ── 3. Text processing ───────────────────────────────────────────────
        _progress("Cleaning and normalising text…")
        with timed_stage(metrics, "cleaning"):
            cleaned = clean_text(ingestion_result.raw_text)

        if len(cleaned) < self._config.processing.min_text_length:
            return self._fail(
                file_name,
                f"Extracted text is too short ({len(cleaned)} chars) to process.",
                metrics,
                run_start,
                source_type=source_type,
            )

        _progress("Extracting features…")
        with timed_stage(metrics, "feature_extraction"):
            features = extract_features(cleaned)

        # ── 4. Classification ────────────────────────────────────────────────
        _progress("Classifying document type…")
        with timed_stage(metrics, "classification"):
            if force_schema and force_schema in self._schema_registry.list_schema_names():
                schema_name = force_schema
                doc_type = force_schema
            else:
                doc_type = classify_document(cleaned, features)
                schema_name = doc_type

        # ── 5. Cache lookup ──────────────────────────────────────────────────
        # Use the user-selected model (if any) for the cache key so hits
        # are never reused across different models.
        _model_for_cache = active_model or self._config.ollama.model
        ck = cache_key(file_hash, _model_for_cache, schema_name)
        cache_hit = False
        json_result: dict = {}
        extraction_res: ExtractionResult | None = None

        if self._config.cache.enabled:
            _progress("Checking cache…")
            cached = self._db.cache_get(ck)
            if cached is not None:
                cache_hit = True
                json_result = cached
                logger.info("Cache HIT for %s (schema=%s)", file_name, schema_name)
                _progress("Cache hit — skipping inference.")

        # ── 6. LLM extraction ────────────────────────────────────────────────
        if not cache_hit:
            _progress(f"Running local LLM extraction (schema={schema_name})…")
            truncated_text = truncate_for_llm(
                cleaned, self._config.processing.max_text_chars_for_llm
            )
            with timed_stage(metrics, "llm_inference"):
                extraction_res = self._extractor.extract(truncated_text, schema_name, active_model=active_model)

            if not extraction_res.success and not extraction_res.json_data:
                return self._fail(
                    file_name,
                    extraction_res.error_message or "LLM extraction failed",
                    metrics,
                    run_start,
                    source_type=source_type,
                    doc_type=doc_type,
                )

            json_result = extraction_res.json_data
            metrics.inference_seconds = extraction_res.inference_seconds

            # Store in cache
            if self._config.cache.enabled and extraction_res.success:
                import json as _json
                self._db.cache_set(
                    CacheEntry(
                        cache_key=ck,
                        file_hash=file_hash,
                        schema_name=schema_name,
                        model_used=extraction_res.model_used,
                        json_result=_json.dumps(json_result),
                        created_at=datetime.utcnow(),
                    )
                )

        # ── 7. Persist ───────────────────────────────────────────────────────
        _progress("Saving to database…")
        metrics.end_snapshot = snapshot_resources()
        total_seconds = time.perf_counter() - run_start
        metrics.total_seconds = total_seconds

        model_used = (
            extraction_res.model_used if extraction_res else (active_model or self._config.ollama.model)
        )
        inference_secs = (
            extraction_res.inference_seconds if extraction_res else 0.0
        )
        validation_errors = (
            extraction_res.validation_errors if extraction_res else []
        )
        success = (
            extraction_res.success if extraction_res else True
        ) if not cache_hit else True

        rec = ExtractionRecord(
            id=None,
            file_name=file_name,
            file_hash=file_hash,
            file_size_bytes=file_size,
            source_type=source_type,
            doc_type=doc_type,
            schema_name=schema_name,
            model_used=model_used,
            raw_text=ingestion_result.raw_text,
            json_result=json_result,
            validation_errors=validation_errors,
            success=success,
            inference_seconds=inference_secs,
            total_seconds=total_seconds,
            cpu_percent=metrics.end_snapshot.cpu_percent,
            ram_used_mb=metrics.end_snapshot.ram_used_mb,
            attempts=extraction_res.attempts if extraction_res else 0,
            cache_hit=cache_hit,
            error_message=extraction_res.error_message if extraction_res else None,
            created_at=datetime.utcnow(),
        )

        extraction_id = self._db.save_extraction(rec)
        stage_dict = {s.name: s.seconds for s in metrics.stage_timings}
        self._db.save_stage_timings(extraction_id, stage_dict)

        _progress("Done ✓")
        return PipelineResult(
            success=success,
            file_name=file_name,
            file_hash=file_hash,
            source_type=source_type,
            doc_type=doc_type,
            schema_name=schema_name,
            raw_text=ingestion_result.raw_text,
            cleaned_text=cleaned,
            features=features,
            json_result=json_result,
            validation_errors=validation_errors,
            model_used=model_used,
            inference_seconds=inference_secs,
            total_seconds=total_seconds,
            cpu_percent=metrics.end_snapshot.cpu_percent,
            ram_used_mb=metrics.end_snapshot.ram_used_mb,
            attempts=extraction_res.attempts if extraction_res else 0,
            cache_hit=cache_hit,
            extraction_id=extraction_id,
            metrics=metrics,
        )

    def process_batch(
        self,
        file_paths: list[Path],
        force_schema: str | None = None,
        progress_cb: Callable[[str, int, int], None] | None = None,
        active_model: str | None = None,
    ) -> list[PipelineResult]:
        """Process multiple files sequentially; returns results in the same order."""
        results = []
        total = len(file_paths)
        for i, fp in enumerate(file_paths, start=1):
            def _cb(msg: str, idx: int = i, tot: int = total) -> None:
                if progress_cb:
                    progress_cb(msg, idx, tot)

            _cb(f"[{i}/{total}] Processing {fp.name}…")
            result = self.process_file(
                fp,
                force_schema=force_schema,
                progress_cb=_cb,
                active_model=active_model,
            )
            results.append(result)
        return results

    def get_ollama_status(self) -> dict:
        """Return diagnostic info about the local Ollama service."""
        reachable = self._ollama_client.is_server_reachable()
        models = self._ollama_client.list_local_models() if reachable else []
        primary_ok = self._config.ollama.model in models or any(
            m.split(":")[0] == self._config.ollama.model.split(":")[0] for m in models
        )
        return {
            "server_reachable": reachable,
            "configured_model": self._config.ollama.model,
            "model_available": primary_ok,
            "local_models": models,
        }

    # ── Helpers ──────────────────────────────────────────────────────────────

    def _run_ingestion(self, file_path: Path, source_type: str) -> IngestionResult:
        if source_type == "pdf":
            return self._pdf_ingestor.extract(file_path)
        if source_type == "image":
            return self._image_ingestor.extract(file_path)
        if source_type == "audio":
            return self._audio_ingestor.extract(file_path)
        if source_type == "video":
            return self._video_ingestor.extract(file_path)
        return IngestionResult(
            success=False, raw_text="", source_type=source_type,
            error_message=f"No ingestion backend for type '{source_type}'",
        )

    def _fail(
        self,
        file_name: str,
        error_message: str,
        metrics: RunMetrics,
        run_start: float,
        source_type: str = "unknown",
        doc_type: str = "unknown",
    ) -> PipelineResult:
        logger.error("[pipeline] FAIL %s — %s", file_name, error_message)
        return PipelineResult(
            success=False,
            file_name=file_name,
            source_type=source_type,
            doc_type=doc_type,
            total_seconds=time.perf_counter() - run_start,
            error_message=error_message,
            metrics=metrics,
        )
