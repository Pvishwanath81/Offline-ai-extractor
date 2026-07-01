"""Centralized configuration loader for the Offline AI Structured Data Extractor.

Reads `config.yaml` from the project root and exposes a single, typed
`AppConfig` object. Values may be overridden by environment variables to
support quick experimentation (e.g. swapping the Ollama model) without
editing the YAML file.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class PathsConfig:
    data_dir: Path
    cache_dir: Path
    logs_dir: Path
    exports_dir: Path
    schemas_dir: Path
    samples_dir: Path
    uploads_dir: Path
    db_path: Path


@dataclass
class OllamaConfig:
    model: str
    fallback_model: str
    host: str
    temperature: float
    num_ctx: int
    max_retries: int
    timeout_seconds: int


@dataclass
class WhisperConfig:
    binary_path: str
    model_path: str
    language: str


@dataclass
class TesseractConfig:
    cmd_path: str
    lang: str


@dataclass
class ProcessingConfig:
    max_text_chars_for_llm: int
    min_text_length: int


@dataclass
class LoggingConfig:
    level: str
    max_bytes: int
    backup_count: int


@dataclass
class CacheConfig:
    enabled: bool


@dataclass
class AppConfig:
    paths: PathsConfig
    ollama: OllamaConfig
    whisper: WhisperConfig
    tesseract: TesseractConfig
    processing: ProcessingConfig
    logging: LoggingConfig
    cache: CacheConfig
    raw: Dict[str, Any] = field(default_factory=dict)

    def ensure_directories(self) -> None:
        for d in (
            self.paths.data_dir,
            self.paths.cache_dir,
            self.paths.logs_dir,
            self.paths.exports_dir,
            self.paths.uploads_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)


def _resolve(path_str: str) -> Path:
    p = Path(path_str)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    return p


def load_config(config_path: Path | None = None) -> AppConfig:
    """Load configuration from YAML, applying environment variable overrides.

    Supported overrides:
        OLLAMA_MODEL, OLLAMA_HOST, OLLAMA_FALLBACK_MODEL,
        WHISPER_BINARY_PATH, WHISPER_MODEL_PATH, TESSERACT_CMD_PATH
    """
    config_path = config_path or (PROJECT_ROOT / "config.yaml")
    with open(config_path, "r", encoding="utf-8") as fh:
        raw: Dict[str, Any] = yaml.safe_load(fh)

    paths_raw = raw["paths"]
    paths = PathsConfig(
        data_dir=_resolve(paths_raw["data_dir"]),
        cache_dir=_resolve(paths_raw["cache_dir"]),
        logs_dir=_resolve(paths_raw["logs_dir"]),
        exports_dir=_resolve(paths_raw["exports_dir"]),
        schemas_dir=_resolve(paths_raw["schemas_dir"]),
        samples_dir=_resolve(paths_raw["samples_dir"]),
        uploads_dir=_resolve(paths_raw["uploads_dir"]),
        db_path=_resolve(paths_raw["db_path"]),
    )

    ollama_raw = raw["ollama"]
    ollama = OllamaConfig(
        model=os.environ.get("OLLAMA_MODEL", ollama_raw["model"]),
        fallback_model=os.environ.get(
            "OLLAMA_FALLBACK_MODEL", ollama_raw["fallback_model"]
        ),
        host=os.environ.get("OLLAMA_HOST", ollama_raw["host"]),
        temperature=float(ollama_raw["temperature"]),
        num_ctx=int(ollama_raw["num_ctx"]),
        max_retries=int(ollama_raw["max_retries"]),
        timeout_seconds=int(ollama_raw["timeout_seconds"]),
    )

    whisper_raw = raw["whisper"]
    whisper = WhisperConfig(
        binary_path=os.environ.get(
            "WHISPER_BINARY_PATH", whisper_raw["binary_path"]
        ),
        model_path=os.environ.get("WHISPER_MODEL_PATH", whisper_raw["model_path"]),
        language=whisper_raw["language"],
    )

    tesseract_raw = raw["tesseract"]
    tesseract = TesseractConfig(
        cmd_path=os.environ.get("TESSERACT_CMD_PATH", tesseract_raw["cmd_path"]),
        lang=tesseract_raw["lang"],
    )

    processing_raw = raw["processing"]
    processing = ProcessingConfig(
        max_text_chars_for_llm=int(processing_raw["max_text_chars_for_llm"]),
        min_text_length=int(processing_raw["min_text_length"]),
    )

    logging_raw = raw["logging"]
    logging_cfg = LoggingConfig(
        level=logging_raw["level"],
        max_bytes=int(logging_raw["max_bytes"]),
        backup_count=int(logging_raw["backup_count"]),
    )

    cache_raw = raw["cache"]
    cache = CacheConfig(enabled=bool(cache_raw["enabled"]))

    cfg = AppConfig(
        paths=paths,
        ollama=ollama,
        whisper=whisper,
        tesseract=tesseract,
        processing=processing,
        logging=logging_cfg,
        cache=cache,
        raw=raw,
    )
    cfg.ensure_directories()
    return cfg


_CONFIG_SINGLETON: AppConfig | None = None


def get_config() -> AppConfig:
    """Return a process-wide cached AppConfig instance."""
    global _CONFIG_SINGLETON
    if _CONFIG_SINGLETON is None:
        _CONFIG_SINGLETON = load_config()
    return _CONFIG_SINGLETON


def reset_config_singleton() -> None:
    """Force the next `get_config()` call to re-read config.yaml from disk.

    Used after config.yaml is rewritten at runtime (e.g. by the in-app
    whisper.cpp installer in the Settings tab), since `get_config()` would
    otherwise keep returning the stale, process-cached values.
    """
    global _CONFIG_SINGLETON
    _CONFIG_SINGLETON = None
