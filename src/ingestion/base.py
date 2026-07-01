"""Shared types and base interface for all ingestion backends."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol


@dataclass
class IngestionResult:
    """Standardized output of any ingestion backend."""

    success: bool
    raw_text: str
    source_type: str  # pdf | image | audio | video
    page_count: int = 0
    error_message: str | None = None
    extra: dict = field(default_factory=dict)


class IngestionBackend(Protocol):
    """Interface every ingestion backend must implement."""

    def supports(self, file_path: Path) -> bool:
        ...

    def extract(self, file_path: Path) -> IngestionResult:
        ...


SUPPORTED_PDF_EXT = {".pdf"}
SUPPORTED_IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".webp"}
SUPPORTED_AUDIO_EXT = {".wav", ".mp3", ".m4a", ".flac", ".ogg"}
SUPPORTED_VIDEO_EXT = {".mp4", ".mov", ".mkv", ".avi", ".webm"}


def detect_file_kind(file_path: Path) -> str:
    """Classify a file by extension into one of pdf/image/audio/video/unknown."""
    ext = file_path.suffix.lower()
    if ext in SUPPORTED_PDF_EXT:
        return "pdf"
    if ext in SUPPORTED_IMAGE_EXT:
        return "image"
    if ext in SUPPORTED_AUDIO_EXT:
        return "audio"
    if ext in SUPPORTED_VIDEO_EXT:
        return "video"
    return "unknown"
