"""Video transcription backend: extracts the audio track via FFmpeg, then
delegates transcription to the same whisper.cpp-backed `AudioIngestor`.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

from src.ingestion.audio_ingest import AudioIngestor
from src.ingestion.base import SUPPORTED_VIDEO_EXT, IngestionResult
from src.utils.logger import get_logger

logger = get_logger("ingestion.video")


class VideoIngestor:
    """Extracts the audio track from a video file and transcribes it."""

    def __init__(self, audio_ingestor: AudioIngestor) -> None:
        self._audio_ingestor = audio_ingestor

    def is_available(self) -> bool:
        return shutil.which("ffmpeg") is not None and self._audio_ingestor.is_available()

    def supports(self, file_path: Path) -> bool:
        return file_path.suffix.lower() in SUPPORTED_VIDEO_EXT

    def extract(self, file_path: Path) -> IngestionResult:
        if shutil.which("ffmpeg") is None:
            return IngestionResult(
                success=False,
                raw_text="",
                source_type="video",
                error_message="FFmpeg not found on PATH; cannot extract audio from video.",
            )
        if not self._audio_ingestor.is_available():
            return IngestionResult(
                success=False,
                raw_text="",
                source_type="video",
                error_message=(
                    "whisper.cpp binary/model not configured; video transcription "
                    "is disabled until `whisper.binary_path`/`whisper.model_path` "
                    "are set in config.yaml."
                ),
            )

        audio_path = Path(tempfile.gettempdir()) / f"{file_path.stem}_audio.wav"
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(file_path),
            "-vn",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(audio_path),
        ]
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
        except subprocess.TimeoutExpired:
            return IngestionResult(
                success=False,
                raw_text="",
                source_type="video",
                error_message="FFmpeg audio extraction timed out.",
            )
        except Exception as exc:
            return IngestionResult(
                success=False,
                raw_text="",
                source_type="video",
                error_message=f"FFmpeg audio extraction failed: {exc}",
            )

        if result.returncode != 0 or not audio_path.exists():
            logger.error("FFmpeg video->audio extraction error: %s", result.stderr)
            return IngestionResult(
                success=False,
                raw_text="",
                source_type="video",
                error_message=f"FFmpeg error: {result.stderr[:500]}",
            )

        audio_result = self._audio_ingestor.extract(audio_path)
        audio_path.unlink(missing_ok=True)

        return IngestionResult(
            success=audio_result.success,
            raw_text=audio_result.raw_text,
            source_type="video",
            error_message=audio_result.error_message,
        )
