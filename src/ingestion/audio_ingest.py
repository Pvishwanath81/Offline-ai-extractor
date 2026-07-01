"""Audio transcription backend using a local whisper.cpp binary.

whisper.cpp is used instead of the original PyTorch Whisper because it is a
quantized, CPU-optimized C++ re-implementation: it loads faster, uses far
less RAM, and runs 2-4x faster on commodity CPUs, which matches this
project's "CPU-only, fully offline" requirement.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from src.ingestion.base import SUPPORTED_AUDIO_EXT, IngestionResult
from src.utils.logger import get_logger

logger = get_logger("ingestion.audio")


class AudioIngestor:
    """Transcribes audio files to text using a local whisper.cpp executable."""

    def __init__(self, binary_path: str, model_path: str, language: str = "en") -> None:
        self._binary_path = binary_path
        self._model_path = model_path
        self._language = language

    def is_available(self) -> bool:
        """Whether the whisper.cpp binary and model are present on disk."""
        return Path(self._binary_path).exists() and Path(self._model_path).exists()

    def supports(self, file_path: Path) -> bool:
        return file_path.suffix.lower() in SUPPORTED_AUDIO_EXT

    def extract(self, file_path: Path) -> IngestionResult:
        if not self.is_available():
            return IngestionResult(
                success=False,
                raw_text="",
                source_type="audio",
                error_message=(
                    "whisper.cpp binary or model not found. Configure "
                    "`whisper.binary_path` / `whisper.model_path` in config.yaml. "
                    "Audio/video transcription is disabled until then."
                ),
            )

        wav_path = self._ensure_wav(file_path)
        if wav_path is None:
            return IngestionResult(
                success=False,
                raw_text="",
                source_type="audio",
                error_message="Failed to convert audio to 16kHz mono WAV via FFmpeg.",
            )

        with tempfile.TemporaryDirectory() as tmp_dir:
            output_prefix = str(Path(tmp_dir) / "transcript")
            cmd = [
                self._binary_path,
                "-m",
                self._model_path,
                "-f",
                str(wav_path),
                "-l",
                self._language,
                "-otxt",
                "-of",
                output_prefix,
                "-nt",  # no timestamps in plain text output
            ]
            try:
                result = subprocess.run(
                    cmd, capture_output=True, text=True, timeout=600, check=False
                )
            except FileNotFoundError as exc:
                return IngestionResult(
                    success=False,
                    raw_text="",
                    source_type="audio",
                    error_message=f"whisper.cpp binary not executable: {exc}",
                )
            except subprocess.TimeoutExpired:
                return IngestionResult(
                    success=False,
                    raw_text="",
                    source_type="audio",
                    error_message="whisper.cpp transcription timed out.",
                )

            if result.returncode != 0:
                logger.error("whisper.cpp failed: %s", result.stderr)
                return IngestionResult(
                    success=False,
                    raw_text="",
                    source_type="audio",
                    error_message=f"whisper.cpp error: {result.stderr[:500]}",
                )

            txt_file = Path(output_prefix + ".txt")
            if not txt_file.exists():
                return IngestionResult(
                    success=False,
                    raw_text="",
                    source_type="audio",
                    error_message="whisper.cpp produced no transcript file.",
                )

            text = txt_file.read_text(encoding="utf-8", errors="ignore").strip()

        if self._is_temp_wav(file_path, wav_path):
            wav_path.unlink(missing_ok=True)

        if not text:
            return IngestionResult(
                success=False,
                raw_text="",
                source_type="audio",
                error_message="Transcription produced no text (silent or unsupported audio).",
            )

        return IngestionResult(success=True, raw_text=text, source_type="audio")

    def _ensure_wav(self, file_path: Path) -> Path | None:
        """Convert input audio to 16kHz mono WAV (whisper.cpp's expected format)
        using FFmpeg, unless it is already a compatible WAV file."""
        if file_path.suffix.lower() == ".wav":
            return file_path

        if shutil.which("ffmpeg") is None:
            logger.error("FFmpeg not found on PATH; cannot convert audio.")
            return None

        out_path = Path(tempfile.gettempdir()) / f"{file_path.stem}_16k.wav"
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(file_path),
            "-ar",
            "16000",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(out_path),
        ]
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        except Exception as exc:
            logger.error("FFmpeg conversion failed: %s", exc)
            return None

        if result.returncode != 0 or not out_path.exists():
            logger.error("FFmpeg conversion error: %s", result.stderr)
            return None

        return out_path

    @staticmethod
    def _is_temp_wav(original: Path, converted: Path) -> bool:
        return original.resolve() != converted.resolve()
