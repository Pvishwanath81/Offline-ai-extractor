"""Image text extraction backend using Tesseract OCR (pytesseract)."""
from __future__ import annotations

from pathlib import Path

from src.ingestion.base import SUPPORTED_IMAGE_EXT, IngestionResult
from src.utils.logger import get_logger

logger = get_logger("ingestion.image")


class ImageIngestor:
    """Extracts text from images using Tesseract OCR, fully offline."""

    def __init__(self, tesseract_cmd_path: str = "tesseract", lang: str = "eng") -> None:
        self._tesseract_cmd_path = tesseract_cmd_path
        self._lang = lang

    def supports(self, file_path: Path) -> bool:
        return file_path.suffix.lower() in SUPPORTED_IMAGE_EXT

    def extract(self, file_path: Path) -> IngestionResult:
        try:
            import pytesseract
            from PIL import Image
        except ImportError as exc:  # pragma: no cover
            return IngestionResult(
                success=False,
                raw_text="",
                source_type="image",
                error_message=f"pytesseract/Pillow not installed: {exc}",
            )

        pytesseract.pytesseract.tesseract_cmd = self._tesseract_cmd_path

        try:
            image = Image.open(file_path)
            image = image.convert("RGB")
        except Exception as exc:
            logger.error("Failed to open image %s: %s", file_path, exc)
            return IngestionResult(
                success=False,
                raw_text="",
                source_type="image",
                error_message=f"Could not open image: {exc}",
            )

        try:
            text = pytesseract.image_to_string(image, lang=self._lang)
        except Exception as exc:
            logger.error("Tesseract OCR failed for %s: %s", file_path, exc)
            return IngestionResult(
                success=False,
                raw_text="",
                source_type="image",
                error_message=(
                    "Tesseract OCR failed. Ensure tesseract-ocr is installed "
                    f"and on PATH. Details: {exc}"
                ),
            )

        text = (text or "").strip()
        if not text:
            return IngestionResult(
                success=False,
                raw_text="",
                source_type="image",
                error_message="OCR produced no text (image may be blank or too low quality).",
            )

        return IngestionResult(success=True, raw_text=text, source_type="image")

    def ocr_pil_image(self, image) -> str:
        """Run OCR directly on an in-memory PIL Image (used by the PDF fallback)."""
        try:
            import pytesseract

            pytesseract.pytesseract.tesseract_cmd = self._tesseract_cmd_path
            return pytesseract.image_to_string(image, lang=self._lang) or ""
        except Exception as exc:  # pragma: no cover
            logger.warning("In-memory OCR failed: %s", exc)
            return ""
