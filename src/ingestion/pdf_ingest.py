"""PDF text extraction backend using PyMuPDF (fitz)."""
from __future__ import annotations

from pathlib import Path

from src.ingestion.base import SUPPORTED_PDF_EXT, IngestionResult
from src.utils.logger import get_logger

logger = get_logger("ingestion.pdf")


class PdfIngestor:
    """Extracts text from PDF files, with an OCR fallback for scanned pages."""

    def __init__(self, ocr_fallback=None) -> None:
        """`ocr_fallback` is an optional callable(PIL.Image) -> str used when a
        page has no extractable text layer (i.e. a scanned/image-only PDF)."""
        self._ocr_fallback = ocr_fallback

    def supports(self, file_path: Path) -> bool:
        return file_path.suffix.lower() in SUPPORTED_PDF_EXT

    def extract(self, file_path: Path) -> IngestionResult:
        try:
            import fitz  # PyMuPDF
        except ImportError as exc:  # pragma: no cover
            return IngestionResult(
                success=False,
                raw_text="",
                source_type="pdf",
                error_message=f"PyMuPDF not installed: {exc}",
            )

        try:
            doc = fitz.open(str(file_path))
        except Exception as exc:
            logger.error("Failed to open PDF %s: %s", file_path, exc)
            return IngestionResult(
                success=False,
                raw_text="",
                source_type="pdf",
                error_message=f"Could not open PDF: {exc}",
            )

        texts: list[str] = []
        try:
            for page_index in range(doc.page_count):
                page = doc.load_page(page_index)
                page_text = page.get_text("text") or ""
                if not page_text.strip() and self._ocr_fallback is not None:
                    page_text = self._ocr_page_via_image(doc, page_index)
                texts.append(page_text)
            page_count = doc.page_count
        except Exception as exc:
            logger.error("Failed extracting text from %s: %s", file_path, exc)
            return IngestionResult(
                success=False,
                raw_text="",
                source_type="pdf",
                error_message=f"Failed extracting PDF text: {exc}",
            )
        finally:
            doc.close()

        full_text = "\n".join(texts).strip()
        if not full_text:
            return IngestionResult(
                success=False,
                raw_text="",
                source_type="pdf",
                page_count=page_count,
                error_message="No extractable text found in PDF (even after OCR fallback).",
            )

        return IngestionResult(
            success=True, raw_text=full_text, source_type="pdf", page_count=page_count
        )

    def _ocr_page_via_image(self, doc, page_index: int) -> str:
        """Render a scanned PDF page to an image and run OCR on it."""
        try:
            import fitz

            page = doc.load_page(page_index)
            pix = page.get_pixmap(dpi=200)
            from io import BytesIO

            from PIL import Image

            img = Image.open(BytesIO(pix.tobytes("png")))
            return self._ocr_fallback(img)
        except Exception as exc:  # pragma: no cover
            logger.warning("OCR fallback failed for page %s: %s", page_index, exc)
            return ""
