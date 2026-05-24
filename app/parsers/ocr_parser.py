"""
OCR / Vision parser for scanned PDFs and raw images.

Uses ``pytesseract`` when the Tesseract binary is available, and
provides a built-in mock fallback so the application works
out-of-the-box without requiring Tesseract to be installed.
"""

from __future__ import annotations

import logging
import shutil
from io import BytesIO
from pathlib import Path
from typing import Optional

from PIL import Image

from app.exceptions import ParsingException
from app.parsers.base import BaseParser, ParseResult

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Tesseract availability probe
# ---------------------------------------------------------------------------

_TESSERACT_AVAILABLE: bool = shutil.which("tesseract") is not None

if _TESSERACT_AVAILABLE:
    import pytesseract  # type: ignore[import-untyped]
    logger.info("Tesseract OCR binary found — real OCR enabled")
else:
    logger.warning(
        "Tesseract OCR binary NOT found. "
        "Using mock OCR fallback. Install tesseract-ocr for real extraction."
    )


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

class OCRParser(BaseParser):
    """
    Extract text from scanned PDFs (rendered page images) and raw images.

    Falls back to a mock implementation when Tesseract is not installed.
    """

    def parse(self, file_path: Path) -> ParseResult:
        """
        Parse an image-based file via OCR.

        Parameters
        ----------
        file_path : Path
            Path to a ``.png``, ``.jpg``, ``.jpeg``, or scanned ``.pdf``.

        Returns
        -------
        ParseResult
        """
        suffix = file_path.suffix.lower()

        if suffix == ".pdf":
            return self._parse_scanned_pdf(file_path)
        elif suffix in (".png", ".jpg", ".jpeg"):
            return self._parse_image(file_path)
        else:
            raise ParsingException(f"OCR parser does not support extension: {suffix}")

    # ------------------------------------------------------------------
    # Image files
    # ------------------------------------------------------------------

    def _parse_image(self, file_path: Path) -> ParseResult:
        """Extract text from a single image file."""
        try:
            image = Image.open(file_path)
        except Exception as exc:
            raise ParsingException(
                f"Cannot open image: {file_path.name}",
                detail=str(exc),
            ) from exc

        text = self._ocr_image(image)
        return ParseResult(
            text=self._sanitize_text(text),
            page_count=1,
            strategy="image_ocr",
            metadata={"width": image.width, "height": image.height},
        )

    # ------------------------------------------------------------------
    # Scanned PDF (render pages → images → OCR)
    # ------------------------------------------------------------------

    def _parse_scanned_pdf(self, file_path: Path) -> ParseResult:
        """
        Render each PDF page to an image and run OCR.

        Uses ``pdfplumber`` to render pages as PIL images.
        """
        pages_text: list[str] = []
        page_count = 0

        try:
            import pdfplumber
            with pdfplumber.open(str(file_path)) as pdf:
                page_count = len(pdf.pages)
                for idx, page in enumerate(pdf.pages, start=1):
                    img = page.to_image(resolution=300).original
                    text = self._ocr_image(img)
                    if text.strip():
                        pages_text.append(
                            f"<page_break number=\"{idx}\" />\n{text}"
                        )
        except ImportError:
            raise ParsingException("pdfplumber is required for scanned PDF OCR")
        except Exception as exc:
            raise ParsingException(
                f"Failed OCR on scanned PDF: {file_path.name}",
                detail=str(exc),
            ) from exc

        combined = self._sanitize_text("\n\n".join(pages_text))
        return ParseResult(
            text=combined,
            page_count=page_count,
            strategy="scanned_pdf_ocr",
            metadata={},
        )

    # ------------------------------------------------------------------
    # Core OCR (real or mock)
    # ------------------------------------------------------------------

    @staticmethod
    def _ocr_image(image: Image.Image) -> str:
        """
        Run OCR on a PIL Image.

        Returns real Tesseract output when available, otherwise a
        descriptive mock placeholder.
        """
        if _TESSERACT_AVAILABLE:
            try:
                text: str = pytesseract.image_to_string(image)
                return text
            except Exception as exc:
                logger.warning("Tesseract failed, falling back to mock: %s", exc)

        # ---- Mock fallback ----
        w, h = image.size
        return (
            f"[OCR Mock] Image dimensions: {w}x{h}px. "
            "Tesseract is not installed — install tesseract-ocr for real text extraction. "
            "This placeholder simulates OCR output for development/testing."
        )
