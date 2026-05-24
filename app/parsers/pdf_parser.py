"""
Native PDF parser.

Uses ``pypdf`` for text-based PDF extraction with ``pdfplumber`` as
a fallback for layout-sensitive documents. Detects password-protected
and zero-text (scanned) PDFs.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pdfplumber
from pypdf import PdfReader
from pypdf.errors import FileNotDecryptedError

from app.exceptions import ParsingException, PasswordProtectedPDFException
from app.parsers.base import BaseParser, ParseResult

logger = logging.getLogger(__name__)


class NativePDFParser(BaseParser):
    """
    Extract text from digitally-born PDFs.

    Strategy:
    1. Try ``pypdf`` first (fast).
    2. If text is very sparse, retry with ``pdfplumber`` (layout-aware).
    3. Return ``ParseResult`` with ``is_scanned=True`` in metadata when
       no text is found — the router should then delegate to the OCR parser.
    """

    def parse(self, file_path: Path) -> ParseResult:
        """
        Parse a native (digital) PDF.

        Parameters
        ----------
        file_path : Path
            Path to the PDF file.

        Returns
        -------
        ParseResult
            Extracted text with page-break markers.

        Raises
        ------
        PasswordProtectedPDFException
            If the PDF is encrypted.
        ParsingException
            On any other read error.
        """
        # ---- attempt with pypdf ----
        try:
            reader = PdfReader(str(file_path))
        except FileNotDecryptedError as exc:
            raise PasswordProtectedPDFException(
                "PDF is password-protected and cannot be read.",
                detail=str(exc),
            ) from exc
        except Exception as exc:
            raise ParsingException(
                f"Failed to open PDF: {file_path.name}",
                detail=str(exc),
            ) from exc

        if reader.is_encrypted:
            raise PasswordProtectedPDFException(
                "PDF is encrypted. Please provide an unprotected file."
            )

        page_count = len(reader.pages)
        pages_text: list[str] = []

        for idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages_text.append(f"<page_break number=\"{idx}\" />\n{text}")

        combined = "\n\n".join(pages_text)

        # ---- if pypdf yielded very little, try pdfplumber ----
        if len(combined) < 50 and page_count > 0:
            logger.info("pypdf yielded sparse text; retrying with pdfplumber")
            combined = self._extract_with_pdfplumber(file_path, page_count)

        full_text = self._sanitize_text(combined)
        is_scanned = len(full_text) < 20 and page_count > 0

        if is_scanned:
            logger.info("PDF %s appears to be scanned (no extractable text)", file_path.name)

        return ParseResult(
            text=full_text,
            page_count=page_count,
            strategy="native_pdf",
            metadata={"is_scanned": is_scanned},
        )

    @staticmethod
    def _extract_with_pdfplumber(file_path: Path, page_count: int) -> str:
        """
        Fallback extraction using pdfplumber for layout-sensitive PDFs.
        """
        pages_text: list[str] = []
        try:
            with pdfplumber.open(str(file_path)) as pdf:
                for idx, page in enumerate(pdf.pages, start=1):
                    text = (page.extract_text() or "").strip()
                    if text:
                        pages_text.append(f"<page_break number=\"{idx}\" />\n{text}")
        except Exception as exc:
            logger.warning("pdfplumber fallback failed: %s", exc)
        return "\n\n".join(pages_text)
