"""
Parser router — the Mime-Type Detective.

Inspects the validated file type and delegates to the appropriate
parsing engine. Handles the scanned-PDF detection edge case where
a native PDF parser returns zero usable text.
"""

from __future__ import annotations

import logging
from pathlib import Path

from app.models.schemas import FileType
from app.parsers.base import BaseParser, ParseResult
from app.parsers.docx_parser import DocxParser
from app.parsers.ocr_parser import OCRParser
from app.parsers.pdf_parser import NativePDFParser

logger = logging.getLogger(__name__)


class ParserRouter:
    """
    Routes files to the correct parsing strategy based on file type
    and content characteristics.
    """

    def __init__(self) -> None:
        self._docx_parser: BaseParser = DocxParser()
        self._pdf_parser: NativePDFParser = NativePDFParser()
        self._ocr_parser: BaseParser = OCRParser()

    def route(self, file_path: Path, file_type: FileType) -> ParseResult:
        """
        Select and run the appropriate parser.

        Parameters
        ----------
        file_path : Path
            Local path to the file.
        file_type : FileType
            Validated file type.

        Returns
        -------
        ParseResult
        """
        logger.info("Routing %s (type=%s) for parsing", file_path.name, file_type.value)

        if file_type == FileType.DOCX:
            return self._docx_parser.parse(file_path)

        if file_type == FileType.PDF:
            return self._route_pdf(file_path)

        if file_type in (FileType.PNG, FileType.JPG, FileType.JPEG):
            return self._ocr_parser.parse(file_path)

        # Should never reach here after validation
        from app.exceptions import InvalidFileException
        raise InvalidFileException(f"No parser registered for type: {file_type.value}")

    def _route_pdf(self, file_path: Path) -> ParseResult:
        """
        Route PDF through native parser first; fall back to OCR if the
        document appears to be scanned (zero extractable text).
        """
        result = self._pdf_parser.parse(file_path)

        if result.metadata.get("is_scanned", False):
            logger.info(
                "PDF %s detected as scanned — re-routing to OCR engine",
                file_path.name,
            )
            return self._ocr_parser.parse(file_path)

        return result


# Module-level singleton
parser_router = ParserRouter()
