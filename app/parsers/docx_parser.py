"""
Word document (.docx) parser.

Uses ``python-docx`` to extract text from paragraphs and converts
tables into Markdown table syntax for downstream readability.
"""

from __future__ import annotations

import logging
from pathlib import Path

from docx import Document
from docx.table import Table

from app.exceptions import ParsingException
from app.parsers.base import BaseParser, ParseResult

logger = logging.getLogger(__name__)


class DocxParser(BaseParser):
    """Parser for Microsoft Word (.docx) files."""

    def parse(self, file_path: Path) -> ParseResult:
        """
        Parse a .docx file, extracting paragraphs and tables.

        Parameters
        ----------
        file_path : Path
            Path to the .docx file.

        Returns
        -------
        ParseResult
            Extracted Markdown-formatted text.
        """
        try:
            doc = Document(str(file_path))
        except Exception as exc:
            raise ParsingException(
                f"Failed to open DOCX file: {file_path.name}",
                detail=str(exc),
            ) from exc

        parts: list[str] = []
        element_index: dict[int, object] = {}

        # Build an ordered map of body elements so tables appear in-line
        for i, element in enumerate(doc.element.body):
            element_index[id(element)] = element

        for para in doc.paragraphs:
            text = para.text.strip()
            if text:
                parts.append(text)

        # Extract tables as Markdown
        for table in doc.tables:
            md_table = self._table_to_markdown(table)
            if md_table:
                parts.append(md_table)

        full_text = self._sanitize_text("\n\n".join(parts))

        if not full_text:
            logger.warning("DOCX file %s produced no text content", file_path.name)

        return ParseResult(
            text=full_text,
            page_count=None,  # .docx doesn't expose page count natively
            strategy="docx_text",
            metadata={"paragraph_count": len(doc.paragraphs), "table_count": len(doc.tables)},
        )

    @staticmethod
    def _table_to_markdown(table: Table) -> str:
        """
        Convert a python-docx Table object into a Markdown table string.

        Parameters
        ----------
        table : Table
            A python-docx table.

        Returns
        -------
        str
            Markdown-formatted table.
        """
        rows: list[list[str]] = []
        for row in table.rows:
            cells = [cell.text.strip().replace("|", "\\|") for cell in row.cells]
            rows.append(cells)

        if not rows:
            return ""

        lines: list[str] = []
        # header
        lines.append("| " + " | ".join(rows[0]) + " |")
        lines.append("| " + " | ".join(["---"] * len(rows[0])) + " |")
        # body
        for row in rows[1:]:
            # pad if row has fewer cells
            while len(row) < len(rows[0]):
                row.append("")
            lines.append("| " + " | ".join(row[: len(rows[0])]) + " |")

        return "\n".join(lines)
