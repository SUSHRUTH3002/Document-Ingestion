"""
Abstract base parser class.

All document parsers inherit from ``BaseParser`` and implement the
``parse`` method, yielding parsed text plus metadata.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class ParseResult:
    """Container for parser output."""

    text: str
    page_count: int | None = None
    strategy: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseParser(ABC):
    """
    Strategy interface for document parsers.

    Subclasses must implement ``parse(file_path)`` which reads the
    file at the given path and returns a ``ParseResult``.
    """

    @abstractmethod
    def parse(self, file_path: Path) -> ParseResult:
        """
        Parse a document file and return structured text.

        Parameters
        ----------
        file_path : Path
            Absolute path to the file on disk.

        Returns
        -------
        ParseResult
            Extracted text and metadata.
        """
        ...

    @staticmethod
    def _sanitize_text(text: str) -> str:
        """Strip null bytes and excessive whitespace."""
        text = text.replace("\x00", "")
        # collapse runs of 3+ newlines into 2
        import re
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()
