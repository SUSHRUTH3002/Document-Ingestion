"""
Recursive character text splitter.

Splits long documents into overlapping chunks suitable for vector
indexing and retrieval in the ephemeral RAG pipeline.
"""

from __future__ import annotations

import logging
from typing import Optional

from app.config import settings

logger = logging.getLogger(__name__)


class RecursiveCharacterTextSplitter:
    """
    Split text by recursively trying a hierarchy of separators.

    Mirrors the popular LangChain implementation pattern but is
    self-contained with zero extra dependencies.

    Parameters
    ----------
    chunk_size : int
        Maximum characters per chunk.
    chunk_overlap : int
        Overlap between consecutive chunks.
    separators : list[str] | None
        Ordered list of separators to try.
    """

    def __init__(
        self,
        chunk_size: int = settings.chunk_size,
        chunk_overlap: int = settings.chunk_overlap,
        separators: Optional[list[str]] = None,
    ) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or ["\n\n", "\n", ". ", " ", ""]

    def split(self, text: str) -> list[str]:
        """
        Split ``text`` into chunks.

        Parameters
        ----------
        text : str
            Full document text.

        Returns
        -------
        list[str]
            Ordered list of text chunks with overlap.
        """
        chunks = self._split_recursive(text, self.separators)
        # Merge very small chunks and enforce overlap
        merged = self._merge_with_overlap(chunks)
        logger.info("Split text into %d chunks (size=%d, overlap=%d)",
                     len(merged), self.chunk_size, self.chunk_overlap)
        return merged

    def _split_recursive(self, text: str, separators: list[str]) -> list[str]:
        """Recursively split text using the separator hierarchy."""
        if len(text) <= self.chunk_size:
            return [text] if text.strip() else []

        # find the first applicable separator
        sep = ""
        for s in separators:
            if s in text:
                sep = s
                break

        if sep:
            parts = text.split(sep)
        else:
            # hard split at chunk_size
            return [
                text[i: i + self.chunk_size]
                for i in range(0, len(text), self.chunk_size)
            ]

        # accumulate parts into chunks <= chunk_size
        current: list[str] = []
        current_len = 0
        results: list[str] = []

        for part in parts:
            candidate_len = current_len + len(part) + (len(sep) if current else 0)
            if candidate_len <= self.chunk_size:
                current.append(part)
                current_len = candidate_len
            else:
                if current:
                    results.append(sep.join(current))
                # if a single part exceeds chunk_size, recurse with next separator
                if len(part) > self.chunk_size:
                    remaining_seps = separators[separators.index(sep) + 1:] if sep in separators else [""]
                    results.extend(self._split_recursive(part, remaining_seps))
                    current = []
                    current_len = 0
                else:
                    current = [part]
                    current_len = len(part)

        if current:
            results.append(sep.join(current))

        return [r for r in results if r.strip()]

    def _merge_with_overlap(self, chunks: list[str]) -> list[str]:
        """Re-merge chunks to guarantee overlap between consecutive pieces."""
        if not chunks:
            return []

        merged: list[str] = [chunks[0]]

        for i in range(1, len(chunks)):
            prev = chunks[i - 1]
            curr = chunks[i]

            # prepend tail of previous chunk as overlap
            if self.chunk_overlap > 0 and len(prev) > self.chunk_overlap:
                overlap_text = prev[-self.chunk_overlap:]
                combined = overlap_text + curr
                # trim to chunk_size if needed
                if len(combined) > self.chunk_size:
                    combined = combined[: self.chunk_size]
                merged.append(combined)
            else:
                merged.append(curr)

        return merged
