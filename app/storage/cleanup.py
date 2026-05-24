"""
Cleanup context manager for temporary file lifecycle management.

Ensures local temp files are purged immediately after processing
to prevent disk leaks.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from pathlib import Path
from typing import Generator

logger = logging.getLogger(__name__)


@contextmanager
def temp_file_scope(path: Path) -> Generator[Path, None, None]:
    """
    Context manager that yields a temp file path and deletes it on exit.

    Usage::

        with temp_file_scope(some_path) as p:
            # use p …
        # p is deleted here

    Parameters
    ----------
    path : Path
        Path to the temporary file.

    Yields
    ------
    Path
        The same path, for convenience.
    """
    try:
        yield path
    finally:
        try:
            if path.exists():
                path.unlink()
                logger.debug("Cleaned up temp file: %s", path)
        except OSError as exc:
            logger.warning("Failed to clean up temp file %s: %s", path, exc)
