"""
Custom exception classes for the document ingestion system.

Provides a structured exception hierarchy for clean error propagation
from internal layers to HTTP-level error responses.
"""


class DocumentIngestionError(Exception):
    """Base exception for all document ingestion errors."""

    def __init__(self, message: str, detail: str | None = None) -> None:
        self.message = message
        self.detail = detail or message
        super().__init__(self.message)


class InvalidFileException(DocumentIngestionError):
    """Raised when an uploaded file fails validation (corrupt, wrong type, etc.)."""
    pass


class FileTooLargeException(DocumentIngestionError):
    """Raised when the uploaded file exceeds the maximum allowed size."""
    pass


class PasswordProtectedPDFException(DocumentIngestionError):
    """Raised when a PDF is encrypted / password-protected."""
    pass


class ParsingException(DocumentIngestionError):
    """Raised when a parser fails to extract content from a file."""
    pass


class StorageException(DocumentIngestionError):
    """Raised on object-storage read/write failures."""
    pass


class LLMException(DocumentIngestionError):
    """Raised when the LLM call fails or times out."""
    pass


class EmbeddingException(DocumentIngestionError):
    """Raised when the embedding generation fails."""
    pass
