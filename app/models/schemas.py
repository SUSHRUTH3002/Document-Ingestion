"""
Pydantic request / response schemas for the API layer.

All data contracts between frontend ↔ backend are defined here.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class FileType(str, Enum):
    """Supported document types."""
    PDF = "pdf"
    DOCX = "docx"
    PNG = "png"
    JPG = "jpg"
    JPEG = "jpeg"


class ProcessingStrategy(str, Enum):
    """How the document was routed for parsing."""
    NATIVE_PDF = "native_pdf"
    SCANNED_PDF_OCR = "scanned_pdf_ocr"
    DOCX_TEXT = "docx_text"
    IMAGE_OCR = "image_ocr"


class ContextStrategy(str, Enum):
    """How the extracted text was injected into the LLM prompt."""
    DIRECT_INJECTION = "direct_injection"
    EPHEMERAL_RAG = "ephemeral_rag"


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------

class QueryRequest(BaseModel):
    """User query attached to an uploaded document."""
    query: str = Field(..., min_length=1, max_length=5000, description="User question about the document.")


# ---------------------------------------------------------------------------
# Response models
# ---------------------------------------------------------------------------

class UploadResponse(BaseModel):
    """Returned immediately after a successful file upload."""
    file_id: str = Field(..., description="UUID key for the stored file.")
    filename: str
    file_type: FileType
    size_bytes: int
    storage_path: str
    uploaded_at: datetime = Field(default_factory=datetime.utcnow)


class ParsedContent(BaseModel):
    """Intermediate representation of parsed document content."""
    file_id: str
    filename: str
    file_type: FileType
    strategy: ProcessingStrategy
    text: str
    token_count: int
    page_count: Optional[int] = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class AnswerResponse(BaseModel):
    """Final answer returned to the user after LLM processing."""
    file_id: str
    filename: str
    query: str
    answer: str
    context_strategy: ContextStrategy
    token_count: int
    chunks_used: Optional[int] = None
    processing_time_ms: float
    metadata: dict[str, Any] = Field(default_factory=dict)


class HealthResponse(BaseModel):
    """Health-check response."""
    status: str = "healthy"
    minio_connected: bool = False
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class ErrorResponse(BaseModel):
    """Standard error envelope."""
    error: str
    detail: Optional[str] = None
    status_code: int
