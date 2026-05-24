"""
FastAPI route definitions.

Exposes endpoints for:
- ``POST /api/upload``      — Upload a document
- ``POST /api/query``       — Upload + query in one shot
- ``GET  /api/health``      — Health check
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from app.api.dependencies import get_orchestrator
from app.exceptions import (
    DocumentIngestionError,
    FileTooLargeException,
    InvalidFileException,
    PasswordProtectedPDFException,
)
from app.models.schemas import AnswerResponse, ErrorResponse, HealthResponse, UploadResponse
from app.orchestrator.core import Orchestrator
from app.storage.minio_client import storage_client

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["Document Ingestion"])


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
)
async def health_check() -> HealthResponse:
    """Return system health status including MinIO connectivity."""
    return HealthResponse(
        status="healthy",
        minio_connected=storage_client.is_connected(),
    )


# ---------------------------------------------------------------------------
# Upload only
# ---------------------------------------------------------------------------

@router.post(
    "/upload",
    response_model=UploadResponse,
    summary="Upload a document",
    responses={
        422: {"model": ErrorResponse, "description": "Invalid file"},
        413: {"model": ErrorResponse, "description": "File too large"},
    },
)
async def upload_document(
    file: UploadFile = File(..., description="Document file (PDF, DOCX, PNG, JPG)"),
    orch: Orchestrator = Depends(get_orchestrator),
) -> UploadResponse:
    """
    Upload and validate a document without querying.

    The file is validated (magic-number check, size limit) and stored
    in MinIO / local FS. Returns a ``file_id`` for later querying.
    """
    data = await file.read()
    filename = file.filename or "unknown"

    try:
        return orch.upload_and_store(filename, data)
    except (InvalidFileException, FileTooLargeException) as exc:
        status = 413 if isinstance(exc, FileTooLargeException) else 422
        raise HTTPException(status_code=status, detail=exc.detail)


# ---------------------------------------------------------------------------
# Upload + Query (full pipeline)
# ---------------------------------------------------------------------------

@router.post(
    "/query",
    response_model=AnswerResponse,
    summary="Upload document and ask a question",
    responses={
        422: {"model": ErrorResponse, "description": "Invalid file or parsing error"},
        413: {"model": ErrorResponse, "description": "File too large"},
        500: {"model": ErrorResponse, "description": "Processing error"},
    },
)
async def upload_and_query(
    file: UploadFile = File(..., description="Document file (PDF, DOCX, PNG, JPG)"),
    query: str = Form(..., description="Question about the document"),
    orch: Orchestrator = Depends(get_orchestrator),
) -> AnswerResponse:
    """
    Full pipeline: upload → validate → parse → context-route → LLM answer.

    Accepts a multipart form with the file and a text query field.
    """
    data = await file.read()
    filename = file.filename or "unknown"

    try:
        return orch.process_full_pipeline(filename, data, query)
    except FileTooLargeException as exc:
        raise HTTPException(status_code=413, detail=exc.detail)
    except (InvalidFileException, PasswordProtectedPDFException) as exc:
        raise HTTPException(status_code=422, detail=exc.detail)
    except DocumentIngestionError as exc:
        raise HTTPException(status_code=500, detail=exc.detail)
    except Exception as exc:
        logger.exception("Unexpected error in pipeline")
        raise HTTPException(status_code=500, detail=f"Internal error: {str(exc)}")
