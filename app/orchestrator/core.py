"""
Core orchestrator — ties together storage, validation, parsing,
context routing, and LLM query into a single request lifecycle.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

from app.config import settings
from app.context.rag_pipeline import context_router
from app.context.token_manager import count_tokens
from app.llm.llm_service import query_llm
from app.models.schemas import (
    AnswerResponse,
    FileType,
    ParsedContent,
    ProcessingStrategy,
    UploadResponse,
)
from app.parsers.router import parser_router
from app.storage.cleanup import temp_file_scope
from app.storage.minio_client import storage_client
from app.validation.file_validator import validate_file

logger = logging.getLogger(__name__)

# Map parser strategy strings to schema enum
_STRATEGY_MAP: dict[str, ProcessingStrategy] = {
    "native_pdf": ProcessingStrategy.NATIVE_PDF,
    "scanned_pdf_ocr": ProcessingStrategy.SCANNED_PDF_OCR,
    "docx_text": ProcessingStrategy.DOCX_TEXT,
    "image_ocr": ProcessingStrategy.IMAGE_OCR,
}


class Orchestrator:
    """
    Central coordinator for the document ingestion pipeline.

    Lifecycle:
    1. Validate uploaded file (magic numbers, size).
    2. Store raw bytes in MinIO / local FS.
    3. Write temp file for parser.
    4. Route to correct parser engine.
    5. Route parsed text through context engine (direct / RAG).
    6. Query LLM and return answer.
    7. Clean up temp files.
    """

    def upload_and_store(self, filename: str, data: bytes) -> UploadResponse:
        """
        Validate and persist an uploaded file.

        Parameters
        ----------
        filename : str
            Original filename.
        data : bytes
            File content.

        Returns
        -------
        UploadResponse
        """
        file_type = validate_file(filename, data)
        file_id, storage_path = storage_client.upload(data, filename)

        return UploadResponse(
            file_id=file_id,
            filename=filename,
            file_type=file_type,
            size_bytes=len(data),
            storage_path=storage_path,
        )

    def parse_document(self, file_id: str, filename: str, file_type: FileType, data: bytes) -> ParsedContent:
        """
        Parse an uploaded document into structured text.

        Parameters
        ----------
        file_id : str
            UUID of the stored file.
        filename : str
            Original filename.
        file_type : FileType
            Validated file type.
        data : bytes
            Raw file bytes.

        Returns
        -------
        ParsedContent
        """
        ext = Path(filename).suffix.lower()
        tmp_path = storage_client.get_temp_path(file_id, ext, data)

        try:
            with temp_file_scope(tmp_path) as path:
                result = parser_router.route(path, file_type)
        except Exception:
            # Ensure cleanup even if temp_file_scope fails
            storage_client.cleanup_temp_path(tmp_path)
            raise

        token_count = count_tokens(result.text)
        strategy = _STRATEGY_MAP.get(result.strategy, ProcessingStrategy.NATIVE_PDF)

        return ParsedContent(
            file_id=file_id,
            filename=filename,
            file_type=file_type,
            strategy=strategy,
            text=result.text,
            token_count=token_count,
            page_count=result.page_count,
            metadata=result.metadata,
        )

    def answer_query(
        self,
        parsed: ParsedContent,
        query: str,
    ) -> AnswerResponse:
        """
        Route parsed content through context engine and query the LLM.

        Parameters
        ----------
        parsed : ParsedContent
            Parsed document content.
        query : str
            User question.

        Returns
        -------
        AnswerResponse
        """
        start = time.perf_counter()

        # Context routing (direct injection vs. ephemeral RAG)
        ctx = context_router.route(parsed.text, query)

        # LLM query
        answer = query_llm(ctx.prompt_context, query)

        elapsed_ms = (time.perf_counter() - start) * 1000

        return AnswerResponse(
            file_id=parsed.file_id,
            filename=parsed.filename,
            query=query,
            answer=answer,
            context_strategy=ctx.strategy,
            token_count=ctx.token_count,
            chunks_used=ctx.chunks_used,
            processing_time_ms=round(elapsed_ms, 2),
            metadata=parsed.metadata,
        )

    def process_full_pipeline(
        self,
        filename: str,
        data: bytes,
        query: str,
    ) -> AnswerResponse:
        """
        Execute the complete pipeline: validate → store → parse → route → answer.

        Parameters
        ----------
        filename : str
            Original filename.
        data : bytes
            File content.
        query : str
            User question.

        Returns
        -------
        AnswerResponse
        """
        logger.info("=== Pipeline start: %s ===", filename)

        # 1. Validate & store
        upload_resp = self.upload_and_store(filename, data)

        # 2. Parse
        parsed = self.parse_document(
            file_id=upload_resp.file_id,
            filename=filename,
            file_type=upload_resp.file_type,
            data=data,
        )

        # 3. Answer
        answer = self.answer_query(parsed, query)

        logger.info(
            "=== Pipeline complete: %s | strategy=%s | context=%s | %.0fms ===",
            filename,
            parsed.strategy.value,
            answer.context_strategy.value,
            answer.processing_time_ms,
        )

        return answer


# Module-level singleton
orchestrator = Orchestrator()
