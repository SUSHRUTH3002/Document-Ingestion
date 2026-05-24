"""
FastAPI application factory.

Creates and configures the main FastAPI app with CORS middleware,
exception handlers, and API routes.
"""

from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import router
from app.config import setup_logging
from app.exceptions import DocumentIngestionError

setup_logging()
logger = logging.getLogger(__name__)


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="Multimodal Document Ingestion System",
        description=(
            "Production-ready system for ingesting, parsing, and querying "
            "PDFs, Word documents, and images using dynamic context management "
            "and LLM integration."
        ),
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # ---- CORS ----
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ---- Exception handlers ----
    @app.exception_handler(DocumentIngestionError)
    async def ingestion_error_handler(
        request: Request, exc: DocumentIngestionError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={"error": exc.message, "detail": exc.detail},
        )

    # ---- Routes ----
    app.include_router(router)

    @app.get("/", tags=["Root"])
    async def root() -> dict[str, str]:
        return {
            "service": "Multimodal Document Ingestion System",
            "version": "1.0.0",
            "docs": "/docs",
        }

    logger.info("FastAPI application created successfully")
    return app


app = create_app()
