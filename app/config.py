"""
Application configuration module.

Loads settings from environment variables with sensible defaults
for local development. Uses pydantic-settings for validation.
"""

import logging
import os
from pathlib import Path
from typing import Optional

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Global application settings loaded from environment / .env file."""

    # --- MinIO ---
    minio_endpoint: str = "localhost:9000"
    minio_access_key: str = "minioadmin"
    minio_secret_key: str = "minioadmin"
    minio_bucket_name: str = "document-ingestion"
    minio_secure: bool = False

    # --- LLM ---
    llm_model: str = "gemini/gemini-2.5-flash"
    openai_api_key: Optional[str] = None
    anthropic_api_key: Optional[str] = None
    gemini_api_key: Optional[str] = None
    azure_api_key: Optional[str] = None
    azure_api_base: Optional[str] = None

    # --- Embedding ---
    embedding_model: Optional[str] = None  # None => use local sentence-transformers
    use_local_embeddings: bool = True

    # --- App ---
    max_file_size_mb: int = 50
    context_window_tokens: int = 10_000
    chunk_size: int = 1000
    chunk_overlap: int = 200
    top_k_chunks: int = 3
    log_level: str = "INFO"

    # --- Server ---
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    # --- Storage ---
    local_tmp_dir: str = str(Path(os.environ.get("TEMP", "/tmp")) / "doc_ingestion")

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"


settings = Settings()


def setup_logging() -> None:
    """Configure structured logging for the application."""
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)-30s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
