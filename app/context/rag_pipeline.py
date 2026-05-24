"""
Ephemeral RAG pipeline & context routing engine.

Decides whether document text can be injected directly into the LLM
prompt or must go through chunk → embed → retrieve → inject.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from app.config import settings
from app.context.text_splitter import RecursiveCharacterTextSplitter
from app.context.token_manager import count_tokens, fits_context_window
from app.context.vector_store import VectorStore
from app.models.schemas import ContextStrategy

logger = logging.getLogger(__name__)


@dataclass
class ContextResult:
    """Output of the context routing engine."""

    prompt_context: str
    strategy: ContextStrategy
    token_count: int
    chunks_used: int | None = None


class ContextRouter:
    """
    Routes parsed document text through either direct injection
    or the ephemeral RAG pipeline based on token count.
    """

    def __init__(self) -> None:
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )

    def route(self, text: str, query: str) -> ContextResult:
        """
        Build the optimal prompt context for the LLM.

        Parameters
        ----------
        text : str
            Full parsed document text.
        query : str
            User question.

        Returns
        -------
        ContextResult
            The text to inject into the prompt and the strategy used.
        """
        token_count = count_tokens(text)

        if fits_context_window(text):
            logger.info("Direct injection — text fits context window (%d tokens)", token_count)
            return ContextResult(
                prompt_context=text,
                strategy=ContextStrategy.DIRECT_INJECTION,
                token_count=token_count,
            )

        logger.info(
            "Ephemeral RAG triggered — text exceeds window (%d tokens > %d limit)",
            token_count,
            settings.context_window_tokens,
        )
        return self._ephemeral_rag(text, query)

    def _ephemeral_rag(self, text: str, query: str) -> ContextResult:
        """
        Chunk → embed → retrieve → inject.

        Parameters
        ----------
        text : str
            Full document text.
        query : str
            User query for similarity search.

        Returns
        -------
        ContextResult
        """
        # 1. Chunk
        chunks = self._splitter.split(text)
        logger.info("Chunked document into %d pieces", len(chunks))

        # 2. Index
        store = VectorStore()
        store.index(chunks)

        # 3. Retrieve
        relevant_chunks = store.search(query, top_k=settings.top_k_chunks)

        # 4. Build context
        joined = "\n\n---\n\n".join(relevant_chunks)
        token_count = count_tokens(joined)

        logger.info(
            "RAG retrieved %d chunks (%d tokens)",
            len(relevant_chunks),
            token_count,
        )

        return ContextResult(
            prompt_context=joined,
            strategy=ContextStrategy.EPHEMERAL_RAG,
            token_count=token_count,
            chunks_used=len(relevant_chunks),
        )


# Module-level singleton
context_router = ContextRouter()
