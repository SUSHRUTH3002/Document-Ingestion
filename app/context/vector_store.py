"""
In-memory vector store using NumPy cosine similarity.

Lightweight alternative to Chroma / FAISS for the ephemeral RAG
pipeline — all data lives only for the duration of the request.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

from app.config import settings
from app.context.embeddings import embed_query, embed_texts

logger = logging.getLogger(__name__)


@dataclass
class VectorStore:
    """
    Ephemeral in-memory vector store.

    Stores chunk texts alongside their embedding vectors and supports
    cosine-similarity retrieval.
    """

    chunks: list[str] = field(default_factory=list)
    vectors: np.ndarray = field(default_factory=lambda: np.empty((0, 0), dtype=np.float32))

    def index(self, chunks: list[str]) -> None:
        """
        Embed and index a list of text chunks.

        Parameters
        ----------
        chunks : list[str]
            Text chunks produced by the text splitter.
        """
        if not chunks:
            logger.warning("No chunks to index")
            return

        self.chunks = chunks
        self.vectors = embed_texts(chunks)
        logger.info("Indexed %d chunks (vector shape: %s)", len(chunks), self.vectors.shape)

    def search(self, query: str, top_k: int = settings.top_k_chunks) -> list[str]:
        """
        Retrieve the top-k most relevant chunks for a query.

        Parameters
        ----------
        query : str
            User query.
        top_k : int
            Number of chunks to return.

        Returns
        -------
        list[str]
            Top-k chunks ordered by descending cosine similarity.
        """
        if len(self.chunks) == 0:
            return []

        query_vec = embed_query(query)  # shape: (dim,)
        # Cosine similarity: dot product of normalized vectors
        # Normalize stored vectors
        norms = np.linalg.norm(self.vectors, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)
        normed = self.vectors / norms

        q_norm = np.linalg.norm(query_vec)
        if q_norm > 0:
            query_vec = query_vec / q_norm

        similarities = normed @ query_vec  # shape: (n_chunks,)
        top_indices = np.argsort(similarities)[::-1][:top_k]

        results = [self.chunks[i] for i in top_indices]
        logger.info(
            "Retrieved %d chunks (top similarity: %.4f)",
            len(results),
            float(similarities[top_indices[0]]) if len(top_indices) > 0 else 0.0,
        )
        return results
