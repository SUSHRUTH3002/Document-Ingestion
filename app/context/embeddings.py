"""
Embedding service — local ``sentence-transformers`` with optional
API-based fallback via LiteLLM.

Provides a unified interface for generating document / query embeddings
used by the in-memory vector store.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from app.config import settings
from app.exceptions import EmbeddingException

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Lazy-loaded local model (heavy — only instantiated on first use)
# ---------------------------------------------------------------------------
_local_model: Optional[object] = None
_EMBEDDING_DIM: int = 384  # all-MiniLM-L6-v2 dimension


def _get_local_model():  # type: ignore[no-untyped-def]
    """Lazy-load the sentence-transformers model."""
    global _local_model
    if _local_model is None:
        try:
            from sentence_transformers import SentenceTransformer
            _local_model = SentenceTransformer("all-MiniLM-L6-v2")
            logger.info("Loaded local embedding model: all-MiniLM-L6-v2")
        except Exception as exc:
            logger.warning("Failed to load sentence-transformers model: %s", exc)
            _local_model = None
    return _local_model


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def embed_texts(texts: list[str]) -> np.ndarray:
    """
    Generate embedding vectors for a list of texts.

    Tries local sentence-transformers first, then LiteLLM API, then
    falls back to deterministic mock embeddings.

    Parameters
    ----------
    texts : list[str]
        Texts to embed.

    Returns
    -------
    np.ndarray
        Matrix of shape ``(len(texts), embedding_dim)``.
    """
    if not texts:
        return np.empty((0, _EMBEDDING_DIM), dtype=np.float32)

    # ---- Strategy 1: Local sentence-transformers ----
    if settings.use_local_embeddings:
        model = _get_local_model()
        if model is not None:
            try:
                vectors = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)  # type: ignore[union-attr]
                return np.asarray(vectors, dtype=np.float32)
            except Exception as exc:
                logger.warning("Local embedding failed: %s — trying API fallback", exc)

    # ---- Strategy 2: LiteLLM embedding API ----
    if settings.embedding_model:
        try:
            import litellm
            response = litellm.embedding(
                model=settings.embedding_model,
                input=texts,
            )
            vectors = [item["embedding"] for item in response.data]  # type: ignore[union-attr]
            return np.asarray(vectors, dtype=np.float32)
        except Exception as exc:
            logger.warning("LiteLLM embedding failed: %s — using mock", exc)

    # ---- Strategy 3: Deterministic mock embeddings ----
    logger.info("Using mock embeddings (dim=%d)", _EMBEDDING_DIM)
    return _mock_embed(texts)


def embed_query(query: str) -> np.ndarray:
    """
    Generate an embedding vector for a single query string.

    Parameters
    ----------
    query : str
        Query text.

    Returns
    -------
    np.ndarray
        1-D vector of shape ``(embedding_dim,)``.
    """
    result = embed_texts([query])
    return result[0]


# ---------------------------------------------------------------------------
# Mock embedding (deterministic hash-based)
# ---------------------------------------------------------------------------

def _mock_embed(texts: list[str]) -> np.ndarray:
    """
    Generate deterministic pseudo-embeddings by hashing text.

    NOT suitable for production — only for dev/test when no model
    or API is available.
    """
    import hashlib
    vectors = []
    for text in texts:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        # Expand hash to fill embedding_dim
        repeats = (_EMBEDDING_DIM * 4) // len(digest) + 1
        raw = (digest * repeats)[: _EMBEDDING_DIM * 4]
        vec = np.frombuffer(raw, dtype=np.float32)[: _EMBEDDING_DIM].copy()
        # Normalize
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        vectors.append(vec)
    return np.stack(vectors)
