"""
Token counting & management using ``tiktoken``.

Provides precise token-length calculations for routing decisions
(direct injection vs. ephemeral RAG).
"""

from __future__ import annotations

import logging

import tiktoken

from app.config import settings

logger = logging.getLogger(__name__)

# cl100k_base is used by GPT-4 / GPT-3.5-turbo / text-embedding-ada-002
_ENCODING = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    """
    Count the number of tokens in ``text`` using the cl100k_base tokenizer.

    Parameters
    ----------
    text : str
        Input string.

    Returns
    -------
    int
        Token count.
    """
    return len(_ENCODING.encode(text, disallowed_special=()))


def fits_context_window(text: str) -> bool:
    """
    Return True if the text fits within the configured context window.

    Parameters
    ----------
    text : str
        Document text.

    Returns
    -------
    bool
    """
    token_count = count_tokens(text)
    fits = token_count < settings.context_window_tokens
    logger.info(
        "Token count: %d | Window: %d | Fits: %s",
        token_count,
        settings.context_window_tokens,
        fits,
    )
    return fits
