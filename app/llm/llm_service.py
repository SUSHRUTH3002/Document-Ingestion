"""
LLM service — unified interface via ``litellm``.

Supports switching between OpenAI, Anthropic, Gemini, Azure, and
any other provider supported by LiteLLM by simply changing the
``LLM_MODEL`` environment variable.

Includes a mock fallback for zero-cost local development.
"""

from __future__ import annotations

import logging
from typing import Optional

from app.config import settings
from app.exceptions import LLMException

logger = logging.getLogger(__name__)

# System prompt template
_SYSTEM_PROMPT = (
    "You are an expert document analysis assistant. "
    "Review the attached document context carefully and answer the user's question "
    "based solely on the provided content. If the answer is not in the context, "
    "say so clearly."
)


def build_prompt(context: str, query: str) -> list[dict[str, str]]:
    """
    Build the messages array for the LLM call.

    Parameters
    ----------
    context : str
        Extracted / retrieved document text.
    query : str
        User question.

    Returns
    -------
    list[dict[str, str]]
        Messages in OpenAI chat format.
    """
    return [
        {
            "role": "system",
            "content": f"{_SYSTEM_PROMPT}\n\nDocument Context:\n\n{context}",
        },
        {
            "role": "user",
            "content": query,
        },
    ]


def query_llm(context: str, query: str) -> str:
    """
    Send the document context + user query to the configured LLM.

    Tries LiteLLM first, then falls back to a mock response.

    Parameters
    ----------
    context : str
        Document text (full or RAG chunks).
    query : str
        User question.

    Returns
    -------
    str
        LLM response text.
    """
    messages = build_prompt(context, query)

    # ---- Try real LLM via LiteLLM ----
    try:
        import litellm

        litellm.set_verbose = False

        response = litellm.completion(
            model=settings.llm_model,
            messages=messages,
            temperature=0.2,
            max_tokens=2048,
        )
        answer: str = response.choices[0].message.content  # type: ignore[union-attr]
        logger.info("LLM response received (%d chars)", len(answer))
        return answer

    except Exception as exc:
        logger.warning("LiteLLM call failed: %s — using mock response", exc)

    # ---- Mock fallback ----
    return _mock_response(context, query)


def _mock_response(context: str, query: str) -> str:
    """
    Generate a structured mock answer when no LLM API is configured.

    Returns a response that clearly indicates it is a mock, while
    still demonstrating the system's pipeline works end-to-end.
    """
    context_preview = context[:500] + ("..." if len(context) > 500 else "")
    return (
        "**[Mock LLM Response]**\n\n"
        f"**Your question:** {query}\n\n"
        "**Analysis:** No LLM API key is configured. Set `LLM_MODEL` and the "
        "corresponding API key in your `.env` file to get real answers.\n\n"
        "**Document context preview (first 500 chars):**\n"
        f"```\n{context_preview}\n```\n\n"
        "To enable real LLM responses, configure one of:\n"
        "- `OPENAI_API_KEY` with `LLM_MODEL=gpt-4o-mini`\n"
        "- `ANTHROPIC_API_KEY` with `LLM_MODEL=claude-3-5-sonnet-20241022`\n"
        "- `GEMINI_API_KEY` with `LLM_MODEL=gemini/gemini-1.5-flash`\n"
    )
