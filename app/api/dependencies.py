"""
FastAPI dependency injection utilities.
"""

from __future__ import annotations

from app.orchestrator.core import Orchestrator, orchestrator


def get_orchestrator() -> Orchestrator:
    """Return the global orchestrator instance."""
    return orchestrator
