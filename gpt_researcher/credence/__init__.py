"""credence-router integration for GPT-Researcher.

Provides VOI-based intelligent routing for retrievers, LLM model selection,
and search depth optimization. All features are opt-in via CREDENCE_* config keys.
"""

from __future__ import annotations

from .manager import CredenceManager

__all__ = ["CredenceManager"]
