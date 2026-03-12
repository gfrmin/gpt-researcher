"""SearchDepthOptimizer: VOI-based early stopping for sub-query execution.

Phase 3: Frames search depth as a multiple-choice decision: continue searching
vs stop and write. After each batch of sub-query results, computes VOI of
additional searches.
"""

from __future__ import annotations

import logging

import numpy as np
from numpy.typing import NDArray

from credence_router.router import Router
from credence_router.tool import Tool

from .categories import RESEARCH_CATEGORIES

logger = logging.getLogger(__name__)

_DEPTH_CANDIDATES = ("search_more", "stop_and_write")


class SearchMoreTool:
    """Tool that votes for continuing search when context seems insufficient."""

    @property
    def name(self) -> str:
        return "search_more"

    @property
    def cost(self) -> float:
        return 0.01  # Approximate cost of one more search batch

    @property
    def latency(self) -> float:
        return 3.0  # Approximate time for one more search batch

    def query(self, question: str, candidates: tuple[str, ...]) -> int | None:
        try:
            idx = candidates.index("search_more")
        except ValueError:
            return None
        # Always vote for more search — the posterior will decide
        return idx

    def coverage(self, categories: tuple[str, ...]) -> NDArray[np.float64]:
        # Moderate coverage — searching more is moderately useful across categories
        return np.full(len(categories), 0.6, dtype=np.float64)


class StopAndWriteTool:
    """Tool that votes for stopping search when context seems sufficient."""

    @property
    def name(self) -> str:
        return "stop_and_write"

    @property
    def cost(self) -> float:
        return 0.0  # No cost to stop

    @property
    def latency(self) -> float:
        return 0.0

    def query(self, question: str, candidates: tuple[str, ...]) -> int | None:
        try:
            idx = candidates.index("stop_and_write")
        except ValueError:
            return None
        # Vote to stop — the posterior will decide
        return idx

    def coverage(self, categories: tuple[str, ...]) -> NDArray[np.float64]:
        # High coverage for general topics (likely sufficient), lower for specialized
        priors = {
            "scientific": 0.3, "medical": 0.3, "news": 0.7, "technical": 0.4,
            "historical": 0.5, "legal": 0.3, "statistical": 0.3, "general": 0.7,
        }
        return np.array(
            [priors.get(cat, 0.5) for cat in categories],
            dtype=np.float64,
        )


class SearchDepthOptimizer:
    """Decides whether to continue searching or stop and write.

    Uses a Router with two tools (search_more, stop_and_write) to make
    VOI-based decisions about search depth.
    """

    def __init__(
        self,
        categories: tuple[str, ...] = RESEARCH_CATEGORIES,
        latency_weight: float = 0.0,
    ):
        self._categories = categories
        tools: list[Tool] = [SearchMoreTool(), StopAndWriteTool()]
        self._router = Router(
            tools=tools,
            categories=categories,
            latency_weight=latency_weight,
        )

    def should_continue_searching(
        self,
        query: str,
        context_so_far: str,
        queries_completed: int,
        queries_remaining: int,
    ) -> bool:
        """Decide whether to continue searching for more sub-queries.

        Args:
            query: The original research query
            context_so_far: Accumulated context from completed sub-queries
            queries_completed: Number of sub-queries already processed
            queries_remaining: Number of sub-queries left to process

        Returns:
            True if more searching is worthwhile, False to stop
        """
        if queries_remaining == 0:
            return False

        # Build a question that captures the current state
        context_len = len(context_so_far) if context_so_far else 0
        depth_question = (
            f"Research query: {query}. "
            f"Context gathered: {context_len} chars from {queries_completed} sub-queries. "
            f"Remaining sub-queries: {queries_remaining}. "
            f"Should we search more or stop and write?"
        )

        answer = self._router.solve(
            question=depth_question,
            candidates=_DEPTH_CANDIDATES,
        )

        should_continue = answer.choice_text == "search_more"
        logger.info(
            f"Depth optimizer: {'continue' if should_continue else 'stop'} "
            f"(confidence={answer.confidence:.3f}, "
            f"completed={queries_completed}, remaining={queries_remaining})"
        )
        return should_continue

    def report_outcome(self, correct: bool) -> None:
        """Report whether the search depth decision was good."""
        self._router.report_outcome(correct)

    @property
    def router(self) -> Router:
        return self._router
