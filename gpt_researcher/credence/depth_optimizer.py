"""SearchDepthOptimizer: VOI-based early stopping for sub-query execution.

Phase 3: Frames search depth as a multiple-choice decision: continue searching
vs stop and write. After each batch of sub-query results, computes VOI of
additional searches. Coverage priors are Beta-distributed and learnable.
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

_PRIOR_STRENGTH = 10.0


class SearchMoreTool:
    """Tool that votes for continuing search when context seems insufficient."""

    def __init__(
        self,
        categories: tuple[str, ...] = RESEARCH_CATEGORIES,
        cost_scale: float = 1.0,
        search_cost: float = 0.012,
    ):
        self._cost_scale = cost_scale
        self._search_cost = search_cost
        prior = 0.6
        self._cov_alpha = np.full(len(categories), prior * _PRIOR_STRENGTH, dtype=np.float64)
        self._cov_beta = np.full(len(categories), (1.0 - prior) * _PRIOR_STRENGTH, dtype=np.float64)

    @property
    def name(self) -> str:
        return "search_more"

    @property
    def cost(self) -> float:
        return self._search_cost * self._cost_scale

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
        return np.clip(self._cov_alpha / (self._cov_alpha + self._cov_beta), 0.1, 1.0)

    def update_coverage(self, category_posterior: NDArray[np.float64], was_useful: bool) -> None:
        if was_useful:
            self._cov_alpha += category_posterior
        else:
            self._cov_beta += category_posterior


class StopAndWriteTool:
    """Tool that votes for stopping search when context seems sufficient."""

    def __init__(self, categories: tuple[str, ...] = RESEARCH_CATEGORIES):
        priors = {
            "scientific": 0.3, "medical": 0.3, "news": 0.7, "technical": 0.4,
            "historical": 0.5, "legal": 0.3, "statistical": 0.3, "general": 0.7,
        }
        self._cov_alpha = np.array(
            [priors.get(cat, 0.5) * _PRIOR_STRENGTH for cat in categories],
            dtype=np.float64,
        )
        self._cov_beta = np.array(
            [(1.0 - priors.get(cat, 0.5)) * _PRIOR_STRENGTH for cat in categories],
            dtype=np.float64,
        )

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
        return np.clip(self._cov_alpha / (self._cov_alpha + self._cov_beta), 0.1, 1.0)

    def update_coverage(self, category_posterior: NDArray[np.float64], was_useful: bool) -> None:
        if was_useful:
            self._cov_alpha += category_posterior
        else:
            self._cov_beta += category_posterior


class SearchDepthOptimizer:
    """Decides whether to continue searching or stop and write.

    Uses a Router with two tools (search_more, stop_and_write) to make
    VOI-based decisions about search depth.
    """

    def __init__(
        self,
        categories: tuple[str, ...] = RESEARCH_CATEGORIES,
        latency_weight: float = 0.0,
        scoring: object | None = None,
        cost_scale: float = 1.0,
    ):
        self._categories = categories
        self._tools: list[Tool] = [
            SearchMoreTool(categories, cost_scale=cost_scale),
            StopAndWriteTool(categories),
        ]
        router_kwargs: dict = {
            "tools": self._tools,
            "categories": categories,
            "latency_weight": latency_weight,
        }
        if scoring is not None:
            router_kwargs["scoring"] = scoring
        self._router = Router(**router_kwargs)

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

    @property
    def tools(self) -> list[Tool]:
        return self._tools
