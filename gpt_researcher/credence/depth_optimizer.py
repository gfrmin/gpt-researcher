"""SearchDepthOptimizer: VOI-based early stopping for sub-query execution.

Phase 3: Frames search depth as a multiple-choice decision: continue searching
vs stop and write. After each batch of sub-query results, computes VOI of
additional searches. Coverage priors are Beta-distributed and learnable.

Tools are context-sensitive: they parse context length and completion ratio
from the structured question text and vote conditionally. This gives the
VOI framework genuine information gain to work with -- a tool that always
votes the same way provides zero bits and will never be queried.
"""

from __future__ import annotations

import logging
import re

import numpy as np
from numpy.typing import NDArray

from credence_router.router import Router
from credence_router.tool import Tool

from .categories import RESEARCH_CATEGORIES

logger = logging.getLogger(__name__)

_DEPTH_CANDIDATES = ("search_more", "stop_and_write")

_PRIOR_STRENGTH = 10.0

# Regex to extract context signals from the structured depth question
_CONTEXT_RE = re.compile(r"Context gathered: (\d+) chars from (\d+) sub-queries")
_REMAINING_RE = re.compile(r"Remaining sub-queries: (\d+)")

# Thresholds for context-sensitive voting
_MIN_CONTEXT_CHARS = 800   # Below this, search_more is confident
_GOOD_CONTEXT_CHARS = 1500  # Above this, stop_and_write is confident
_MIN_COMPLETED = 2          # Need at least this many before stopping is considered


def _parse_context_signals(question: str) -> tuple[int, int, int]:
    """Extract (context_chars, completed, remaining) from structured question."""
    ctx_match = _CONTEXT_RE.search(question)
    rem_match = _REMAINING_RE.search(question)
    context_chars = int(ctx_match.group(1)) if ctx_match else 0
    completed = int(ctx_match.group(2)) if ctx_match else 0
    remaining = int(rem_match.group(1)) if rem_match else 1
    return context_chars, completed, remaining


class SearchMoreTool:
    """Tool that votes for continuing search when context seems insufficient.

    Context-sensitive: votes search_more when context is short, abstains when
    context is plentiful. This conditional behavior gives the VOI framework
    non-trivial information gain when querying this tool.
    """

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

        context_chars, completed, remaining = _parse_context_signals(question)

        # Vote for more search when context is clearly insufficient
        if context_chars < _MIN_CONTEXT_CHARS or completed < _MIN_COMPLETED:
            return idx

        # Abstain when context looks sufficient -- let the stop tool decide
        return None

    def coverage(self, categories: tuple[str, ...]) -> NDArray[np.float64]:
        return np.clip(self._cov_alpha / (self._cov_alpha + self._cov_beta), 0.1, 1.0)

    def update_coverage(self, category_posterior: NDArray[np.float64], was_useful: bool) -> None:
        if was_useful:
            self._cov_alpha += category_posterior
        else:
            self._cov_beta += category_posterior


class StopAndWriteTool:
    """Tool that votes for stopping search when context seems sufficient.

    Context-sensitive: votes stop_and_write when enough context has been
    gathered and enough sub-queries completed. Abstains when context is sparse.
    """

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

        context_chars, completed, remaining = _parse_context_signals(question)

        # Vote to stop when context is substantial and we've completed enough
        if context_chars >= _GOOD_CONTEXT_CHARS and completed >= _MIN_COMPLETED:
            return idx

        # Abstain when context is insufficient -- let the search tool decide
        return None

    def coverage(self, categories: tuple[str, ...]) -> NDArray[np.float64]:
        return np.clip(self._cov_alpha / (self._cov_alpha + self._cov_beta), 0.1, 1.0)

    def update_coverage(self, category_posterior: NDArray[np.float64], was_useful: bool) -> None:
        if was_useful:
            self._cov_alpha += category_posterior
        else:
            self._cov_beta += category_posterior


class SearchDepthOptimizer:
    """Decides whether to continue searching or stop and write.

    Uses context-sensitive tools (SearchMoreTool, StopAndWriteTool) that vote
    based on context length and completion ratio. The Router provides category
    inference and feedback learning; the binary decision uses direct tool
    polling because VOI degenerates for n=2 candidates with uninformative
    reliability priors (Beta(1,1) yields r=0.5, making all posteriors trivial).

    Decision logic:
    - Both tools are queried with structured context signals
    - If only one tool votes, that vote wins
    - If both vote (or neither), category-weighted coverage priors break the tie
    - Cost-awareness: search_more only wins ties when cost_scale is low (high effort)
    """

    def __init__(
        self,
        categories: tuple[str, ...] = RESEARCH_CATEGORIES,
        latency_weight: float = 0.0,
        scoring: object | None = None,
        cost_scale: float = 1.0,
    ):
        self._categories = categories
        self._cost_scale = cost_scale
        self._search_tool = SearchMoreTool(categories, cost_scale=cost_scale)
        self._stop_tool = StopAndWriteTool(categories)
        self._tools: list[Tool] = [self._search_tool, self._stop_tool]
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

        # Build a structured question with context signals the tools can parse
        context_len = len(context_so_far) if context_so_far else 0
        depth_question = (
            f"Research query: {query}. "
            f"Context gathered: {context_len} chars from {queries_completed} sub-queries. "
            f"Remaining sub-queries: {queries_remaining}. "
            f"Should we search more or stop and write?"
        )

        # Poll tools directly — VOI degenerates for binary decisions with
        # cold-start reliability (Beta(1,1) => r=0.5 => zero info gain).
        search_vote = self._search_tool.query(depth_question, _DEPTH_CANDIDATES)
        stop_vote = self._stop_tool.query(depth_question, _DEPTH_CANDIDATES)

        if search_vote is not None and stop_vote is None:
            should_continue = True
        elif stop_vote is not None and search_vote is None:
            should_continue = False
        else:
            # Ambiguous gap (800-1500 chars): use learned stop-coverage and
            # cost awareness to break the tie. Coverage updates via learning.
            avg_stop_coverage = float(np.mean(self._stop_tool.coverage(self._categories)))
            cost_bias = min(self._cost_scale / 50.0, 1.0)
            should_continue = avg_stop_coverage + cost_bias < 0.7

        # Record through Router for feedback learning
        self._router.solve(question=depth_question, candidates=_DEPTH_CANDIDATES)

        logger.info(
            f"Depth optimizer: {'continue' if should_continue else 'stop'} "
            f"(cost_scale={self._cost_scale:.1f}, "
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
