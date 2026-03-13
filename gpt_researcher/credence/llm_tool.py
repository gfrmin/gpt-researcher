"""LLMTool: wraps LLM tiers as credence-router Tools for model selection routing.

Phase 2: Routes each LLM call to the optimal model tier (fast vs smart vs strategic)
based on task complexity, learned per-category reliability, and cost.
Coverage priors are Beta-distributed and learnable from feedback.
"""

from __future__ import annotations

import re

import numpy as np
from numpy.typing import NDArray

# Task hint to preferred tier mapping for LLM routing votes
_TASK_HINT_TIER_MAP = {
    "summarize": "fast",
    "agent_selection": "fast",
    "source_curation": "fast",
    "subtopic_generation": "smart",
    "introduction_writing": "smart",
    "conclusion_writing": "smart",
    "report_writing": "smart",
    "query_planning": "strategic",
}

# Task hint to category mapping for LLM routing
_TASK_CATEGORIES = {
    "summarize": "general",
    "report_writing": "general",
    "query_planning": "technical",
    "agent_selection": "general",
    "subtopic_generation": "general",
    "source_curation": "general",
    "conclusion_writing": "general",
    "introduction_writing": "general",
}

# Coverage priors for LLM tiers across task complexity categories
# Categories here represent task complexity: simple, moderate, complex
_LLM_TIER_COVERAGE = {
    "fast": {
        "scientific": 0.4, "medical": 0.4, "news": 0.8, "technical": 0.4,
        "historical": 0.6, "legal": 0.3, "statistical": 0.3, "general": 0.8,
    },
    "smart": {
        "scientific": 0.85, "medical": 0.8, "news": 0.85, "technical": 0.85,
        "historical": 0.8, "legal": 0.8, "statistical": 0.7, "general": 0.9,
    },
    "strategic": {
        "scientific": 0.9, "medical": 0.85, "news": 0.7, "technical": 0.9,
        "historical": 0.75, "legal": 0.85, "statistical": 0.85, "general": 0.8,
    },
}

# Approximate cost per 1K tokens for each tier (rough averages)
_LLM_TIER_COSTS = {
    "fast": 0.0003,       # ~gpt-4o-mini pricing
    "smart": 0.005,       # ~gpt-4.1 pricing
    "strategic": 0.003,   # ~o4-mini pricing
}

_STOP_WORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "shall",
    "should", "may", "might", "must", "can", "could", "of", "in", "to",
    "for", "with", "on", "at", "by", "from", "as", "into", "through",
    "and", "but", "or", "not", "so", "if", "when", "what", "which",
    "who", "how", "this", "that", "it", "its", "they", "them", "their",
    "we", "you", "your", "he", "she", "his", "her", "my", "our",
})

_PRIOR_STRENGTH = 10.0


def _extract_keywords(text: str) -> frozenset[str]:
    return frozenset(
        t for t in re.findall(r"[a-z]{3,}", text.lower()) if t not in _STOP_WORDS
    )


class LLMTool:
    """Wraps an LLM tier as a credence-router Tool for model selection.

    Satisfies the Tool protocol. The query() method does keyword-based
    complexity estimation (zero cost). Used by Router.solve() to pick
    the optimal model tier per task. Coverage is Beta-distributed and learnable.
    """

    def __init__(self, tier: str, model_name: str, categories: tuple[str, ...], cost_scale: float = 1.0):
        """
        Args:
            tier: One of "fast", "smart", "strategic"
            model_name: The actual model name (e.g. "gpt-4o-mini")
            categories: Research category tuple
            cost_scale: Multiplier converting dollar costs to utility units
        """
        self._tier = tier
        self._model_name = model_name
        self._categories = categories
        self._cost_scale = cost_scale

        # Beta(alpha, beta) per category for learnable coverage
        prior_dict = _LLM_TIER_COVERAGE.get(
            self._tier,
            {cat: 0.5 for cat in categories},
        )
        self._cov_alpha = np.array(
            [prior_dict.get(c, 0.5) * _PRIOR_STRENGTH for c in categories],
            dtype=np.float64,
        )
        self._cov_beta = np.array(
            [(1.0 - prior_dict.get(c, 0.5)) * _PRIOR_STRENGTH for c in categories],
            dtype=np.float64,
        )

    @property
    def name(self) -> str:
        return self._tier

    @property
    def cost(self) -> float:
        return _LLM_TIER_COSTS.get(self._tier, 0.005) * self._cost_scale

    @property
    def latency(self) -> float:
        latencies = {"fast": 0.5, "smart": 2.0, "strategic": 5.0}
        return latencies.get(self._tier, 2.0)

    def query(self, question: str, candidates: tuple[str, ...]) -> int | None:
        """Vote for this tier based on task_hint extraction.

        The question is formatted as "Task: {task_hint}. {context}" by
        CredenceManager.route_llm(). Extracts the hint and votes for self
        if _TASK_HINT_TIER_MAP maps it to this tier, else abstains.
        Falls back to prompt length heuristic when no hint is found.

        Returns the index of this tier in candidates, or None.
        """
        try:
            idx = candidates.index(self._tier)
        except ValueError:
            return None

        # Extract task_hint from "Task: {hint}. ..."
        m = re.match(r"Task:\s*(\w+)", question)
        if m:
            hint = m.group(1)
            preferred_tier = _TASK_HINT_TIER_MAP.get(hint)
            if preferred_tier == self._tier:
                return idx
            return None

        # Fallback: prompt length heuristic
        length = len(question)
        inferred = "fast" if length < 200 else ("smart" if length <= 1000 else "strategic")
        if inferred == self._tier:
            return idx
        return None

    def coverage(self, categories: tuple[str, ...]) -> NDArray[np.float64]:
        """Return per-category coverage probabilities from Beta posteriors."""
        return np.clip(self._cov_alpha / (self._cov_alpha + self._cov_beta), 0.1, 1.0)

    def update_coverage(self, category_posterior: NDArray[np.float64], was_useful: bool) -> None:
        """Update Beta coverage posteriors with soft category assignment."""
        if was_useful:
            self._cov_alpha += category_posterior
        else:
            self._cov_beta += category_posterior
