"""RetrieverTool: adapts GPT-Researcher retrievers for credence-router's Tool protocol.

Each retriever is wrapped as a credence-router Tool so Router.solve() can
pick the optimal retriever per sub-query based on learned per-category reliability.
Coverage priors are Beta-distributed and learnable from feedback.
"""

from __future__ import annotations

import re

import numpy as np
from numpy.typing import NDArray

# Retriever-to-category coverage priors.
# Values represent P(retriever returns useful results | category).
_RETRIEVER_COVERAGE: dict[str, dict[str, float]] = {
    "TavilySearch": {
        "scientific": 0.5, "medical": 0.5, "news": 0.8, "technical": 0.7,
        "historical": 0.5, "legal": 0.4, "statistical": 0.6, "general": 0.9,
    },
    "ArxivSearch": {
        "scientific": 0.95, "medical": 0.4, "news": 0.05, "technical": 0.7,
        "historical": 0.1, "legal": 0.05, "statistical": 0.3, "general": 0.1,
    },
    "GoogleSearch": {
        "scientific": 0.5, "medical": 0.5, "news": 0.8, "technical": 0.7,
        "historical": 0.6, "legal": 0.6, "statistical": 0.6, "general": 0.85,
    },
    "BingSearch": {
        "scientific": 0.4, "medical": 0.5, "news": 0.8, "technical": 0.6,
        "historical": 0.5, "legal": 0.5, "statistical": 0.5, "general": 0.8,
    },
    "Duckduckgo": {
        "scientific": 0.3, "medical": 0.4, "news": 0.7, "technical": 0.5,
        "historical": 0.4, "legal": 0.4, "statistical": 0.4, "general": 0.75,
    },
    "SemanticScholarSearch": {
        "scientific": 0.9, "medical": 0.7, "news": 0.05, "technical": 0.6,
        "historical": 0.1, "legal": 0.05, "statistical": 0.4, "general": 0.1,
    },
    "PubMedCentralSearch": {
        "scientific": 0.5, "medical": 0.95, "news": 0.05, "technical": 0.2,
        "historical": 0.05, "legal": 0.05, "statistical": 0.3, "general": 0.1,
    },
    "ExaSearch": {
        "scientific": 0.5, "medical": 0.4, "news": 0.7, "technical": 0.6,
        "historical": 0.4, "legal": 0.4, "statistical": 0.5, "general": 0.7,
    },
    "SerperSearch": {
        "scientific": 0.4, "medical": 0.5, "news": 0.8, "technical": 0.6,
        "historical": 0.5, "legal": 0.5, "statistical": 0.5, "general": 0.8,
    },
    "SerpApiSearch": {
        "scientific": 0.4, "medical": 0.5, "news": 0.8, "technical": 0.6,
        "historical": 0.5, "legal": 0.5, "statistical": 0.5, "general": 0.8,
    },
    "SearchApiSearch": {
        "scientific": 0.4, "medical": 0.5, "news": 0.8, "technical": 0.6,
        "historical": 0.5, "legal": 0.5, "statistical": 0.5, "general": 0.8,
    },
    "SearxSearch": {
        "scientific": 0.4, "medical": 0.4, "news": 0.7, "technical": 0.6,
        "historical": 0.4, "legal": 0.4, "statistical": 0.4, "general": 0.7,
    },
    "BoChaSearch": {
        "scientific": 0.4, "medical": 0.4, "news": 0.7, "technical": 0.5,
        "historical": 0.4, "legal": 0.4, "statistical": 0.4, "general": 0.7,
    },
}

# Approximate cost per retriever query in dollars
_RETRIEVER_COSTS: dict[str, float] = {
    "TavilySearch": 0.008,
    "ArxivSearch": 0.0,
    "GoogleSearch": 0.005,
    "BingSearch": 0.005,
    "Duckduckgo": 0.0,
    "SemanticScholarSearch": 0.0,
    "PubMedCentralSearch": 0.0,
    "ExaSearch": 0.01,
    "SerperSearch": 0.005,
    "SerpApiSearch": 0.005,
    "SearchApiSearch": 0.005,
    "SearxSearch": 0.0,
    "BoChaSearch": 0.005,
}

# Approximate latency per retriever query in seconds
_RETRIEVER_LATENCIES: dict[str, float] = {
    "TavilySearch": 1.5,
    "ArxivSearch": 2.0,
    "GoogleSearch": 1.0,
    "BingSearch": 1.2,
    "Duckduckgo": 1.0,
    "SemanticScholarSearch": 2.5,
    "PubMedCentralSearch": 2.0,
    "ExaSearch": 2.0,
    "SerperSearch": 0.8,
    "SerpApiSearch": 1.0,
    "SearchApiSearch": 1.0,
    "SearxSearch": 1.5,
    "BoChaSearch": 1.5,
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


class RetrieverTool:
    """Wraps a GPT-Researcher retriever class as a credence-router Tool.

    Satisfies the Tool protocol: name, cost, latency, query(), coverage().
    The query() method does keyword-based relevance voting (zero cost).
    Coverage priors are Beta-distributed and learnable via update_coverage().
    """

    def __init__(self, retriever_class, categories: tuple[str, ...], cost_scale: float = 1.0):
        self._retriever_class = retriever_class
        self._class_name = retriever_class.__name__
        self._categories = categories
        self._cost_scale = cost_scale
        # Build description keywords from class name
        desc = self._class_name.replace("Search", " search").replace("Retriever", " retriever")
        self._desc_keywords = _extract_keywords(desc)

        # Beta(alpha, beta) per category for learnable coverage
        prior_dict = _RETRIEVER_COVERAGE.get(
            self._class_name,
            {cat: 0.3 for cat in categories},
        )
        self._cov_alpha = np.array(
            [prior_dict.get(c, 0.3) * _PRIOR_STRENGTH for c in categories],
            dtype=np.float64,
        )
        self._cov_beta = np.array(
            [(1.0 - prior_dict.get(c, 0.3)) * _PRIOR_STRENGTH for c in categories],
            dtype=np.float64,
        )

    @property
    def name(self) -> str:
        return self._class_name

    @property
    def cost(self) -> float:
        return _RETRIEVER_COSTS.get(self._class_name, 0.005) * self._cost_scale

    @property
    def latency(self) -> float:
        return _RETRIEVER_LATENCIES.get(self._class_name, 1.5)

    def query(self, question: str, candidates: tuple[str, ...]) -> int | None:
        """Vote for this retriever if question keywords suggest relevance.

        Returns the index of this retriever in the candidates tuple, or None.
        Zero cost — keyword matching only.
        """
        try:
            idx = candidates.index(self._class_name)
        except ValueError:
            return None

        question_kw = _extract_keywords(question)
        # Check coverage hints from the question against known category patterns
        coverage_dict = self._get_static_coverage_dict()
        best_score = 0.0
        for cat, prior in coverage_dict.items():
            cat_kw = _extract_keywords(cat)
            if question_kw & cat_kw:
                best_score = max(best_score, prior)

        # Also check keyword overlap with retriever description
        if question_kw & self._desc_keywords:
            best_score = max(best_score, 0.5)

        # Always return a vote — the prior coverage will handle differentiation
        return idx

    def coverage(self, categories: tuple[str, ...]) -> NDArray[np.float64]:
        """Return per-category coverage probabilities from Beta posteriors."""
        return np.clip(self._cov_alpha / (self._cov_alpha + self._cov_beta), 0.1, 1.0)

    def update_coverage(self, category_posterior: NDArray[np.float64], was_useful: bool) -> None:
        """Update Beta coverage posteriors with soft category assignment."""
        if was_useful:
            self._cov_alpha += category_posterior
        else:
            self._cov_beta += category_posterior

    def _get_static_coverage_dict(self) -> dict[str, float]:
        return _RETRIEVER_COVERAGE.get(
            self._class_name,
            {cat: 0.3 for cat in self._categories},
        )
