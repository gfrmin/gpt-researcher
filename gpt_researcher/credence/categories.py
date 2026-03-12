"""Research-specific categories for credence-router integration.

Extends credence-agents' base categories with research-domain categories
used for retriever and LLM routing. Provides CategoryKeywordTool and
LLMCategoryClassifierTool for the CategoryRouter.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)

RESEARCH_CATEGORIES = (
    "scientific",
    "medical",
    "news",
    "technical",
    "historical",
    "legal",
    "statistical",
    "general",
)

_PATTERNS: dict[str, re.Pattern] = {
    "scientific": re.compile(
        r"\b(research|study|experiment|hypothesis|peer.?review|journal|"
        r"methodology|findings|abstract|citation|doi|arxiv|theory|"
        r"quantum|molecular|genome|evolution|particle|telescope)\b",
        re.IGNORECASE,
    ),
    "medical": re.compile(
        r"\b(health|disease|treatment|diagnosis|patient|clinical|"
        r"symptom|medicine|therapy|drug|vaccine|surgery|cancer|"
        r"hospital|doctor|pubmed|medical|pharmaceutical|epidemic)\b",
        re.IGNORECASE,
    ),
    "news": re.compile(
        r"\b(202[0-9]|recent|latest|current|today|yesterday|"
        r"breaking|announced|reported|election|president|minister|"
        r"government|policy|crisis|update|headlines)\b",
        re.IGNORECASE,
    ),
    "technical": re.compile(
        r"\b(software|programming|algorithm|database|api|framework|"
        r"code|debug|deploy|server|cloud|docker|kubernetes|git|"
        r"python|javascript|rust|typescript|machine.?learning|"
        r"neural.?network|deep.?learning|gpu|cpu)\b",
        re.IGNORECASE,
    ),
    "historical": re.compile(
        r"\b(history|ancient|medieval|century|civilization|empire|"
        r"war|revolution|dynasty|archaeological|historical|"
        r"19\d{2}|18\d{2}|17\d{2}|renaissance|colonial)\b",
        re.IGNORECASE,
    ),
    "legal": re.compile(
        r"\b(law|legal|court|judge|statute|regulation|compliance|"
        r"contract|litigation|attorney|rights|constitution|"
        r"jurisdiction|precedent|amendment|verdict|plaintiff)\b",
        re.IGNORECASE,
    ),
    "statistical": re.compile(
        r"\b(statistics|data|percentage|survey|poll|census|"
        r"average|median|correlation|regression|probability|"
        r"distribution|sample.?size|confidence.?interval|"
        r"how many|how much|number of|rate of)\b",
        re.IGNORECASE,
    ),
}


def make_research_category_infer_fn(
    categories: tuple[str, ...] = RESEARCH_CATEGORIES,
) -> Callable[[str], NDArray]:
    """Return a keyword-based category prior function for research domains.

    The returned function maps question text to a probability distribution
    over research categories using regex patterns.
    """
    n = len(categories)
    cat_index = {name: i for i, name in enumerate(categories)}

    def infer(question_text: str) -> NDArray:
        weights = np.ones(n, dtype=np.float64)
        for cat_name, pattern in _PATTERNS.items():
            if cat_name in cat_index and pattern.search(question_text):
                weights[cat_index[cat_name]] += 9.0
        # If nothing matched strongly, general gets a mild boost
        if weights.max() == 1.0 and "general" in cat_index:
            weights[cat_index["general"]] += 1.0
        return weights / weights.sum()

    return infer


class CategoryKeywordTool:
    """Votes for a specific category when its keywords match the query.

    Used as a tool in the CategoryRouter. Each instance wraps one regex
    pattern and votes for the corresponding category on match, or abstains.
    """

    def __init__(self, category_name: str, pattern: re.Pattern, categories: tuple[str, ...]):
        self._category = category_name
        self._pattern = pattern
        self._categories = categories

    @property
    def name(self) -> str:
        return f"{self._category}_keywords"

    @property
    def cost(self) -> float:
        return 0.0

    @property
    def latency(self) -> float:
        return 0.0

    def query(self, question: str, candidates: tuple[str, ...]) -> int | None:
        if self._pattern.search(question):
            try:
                return candidates.index(self._category)
            except ValueError:
                return None
        return None

    def coverage(self, categories: tuple[str, ...]) -> NDArray[np.float64]:
        return np.ones(len(categories), dtype=np.float64)


class LLMCategoryClassifierTool:
    """Uses a fast LLM to classify query category. High cost, high accuracy.

    VOI naturally gates this tool — it's only invoked when keyword tools
    produce low-confidence results and the expected value of better category
    inference exceeds the LLM cost.
    """

    def __init__(self, categories: tuple[str, ...], cfg):
        self._categories = categories
        self._cfg = cfg

    @property
    def name(self) -> str:
        return "llm_classifier"

    @property
    def cost(self) -> float:
        return 0.003

    @property
    def latency(self) -> float:
        return 1.0

    def query(self, question: str, candidates: tuple[str, ...]) -> int | None:
        try:
            from litellm import completion
        except ImportError:
            logger.warning("litellm not available for LLM category classification")
            return None

        model = getattr(self._cfg, "fast_llm_model", "gpt-4o-mini")
        prompt = (
            f"Classify this research query into exactly one category.\n"
            f"Categories: {', '.join(candidates)}\n"
            f"Query: {question}\n"
            f"Respond with ONLY the category name, nothing else."
        )
        try:
            response = completion(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=20,
                temperature=0.0,
            )
            category = response.choices[0].message.content.strip().lower()
            if category in candidates:
                return candidates.index(category)
        except Exception as e:
            logger.warning(f"LLM category classification failed: {e}")
        return None

    def coverage(self, categories: tuple[str, ...]) -> NDArray[np.float64]:
        return np.ones(len(categories), dtype=np.float64)
