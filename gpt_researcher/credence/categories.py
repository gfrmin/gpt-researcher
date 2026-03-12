"""Research-specific categories for credence-router integration.

Extends credence-agents' base categories with research-domain categories
used for retriever and LLM routing.
"""

from __future__ import annotations

import re
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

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
