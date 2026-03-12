"""Quality signal extractors for credence-router feedback.

Provides functions to evaluate search result quality and report quality,
converting them into binary correct/incorrect signals for Router.report_outcome().
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def evaluate_retriever_quality(
    search_results: list[dict],
    min_results: int = 2,
    min_avg_content_length: int = 100,
) -> bool:
    """Evaluate whether a retriever's results were useful.

    Args:
        search_results: List of result dicts with 'href' and 'body' keys
        min_results: Minimum number of results for "good" quality
        min_avg_content_length: Minimum average content length for "good"

    Returns:
        True if results meet quality thresholds
    """
    if not search_results:
        return False

    if len(search_results) < min_results:
        return False

    total_content = sum(len(r.get("body", "")) for r in search_results)
    avg_content = total_content / len(search_results)

    return avg_content >= min_avg_content_length


def evaluate_context_quality(
    context: str,
    min_length: int = 500,
) -> bool:
    """Evaluate whether the gathered context is sufficient quality.

    Args:
        context: The accumulated research context string
        min_length: Minimum context length for "good" quality

    Returns:
        True if context meets quality thresholds
    """
    if not context:
        return False
    return len(context.strip()) >= min_length


def evaluate_report_quality(
    report: str,
    min_length: int = 1000,
    min_sections: int = 2,
) -> bool:
    """Evaluate whether the generated report is sufficient quality.

    Used for Phase 2 (LLM routing) and Phase 3 (search depth) feedback.

    Args:
        report: The generated report text
        min_length: Minimum report length
        min_sections: Minimum number of markdown headers

    Returns:
        True if report meets quality thresholds
    """
    if not report:
        return False

    if len(report.strip()) < min_length:
        return False

    # Count markdown headers as a proxy for structure
    header_count = sum(1 for line in report.split("\n") if line.strip().startswith("#"))
    return header_count >= min_sections
