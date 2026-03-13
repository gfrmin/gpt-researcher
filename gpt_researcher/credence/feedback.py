"""Quality signal extractors for credence-router feedback.

Provides functions to evaluate search result quality and report quality,
converting them into binary correct/incorrect signals for Router.report_outcome().
"""

from __future__ import annotations

import logging
import re

logger = logging.getLogger(__name__)

_STOP_WORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "shall",
    "should", "may", "might", "must", "can", "could", "of", "in", "to",
    "for", "with", "on", "at", "by", "from", "as", "into", "through",
    "and", "but", "or", "not", "so", "if", "when", "what", "which",
    "who", "how", "this", "that", "it", "its", "they", "them", "their",
    "we", "you", "your", "he", "she", "his", "her", "my", "our",
})


def _extract_keywords(text: str) -> frozenset[str]:
    return frozenset(
        t for t in re.findall(r"[a-z]{3,}", text.lower()) if t not in _STOP_WORDS
    )


def evaluate_retriever_quality(
    search_results: list[dict],
    min_results: int = 2,
    min_avg_content_length: int = 100,
    query: str | None = None,
    min_keyword_overlap: float = 0.3,
) -> bool:
    """Evaluate whether a retriever's results were useful.

    Args:
        search_results: List of result dicts with 'href' and 'body' keys
        min_results: Minimum number of results for "good" quality
        min_avg_content_length: Minimum average content length for "good"
        query: Optional query text for keyword overlap scoring
        min_keyword_overlap: Minimum |query_kw ∩ result_kw| / |query_kw| (if query provided)

    Returns:
        True if results meet quality thresholds
    """
    if not search_results:
        return False

    if len(search_results) < min_results:
        return False

    total_content = sum(len(r.get("body", "")) for r in search_results)
    avg_content = total_content / len(search_results)

    if avg_content < min_avg_content_length:
        return False

    # Keyword overlap check (optional, backward-compatible)
    if query is not None:
        query_kw = _extract_keywords(query)
        if query_kw:
            result_text = " ".join(r.get("body", "") for r in search_results)
            result_kw = _extract_keywords(result_text)
            overlap = len(query_kw & result_kw) / len(query_kw)
            if overlap < min_keyword_overlap:
                return False

    return True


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


# --- Task-specific evaluation functions ---

_DEGENERATE_PATTERNS = re.compile(
    r"(I cannot|I can't|I'm unable|As an AI|I don't have access|I apologize)",
    re.IGNORECASE,
)


def evaluate_subquery_quality(queries: list, original_query: str) -> bool:
    """Evaluate whether generated sub-queries are diverse and useful.

    Args:
        queries: List of generated sub-query strings
        original_query: The original research query

    Returns:
        True if sub-queries meet diversity and coverage thresholds
    """
    if not isinstance(queries, list) or len(queries) < 2:
        return False

    # Each query should be 10-300 chars
    if not all(isinstance(q, str) and 10 <= len(q) <= 300 for q in queries):
        return False

    # Diversity: pairwise keyword overlap < 0.8
    kw_sets = [_extract_keywords(q) for q in queries]
    for i in range(len(kw_sets)):
        for j in range(i + 1, len(kw_sets)):
            if kw_sets[i] and kw_sets[j]:
                overlap = len(kw_sets[i] & kw_sets[j]) / max(len(kw_sets[i]), len(kw_sets[j]))
                if overlap >= 0.8:
                    return False

    # Coverage: >= 50% of sub-queries introduce new keywords not in original
    original_kw = _extract_keywords(original_query)
    new_count = sum(1 for ks in kw_sets if ks - original_kw)
    if new_count < len(queries) * 0.5:
        return False

    return True


def evaluate_llm_report_quality(text: str, query: str, task_hint: str) -> bool:
    """Evaluate LLM output quality based on task type.

    Scoring: must get >= 3 of 5 points.

    Args:
        text: The LLM-generated text
        query: The original query
        task_hint: Task type (report_writing, introduction_writing, etc.)

    Returns:
        True if text scores >= 3/5
    """
    if not text or not text.strip():
        return False

    score = 0
    stripped = text.strip()

    # 1. Length appropriate for task
    length_thresholds = {
        "report_writing": 1000,
        "introduction_writing": 200,
        "conclusion_writing": 200,
        "summarize": 100,
    }
    threshold = length_thresholds.get(task_hint, 100)
    if len(stripped) >= threshold:
        score += 1

    # 2. Structure present
    header_count = sum(1 for line in stripped.split("\n") if line.strip().startswith("#"))
    paragraph_breaks = stripped.count("\n\n")
    if task_hint == "report_writing":
        if header_count >= 2:
            score += 1
    else:
        if paragraph_breaks >= 1:
            score += 1

    # 3. Query relevance: keyword overlap >= 0.3
    query_kw = _extract_keywords(query)
    text_kw = _extract_keywords(stripped)
    if query_kw:
        overlap = len(query_kw & text_kw) / len(query_kw)
        if overlap >= 0.3:
            score += 1
    else:
        score += 1  # no query keywords to check against

    # 4. Not degenerate
    lines = stripped.split("\n")
    has_degenerate = bool(_DEGENERATE_PATTERNS.search(stripped))
    # Check for repeated lines (> 3 times)
    from collections import Counter
    line_counts = Counter(line.strip() for line in lines if line.strip())
    has_repetition = any(c > 3 for c in line_counts.values())
    if not has_degenerate and not has_repetition:
        score += 1

    # 5. Sufficient sentences (>= 3)
    sentences = re.split(r'[.!?]+', stripped)
    distinct_sentences = {s.strip() for s in sentences if len(s.strip()) > 10}
    if len(distinct_sentences) >= 3:
        score += 1

    return score >= 3


def evaluate_agent_selection_quality(
    agent_name: str, role_prompt: str, query: str,
) -> bool:
    """Evaluate whether agent selection produced a meaningful result.

    Args:
        agent_name: Name of the selected agent
        role_prompt: The agent's role prompt
        query: The original query

    Returns:
        True if agent selection is non-default and relevant
    """
    if not agent_name or agent_name == "Default Agent":
        return False
    if not role_prompt or len(role_prompt) < 20:
        return False
    # At least one keyword overlap between role prompt and query
    role_kw = _extract_keywords(role_prompt)
    query_kw = _extract_keywords(query)
    if role_kw and query_kw and not (role_kw & query_kw):
        return False
    return True


def evaluate_curation_quality(
    curated: list, originals: list, query: str,
) -> bool:
    """Evaluate whether source curation produced useful filtering.

    Args:
        curated: Curated list of sources
        originals: Original list of sources
        query: The research query

    Returns:
        True if curation is non-empty, filters, and relevant
    """
    if not curated or not isinstance(curated, list):
        return False
    # Curation should filter, not hallucinate
    if len(curated) > len(originals):
        return False
    # Each source should have a url/href key
    if not all(
        isinstance(s, dict) and (s.get("url") or s.get("href"))
        for s in curated
    ):
        return False
    # At least one source has keyword overlap with query
    query_kw = _extract_keywords(query)
    if query_kw:
        has_overlap = any(
            _extract_keywords(
                s.get("body", "") + " " + s.get("title", "") + " " + s.get("url", "") + " " + s.get("href", "")
            ) & query_kw
            for s in curated
        )
        if not has_overlap:
            return False
    return True


# --- Score functions (float companions to evaluate_* functions) ---


def score_retriever_quality(
    search_results: list[dict],
    query: str | None = None,
    min_results: int = 2,
    min_avg_content_length: int = 100,
    min_keyword_overlap: float = 0.3,
) -> float:
    """0.0-1.0 score based on result count, avg content length, keyword overlap.

    Averages three sub-scores:
    - count adequacy: min(1.0, len(results) / min_results)
    - content length: min(1.0, avg_len / min_avg_content_length)
    - keyword overlap: overlap ratio (1.0 if no query provided)
    """
    if not search_results:
        return 0.0

    count_score = min(1.0, len(search_results) / max(min_results, 1))

    total_content = sum(len(r.get("body", "")) for r in search_results)
    avg_content = total_content / len(search_results)
    length_score = min(1.0, avg_content / max(min_avg_content_length, 1))

    overlap_score = 1.0
    if query is not None:
        query_kw = _extract_keywords(query)
        if query_kw:
            result_text = " ".join(r.get("body", "") for r in search_results)
            result_kw = _extract_keywords(result_text)
            overlap_score = len(query_kw & result_kw) / len(query_kw)

    return (count_score + length_score + overlap_score) / 3.0


def score_context_quality(context: str) -> float:
    """min(1.0, len(context.strip()) / 1000)"""
    if not context:
        return 0.0
    return min(1.0, len(context.strip()) / 1000)


def score_subquery_quality(queries: list, original_query: str) -> float:
    """Average of: count adequacy, length validity, pairwise diversity, coverage."""
    if not isinstance(queries, list) or not queries:
        return 0.0

    # Count adequacy: want >= 2
    count_score = min(1.0, len(queries) / 2.0)

    # Length validity: fraction of queries with valid length (10-300 chars)
    valid_count = sum(
        1 for q in queries
        if isinstance(q, str) and 10 <= len(q) <= 300
    )
    length_score = valid_count / len(queries) if queries else 0.0

    # Pairwise diversity: 1 - max_overlap (lower overlap = more diverse)
    kw_sets = [_extract_keywords(q) for q in queries if isinstance(q, str)]
    max_overlap = 0.0
    for i in range(len(kw_sets)):
        for j in range(i + 1, len(kw_sets)):
            if kw_sets[i] and kw_sets[j]:
                overlap = len(kw_sets[i] & kw_sets[j]) / max(len(kw_sets[i]), len(kw_sets[j]))
                max_overlap = max(max_overlap, overlap)
    diversity_score = 1.0 - max_overlap

    # Coverage: fraction of sub-queries introducing new keywords
    original_kw = _extract_keywords(original_query)
    new_count = sum(1 for ks in kw_sets if ks - original_kw)
    coverage_score = new_count / len(queries) if queries else 0.0

    return (count_score + length_score + diversity_score + coverage_score) / 4.0


def score_llm_report_quality(text: str, query: str, task_hint: str) -> float:
    """Reuses existing 5-point scoring: return score / 5.0"""
    if not text or not text.strip():
        return 0.0

    score = 0
    stripped = text.strip()

    # 1. Length appropriate for task
    length_thresholds = {
        "report_writing": 1000,
        "introduction_writing": 200,
        "conclusion_writing": 200,
        "summarize": 100,
    }
    threshold = length_thresholds.get(task_hint, 100)
    if len(stripped) >= threshold:
        score += 1

    # 2. Structure present
    header_count = sum(1 for line in stripped.split("\n") if line.strip().startswith("#"))
    paragraph_breaks = stripped.count("\n\n")
    if task_hint == "report_writing":
        if header_count >= 2:
            score += 1
    else:
        if paragraph_breaks >= 1:
            score += 1

    # 3. Query relevance: keyword overlap >= 0.3
    query_kw = _extract_keywords(query)
    text_kw = _extract_keywords(stripped)
    if query_kw:
        overlap = len(query_kw & text_kw) / len(query_kw)
        if overlap >= 0.3:
            score += 1
    else:
        score += 1

    # 4. Not degenerate
    lines = stripped.split("\n")
    has_degenerate = bool(_DEGENERATE_PATTERNS.search(stripped))
    from collections import Counter
    line_counts = Counter(line.strip() for line in lines if line.strip())
    has_repetition = any(c > 3 for c in line_counts.values())
    if not has_degenerate and not has_repetition:
        score += 1

    # 5. Sufficient sentences (>= 3)
    sentences = re.split(r'[.!?]+', stripped)
    distinct_sentences = {s.strip() for s in sentences if len(s.strip()) > 10}
    if len(distinct_sentences) >= 3:
        score += 1

    return score / 5.0


def score_agent_selection_quality(
    agent_name: str, role_prompt: str, query: str,
) -> float:
    """Average of 3 binary checks: non-default, role length, keyword overlap."""
    checks = 0.0

    # 1. Non-default agent
    if agent_name and agent_name != "Default Agent":
        checks += 1.0

    # 2. Role prompt length
    if role_prompt and len(role_prompt) >= 20:
        checks += 1.0

    # 3. Keyword overlap
    if role_prompt and query:
        role_kw = _extract_keywords(role_prompt)
        query_kw = _extract_keywords(query)
        if not role_kw or not query_kw or (role_kw & query_kw):
            checks += 1.0
    else:
        checks += 1.0  # Can't check, give benefit of doubt

    return checks / 3.0


def score_curation_quality(
    curated: list, originals: list, query: str,
) -> float:
    """Average of 3 binary checks: non-empty, no hallucination, keyword relevance."""
    if not curated or not isinstance(curated, list):
        return 0.0

    checks = 0.0

    # 1. Non-empty with valid structure
    if all(isinstance(s, dict) and (s.get("url") or s.get("href")) for s in curated):
        checks += 1.0

    # 2. No hallucination (curated <= originals)
    if len(curated) <= len(originals):
        checks += 1.0

    # 3. Keyword relevance
    query_kw = _extract_keywords(query)
    if query_kw:
        has_overlap = any(
            _extract_keywords(
                s.get("body", "") + " " + s.get("title", "") + " " + s.get("url", "") + " " + s.get("href", "")
            ) & query_kw
            for s in curated
        )
        if has_overlap:
            checks += 1.0
    else:
        checks += 1.0

    return checks / 3.0
