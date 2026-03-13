"""FeedbackJudge: VOI-gated LLM judge for feedback evaluation.

Models feedback evaluation as a credence-router decision. A FeedbackJudge
Router has two tools:
1. HeuristicJudgeTool — wraps existing score_* heuristics, free, instant,
   abstains when uncertain (score between 0.2 and 0.8)
2. LLMJudgeTool — calls fast LLM to judge quality, costs ~$0.001, ~500ms

The Router's VOI math decides whether the LLM judge is worth calling. Over
time, as the heuristic tool's reliability improves through learning, the LLM
judge's VOI drops below its cost and stops being called.
"""

from __future__ import annotations

import asyncio
import json
import logging

import numpy as np
from numpy.typing import NDArray

from credence_router.router import Router

from .feedback import (
    score_agent_selection_quality,
    score_context_quality,
    score_curation_quality,
    score_llm_report_quality,
    score_retriever_quality,
    score_subquery_quality,
)

logger = logging.getLogger(__name__)

FEEDBACK_CATEGORIES = (
    "retriever_results",
    "subquery_generation",
    "report_writing",
    "agent_selection",
    "source_curation",
    "context_sufficiency",
)

_FEEDBACK_CANDIDATES = ("good", "bad")

_PRIOR_STRENGTH = 10.0

# Maps task_type to the appropriate score function and how to decode the
# question JSON into kwargs for that function.
_SCORE_DISPATCH: dict[str, tuple] = {
    "retriever_results": (score_retriever_quality, lambda d: {
        "search_results": json.loads(d.get("content", "[]")),
        "query": d.get("query"),
    }),
    "subquery_generation": (score_subquery_quality, lambda d: {
        "queries": json.loads(d.get("content", "[]")),
        "original_query": d.get("query", ""),
    }),
    "report_writing": (score_llm_report_quality, lambda d: {
        "text": d.get("content", ""),
        "query": d.get("query", ""),
        "task_hint": "report_writing",
    }),
    "agent_selection": (score_agent_selection_quality, lambda d: {
        "agent_name": json.loads(d.get("content", "{}")).get("agent_name", ""),
        "role_prompt": json.loads(d.get("content", "{}")).get("role_prompt", ""),
        "query": d.get("query", ""),
    }),
    "source_curation": (score_curation_quality, lambda d: {
        "curated": json.loads(d.get("content", "[]")),
        "originals": json.loads(d.get("originals", "[]")),
        "query": d.get("query", ""),
    }),
    "context_sufficiency": (score_context_quality, lambda d: {
        "context": d.get("content", ""),
    }),
}

# Per-task-type prompts for the LLM judge
_JUDGE_PROMPTS: dict[str, str] = {
    "retriever_results": (
        "You are evaluating search result quality for a research query.\n"
        "Query: {query}\n"
        "Search results (truncated): {content}\n"
        "Are these results relevant and useful for answering the query?\n"
        "Respond with exactly one word: good or bad."
    ),
    "subquery_generation": (
        "You are evaluating generated sub-queries for a research task.\n"
        "Original query: {query}\n"
        "Generated sub-queries: {content}\n"
        "Are these sub-queries diverse, relevant, and useful for research?\n"
        "Respond with exactly one word: good or bad."
    ),
    "report_writing": (
        "You are evaluating the quality of a research report section.\n"
        "Query: {query}\n"
        "Text: {content}\n"
        "Is this well-structured, relevant, and non-degenerate?\n"
        "Respond with exactly one word: good or bad."
    ),
    "agent_selection": (
        "You are evaluating whether an agent was well-selected for a task.\n"
        "Query: {query}\n"
        "Agent info: {content}\n"
        "Is this agent selection appropriate and relevant?\n"
        "Respond with exactly one word: good or bad."
    ),
    "source_curation": (
        "You are evaluating curated source quality.\n"
        "Query: {query}\n"
        "Curated sources: {content}\n"
        "Is this curation relevant and non-hallucinated?\n"
        "Respond with exactly one word: good or bad."
    ),
    "context_sufficiency": (
        "You are evaluating whether gathered research context is sufficient.\n"
        "Context (truncated): {content}\n"
        "Is this context sufficient in quantity and quality for writing a report?\n"
        "Respond with exactly one word: good or bad."
    ),
}

# Initial heuristic reliability priors per task type
_HEURISTIC_PRIORS: dict[str, float] = {
    "retriever_results": 0.8,
    "subquery_generation": 0.5,
    "report_writing": 0.3,
    "agent_selection": 0.6,
    "source_curation": 0.6,
    "context_sufficiency": 0.7,
}

# Initial LLM judge reliability priors per task type
_LLM_PRIORS: dict[str, float] = {
    "retriever_results": 0.85,
    "subquery_generation": 0.85,
    "report_writing": 0.9,
    "agent_selection": 0.85,
    "source_curation": 0.85,
    "context_sufficiency": 0.8,
}


class HeuristicJudgeTool:
    """Wraps existing score_* heuristics. Free, instant, abstains when uncertain."""

    def __init__(self, categories: tuple[str, ...] = FEEDBACK_CATEGORIES):
        self._cov_alpha = np.array(
            [_HEURISTIC_PRIORS.get(cat, 0.5) * _PRIOR_STRENGTH for cat in categories],
            dtype=np.float64,
        )
        self._cov_beta = np.array(
            [(1.0 - _HEURISTIC_PRIORS.get(cat, 0.5)) * _PRIOR_STRENGTH for cat in categories],
            dtype=np.float64,
        )

    @property
    def name(self) -> str:
        return "heuristic_judge"

    @property
    def cost(self) -> float:
        return 0.0

    @property
    def latency(self) -> float:
        return 0.0

    def query(self, question: str, candidates: tuple[str, ...]) -> int | None:
        try:
            data = json.loads(question)
        except (json.JSONDecodeError, TypeError):
            return None

        task_type = data.get("task_type", "")
        if task_type not in _SCORE_DISPATCH:
            return None

        score_fn, kwargs_fn = _SCORE_DISPATCH[task_type]
        try:
            kwargs = kwargs_fn(data)
            score = score_fn(**kwargs)
        except Exception as e:
            logger.debug(f"Heuristic scoring failed for {task_type}: {e}")
            return None

        # Apply abstention thresholds
        if score >= 0.8:
            try:
                return candidates.index("good")
            except ValueError:
                return None
        elif score <= 0.2:
            try:
                return candidates.index("bad")
            except ValueError:
                return None
        else:
            # Uncertain range — abstain to trigger VOI check for LLM judge
            return None

    def coverage(self, categories: tuple[str, ...]) -> NDArray[np.float64]:
        return np.clip(self._cov_alpha / (self._cov_alpha + self._cov_beta), 0.1, 1.0)

    def update_coverage(self, category_posterior: NDArray[np.float64], was_useful: bool) -> None:
        if was_useful:
            self._cov_alpha += category_posterior
        else:
            self._cov_beta += category_posterior


class LLMJudgeTool:
    """Calls fast LLM to judge quality. Higher cost, higher accuracy.

    Acts as the oracle — coverage stays at fixed high priors and is not
    updated by calibration. Only the heuristic tool learns.
    """

    def __init__(
        self,
        categories: tuple[str, ...] = FEEDBACK_CATEGORIES,
        cfg=None,
        cost_scale: float = 1.0,
    ):
        self._cfg = cfg
        self._cost_scale = cost_scale
        self._cov_alpha = np.array(
            [_LLM_PRIORS.get(cat, 0.85) * _PRIOR_STRENGTH for cat in categories],
            dtype=np.float64,
        )
        self._cov_beta = np.array(
            [(1.0 - _LLM_PRIORS.get(cat, 0.85)) * _PRIOR_STRENGTH for cat in categories],
            dtype=np.float64,
        )

    @property
    def name(self) -> str:
        return "llm_judge"

    @property
    def cost(self) -> float:
        return 0.001 * self._cost_scale

    @property
    def latency(self) -> float:
        return 0.5

    def query(self, question: str, candidates: tuple[str, ...]) -> int | None:
        try:
            from litellm import completion
        except ImportError:
            logger.warning("litellm not available for LLM judge")
            return None

        try:
            data = json.loads(question)
        except (json.JSONDecodeError, TypeError):
            return None

        task_type = data.get("task_type", "")
        content = data.get("content", "")[:2000]
        query_text = data.get("query", "")

        prompt_template = _JUDGE_PROMPTS.get(task_type)
        if not prompt_template:
            return None

        prompt = prompt_template.format(query=query_text, content=content)
        model = getattr(self._cfg, "fast_llm_model", "gpt-4o-mini") if self._cfg else "gpt-4o-mini"

        try:
            response = completion(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=5,
                temperature=0.0,
            )
            verdict = response.choices[0].message.content.strip().lower()
            if verdict in ("good", "bad") and verdict in candidates:
                return candidates.index(verdict)
        except Exception as e:
            logger.warning(f"LLM judge failed: {e}")

        return None

    def coverage(self, categories: tuple[str, ...]) -> NDArray[np.float64]:
        return np.clip(self._cov_alpha / (self._cov_alpha + self._cov_beta), 0.1, 1.0)

    def update_coverage(self, category_posterior: NDArray[np.float64], was_useful: bool) -> None:
        pass  # Oracle — coverage stays at fixed high priors


class FeedbackJudge:
    """VOI-gated feedback judge. Wraps a Router with heuristic + LLM tools.

    Follows the same pattern as SearchDepthOptimizer: owns a Router, exposes
    a high-level decision method, and delegates state management to the caller.
    """

    def __init__(
        self,
        cfg=None,
        cost_scale: float = 1.0,
        latency_weight: float = 0.0,
        scoring=None,
    ):
        self._categories = FEEDBACK_CATEGORIES
        self._heuristic_tool = HeuristicJudgeTool(self._categories)
        self._llm_tool = LLMJudgeTool(self._categories, cfg=cfg, cost_scale=cost_scale)
        self._tools = [self._heuristic_tool, self._llm_tool]

        router_kwargs: dict = {
            "tools": self._tools,
            "categories": self._categories,
            "latency_weight": latency_weight,
        }
        if scoring is not None:
            router_kwargs["scoring"] = scoring
        self._router = Router(**router_kwargs)

    async def judge_quality(
        self,
        task_type: str,
        content: str,
        query: str,
        originals: str = "[]",
    ) -> bool:
        """Judge whether the given content is good quality.

        Args:
            task_type: One of FEEDBACK_CATEGORIES
            content: The content to judge (text or JSON)
            query: The original research query
            originals: For source_curation, JSON of original sources

        Returns:
            True if content is judged "good" quality
        """
        question = json.dumps({
            "task_type": task_type,
            "content": content[:2000],
            "query": query,
            "originals": originals,
        })

        try:
            answer = await asyncio.to_thread(
                self._router.solve,
                question=question,
                candidates=_FEEDBACK_CANDIDATES,
            )
            self._calibrate(answer, task_type)
            return answer.choice_text == "good"
        except Exception as e:
            logger.warning(f"FeedbackJudge failed, falling back to heuristic: {e}")
            # Fall back to heuristic score
            return self._heuristic_fallback(task_type, content, query, originals)

    def _heuristic_fallback(
        self, task_type: str, content: str, query: str, originals: str,
    ) -> bool:
        """Direct heuristic evaluation as fallback."""
        if task_type not in _SCORE_DISPATCH:
            return True
        score_fn, kwargs_fn = _SCORE_DISPATCH[task_type]
        try:
            data = {"task_type": task_type, "content": content, "query": query, "originals": originals}
            kwargs = kwargs_fn(data)
            return score_fn(**kwargs) >= 0.5
        except Exception:
            return True

    def _calibrate(self, answer, task_type: str) -> None:
        """Use LLM verdict as oracle to calibrate heuristic reliability.

        When the LLM judge was queried (VOI said it was worth it), its verdict
        is the best available ground truth. We use it to:
        1. Update the Router reliability table (teaches tool accuracy)
        2. Update heuristic coverage for this task type (teaches per-category competence)

        When LLM is NOT queried, no calibration happens — the system already
        trusts the heuristic for this category.
        """
        if "llm_judge" not in answer.tools_used:
            return

        tool_responses = self._router._agent._state.tool_responses
        llm_vote = tool_responses.get(1)  # LLM is index 1
        if llm_vote is None:
            return  # LLM abstained

        # 1. Update Router reliability table
        self._router.report_outcome(answer.choice == llm_vote)

        # 2. Update heuristic coverage for this task type
        heuristic_vote = tool_responses.get(0)  # Heuristic is index 0
        if heuristic_vote is not None and task_type in self._categories:
            cat_posterior = np.zeros(len(self._categories), dtype=np.float64)
            cat_posterior[self._categories.index(task_type)] = 1.0
            self._heuristic_tool.update_coverage(cat_posterior, heuristic_vote == llm_vote)

    @property
    def router(self) -> Router:
        return self._router

    @property
    def tools(self) -> list:
        return self._tools
