"""CredenceManager: owns Router instances and manages state persistence.

Central coordinator for all three integration phases. Each phase uses
a separate Router instance. A CategoryRouter (itself a Router) replaces
static category inference with Bayesian-updated category posteriors.
State is persisted to JSON for cross-session learning.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
from credence.inference.voi import ToolConfig
from credence_router.router import Router

from .categories import (
    RESEARCH_CATEGORIES,
    CategoryKeywordTool,
    LLMCategoryClassifierTool,
    _PATTERNS,
)
from .config import derive_routing_params, get_credence_config
from .depth_optimizer import SearchDepthOptimizer
from .judge import FEEDBACK_CATEGORIES, FeedbackJudge
from .llm_tool import LLMTool
from .retriever_tool import RetrieverTool

logger = logging.getLogger(__name__)


class CredenceManager:
    """Owns Router instances for all three integration phases.

    Initialized from a GPT-Researcher Config object. Handles state
    persistence so learned reliability accumulates across research tasks.
    Uses a CategoryRouter for Bayesian category inference.
    """

    def __init__(self, cfg, retriever_classes: list | None = None):
        """Initialize credence routing.

        Args:
            cfg: GPT-Researcher Config object
            retriever_classes: List of retriever classes to wrap as Tools
        """
        self._cfg = cfg
        self._cred_cfg = get_credence_config(cfg)
        self._categories = RESEARCH_CATEGORIES
        self._state_path = Path(self._cred_cfg["credence_state_path"])
        self._verbose = self._cred_cfg["credence_verbose"]

        # Derive consistent routing params from effort
        params = derive_routing_params(self._cred_cfg["credence_effort"])
        self._scoring = params["scoring"]
        self._cost_scale = params["cost_scale"]
        self._latency_weight = params["latency_weight"]

        # Track last-used tool index for coverage updates
        self._last_retriever_idx: int | None = None
        self._last_llm_idx: int | None = None

        # CategoryRouter: credence-router for category inference itself
        self.category_router = self._build_category_router(cfg)

        # Build category inference function from the CategoryRouter
        category_infer_fn = self._make_category_infer_fn()

        # Phase 1: Retriever routing
        self.retriever_router: Router | None = None
        self._retriever_tools: list[RetrieverTool] = []
        if self._cred_cfg["credence_retriever_routing"] and retriever_classes:
            self._init_retriever_router(retriever_classes, category_infer_fn)

        # Phase 2: LLM model routing
        self.llm_router: Router | None = None
        self._llm_tools: list[LLMTool] = []
        if self._cred_cfg["credence_llm_routing"]:
            self._init_llm_router(cfg, category_infer_fn)

        # Phase 3: Search depth optimization
        self.depth_optimizer: SearchDepthOptimizer | None = None
        if self._cred_cfg["credence_search_depth_opt"]:
            self.depth_optimizer = SearchDepthOptimizer(
                categories=self._categories,
                latency_weight=self._latency_weight,
                scoring=self._scoring,
                cost_scale=self._cost_scale,
            )

        # Feedback judging: VOI-gated LLM judge
        self.feedback_judge: FeedbackJudge | None = None
        if self._cred_cfg["credence_feedback_judging"]:
            self.feedback_judge = FeedbackJudge(
                cfg=cfg,
                cost_scale=self._cost_scale,
                latency_weight=self._latency_weight,
                scoring=self._scoring,
            )

        # Load persisted state if it exists
        self._load_state()

        if self._verbose:
            logger.info(
                f"CredenceManager initialized: "
                f"retriever_routing={self.retriever_router is not None}, "
                f"llm_routing={self.llm_router is not None}, "
                f"depth_opt={self.depth_optimizer is not None}, "
                f"feedback_judging={self.feedback_judge is not None}"
            )

    @property
    def enabled(self) -> bool:
        return self._cred_cfg["credence_enabled"]

    def _build_category_router(self, cfg) -> Router:
        """Build a Router whose candidates are research categories."""
        keyword_tools = [
            CategoryKeywordTool(cat, pattern, self._categories)
            for cat, pattern in _PATTERNS.items()
        ]
        llm_tool = LLMCategoryClassifierTool(self._categories, cfg)

        return Router(
            tools=keyword_tools + [llm_tool],
            categories=("classification",),
            latency_weight=self._latency_weight,
        )

    def _make_category_infer_fn(self):
        """Return a category inference function backed by the CategoryRouter."""
        def infer(question_text: str):
            answer = self.category_router.solve(
                question_text,
                candidates=self._categories,
            )
            return np.array(answer.answer_posterior)
        return infer

    def _init_retriever_router(self, retriever_classes: list, category_infer_fn) -> None:
        """Initialize Phase 1 retriever router."""
        # Filter out MCP retrievers — they're handled separately
        non_mcp = [
            rc for rc in retriever_classes
            if "mcpretriever" not in rc.__name__.lower()
        ]
        if len(non_mcp) < 2:
            logger.info("Fewer than 2 non-MCP retrievers, skipping retriever routing")
            return

        self._retriever_tools = [
            RetrieverTool(rc, self._categories, cost_scale=self._cost_scale)
            for rc in non_mcp
        ]

        self.retriever_router = Router(
            tools=self._retriever_tools,
            categories=self._categories,
            scoring=self._scoring,
            latency_weight=self._latency_weight,
            category_infer_fn=category_infer_fn,
        )
        if self._verbose:
            logger.info(f"Retriever router: {[t.name for t in self._retriever_tools]}")

    def _init_llm_router(self, cfg, category_infer_fn) -> None:
        """Initialize Phase 2 LLM model router."""
        tiers = []
        if hasattr(cfg, "fast_llm_model") and cfg.fast_llm_model:
            tiers.append(LLMTool("fast", cfg.fast_llm_model, self._categories, cost_scale=self._cost_scale))
        if hasattr(cfg, "smart_llm_model") and cfg.smart_llm_model:
            tiers.append(LLMTool("smart", cfg.smart_llm_model, self._categories, cost_scale=self._cost_scale))
        if hasattr(cfg, "strategic_llm_model") and cfg.strategic_llm_model:
            tiers.append(LLMTool("strategic", cfg.strategic_llm_model, self._categories, cost_scale=self._cost_scale))

        if len(tiers) < 2:
            logger.info("Fewer than 2 LLM tiers configured, skipping LLM routing")
            return

        self._llm_tools = tiers

        self.llm_router = Router(
            tools=tiers,
            categories=self._categories,
            scoring=self._scoring,
            latency_weight=self._latency_weight,
            category_infer_fn=category_infer_fn,
        )
        self._llm_tier_models = {t.name: t._model_name for t in tiers}
        self._llm_tier_providers = {}
        if hasattr(cfg, "fast_llm_provider"):
            self._llm_tier_providers["fast"] = cfg.fast_llm_provider
        if hasattr(cfg, "smart_llm_provider"):
            self._llm_tier_providers["smart"] = cfg.smart_llm_provider
        if hasattr(cfg, "strategic_llm_provider"):
            self._llm_tier_providers["strategic"] = cfg.strategic_llm_provider

        if self._verbose:
            logger.info(f"LLM router tiers: {self._llm_tier_models}")

    def route_retriever(self, query: str, retriever_classes: list) -> list:
        """Route a query to the optimal retriever(s).

        Args:
            query: The search sub-query
            retriever_classes: Available retriever classes

        Returns:
            Ordered list of retriever classes to use (may be subset)
        """
        if not self.retriever_router:
            return retriever_classes

        # Filter out MCP retrievers for routing
        non_mcp = [
            rc for rc in retriever_classes
            if "mcpretriever" not in rc.__name__.lower()
        ]
        mcp = [
            rc for rc in retriever_classes
            if "mcpretriever" in rc.__name__.lower()
        ]

        if len(non_mcp) < 2:
            return retriever_classes

        candidates = tuple(rc.__name__ for rc in non_mcp)
        answer = self.retriever_router.solve(
            question=query,
            candidates=candidates,
        )

        if self._verbose:
            logger.info(f"Retriever routing for '{query[:50]}...': {answer.reasoning}")

        if answer.choice is not None:
            self._last_retriever_idx = answer.choice
            # Return the chosen retriever + MCP retrievers
            chosen = [non_mcp[answer.choice]]
            return chosen + mcp
        else:
            self._last_retriever_idx = None
            # Abstained — use all retrievers
            return retriever_classes

    def report_retriever_outcome(self, correct: bool) -> None:
        """Report retriever routing outcome for learning."""
        if self.retriever_router:
            self.retriever_router.report_outcome(correct)
            self._save_state()

    def update_coverage(
        self, category_posterior: np.ndarray, was_useful: bool,
    ) -> None:
        """Update Beta coverage posteriors on the last-used retriever tool."""
        if self._last_retriever_idx is not None and self._retriever_tools:
            tool = self._retriever_tools[self._last_retriever_idx]
            tool.update_coverage(category_posterior, was_useful)
            # Refresh the Router's cached ToolConfig
            if self.retriever_router:
                old = self.retriever_router._tool_configs[self._last_retriever_idx]
                self.retriever_router._tool_configs[self._last_retriever_idx] = ToolConfig(
                    cost=old.cost,
                    coverage_by_category=tool.coverage(self._categories),
                )
            self._save_state()

    def report_category_outcome(self, correct: bool) -> None:
        """Report whether category classification was correct.

        Updates the CategoryRouter's reliability table so keyword/LLM tools
        learn which are accurate classifiers.
        """
        self.category_router.report_outcome(correct)
        self._save_state()

    def route_llm(
        self,
        task_hint: str,
        question_context: str = "",
    ) -> tuple[str, str] | None:
        """Route an LLM call to the optimal model tier.

        Args:
            task_hint: Hint about the task type (e.g. "summarize", "report_writing")
            question_context: Additional context about what's being processed

        Returns:
            (provider, model) tuple for the chosen tier, or None to use default
        """
        if not self.llm_router:
            return None

        candidates = tuple(self._llm_tier_models.keys())
        question = f"Task: {task_hint}. {question_context[:200]}"

        answer = self.llm_router.solve(
            question=question,
            candidates=candidates,
        )

        if self._verbose:
            logger.info(f"LLM routing for '{task_hint}': {answer.choice_text} ({answer.reasoning})")

        if answer.choice_text and answer.choice_text in self._llm_tier_models:
            tier = answer.choice_text
            model = self._llm_tier_models[tier]
            provider = self._llm_tier_providers.get(tier, "openai")
            return provider, model

        return None

    def report_llm_outcome(self, correct: bool) -> None:
        """Report LLM routing outcome for learning."""
        if self.llm_router:
            self.llm_router.report_outcome(correct)
            self._save_state()

    def should_continue_searching(
        self,
        query: str,
        context_so_far: str,
        queries_completed: int,
        queries_remaining: int,
    ) -> bool:
        """Check if more searching is worthwhile (Phase 3)."""
        if not self.depth_optimizer:
            return True  # Default: always continue
        return self.depth_optimizer.should_continue_searching(
            query, context_so_far, queries_completed, queries_remaining,
        )

    def report_depth_outcome(self, correct: bool) -> None:
        """Report search depth decision outcome."""
        if self.depth_optimizer:
            self.depth_optimizer.report_outcome(correct)
            self._save_state()

    async def judge_quality(
        self,
        task_type: str,
        content: str,
        query: str,
        originals: str = "[]",
    ) -> bool:
        """Judge feedback quality using VOI-gated heuristic + LLM judge.

        Falls back to heuristic-only evaluation when feedback judging is disabled.

        Args:
            task_type: One of FEEDBACK_CATEGORIES
            content: The content to judge
            query: The original research query
            originals: For source_curation, JSON of original sources

        Returns:
            True if content is judged "good" quality
        """
        if self.feedback_judge:
            return await self.feedback_judge.judge_quality(task_type, content, query, originals)
        # Fallback: use heuristic score directly
        from .feedback import (
            score_agent_selection_quality,
            score_context_quality,
            score_curation_quality,
            score_llm_report_quality,
            score_retriever_quality,
            score_subquery_quality,
        )
        import json as _json
        try:
            fallback_map = {
                "retriever_results": lambda: score_retriever_quality(
                    _json.loads(content), query=query,
                ),
                "subquery_generation": lambda: score_subquery_quality(
                    _json.loads(content), query,
                ),
                "report_writing": lambda: score_llm_report_quality(
                    content, query, "report_writing",
                ),
                "agent_selection": lambda: score_agent_selection_quality(
                    **_json.loads(content), query=query,
                ),
                "source_curation": lambda: score_curation_quality(
                    _json.loads(content), _json.loads(originals), query,
                ),
                "context_sufficiency": lambda: score_context_quality(content),
            }
            fn = fallback_map.get(task_type)
            return fn() >= 0.5 if fn else True
        except Exception:
            return True

    def report_feedback_outcome(self, correct: bool) -> None:
        """Report whether the feedback judgment was correct."""
        if self.feedback_judge:
            self.feedback_judge.report_outcome(correct)
            self._save_state()

    def _save_state(self) -> None:
        """Persist all router states to disk, including coverage Betas."""
        state = {}

        # Category router state
        state["category_router"] = {
            "reliability_table": self.category_router._agent.reliability_table.tolist(),
        }

        if self.retriever_router:
            coverage_alpha = {
                t.name: t._cov_alpha.tolist() for t in self._retriever_tools
            }
            coverage_beta = {
                t.name: t._cov_beta.tolist() for t in self._retriever_tools
            }
            state["retriever"] = {
                "reliability_table": self.retriever_router._agent.reliability_table.tolist(),
                "tool_names": [t.name for t in self.retriever_router._tools],
                "categories": list(self._categories),
                "coverage_alpha": coverage_alpha,
                "coverage_beta": coverage_beta,
            }

        if self.llm_router:
            coverage_alpha = {
                t.name: t._cov_alpha.tolist() for t in self._llm_tools
            }
            coverage_beta = {
                t.name: t._cov_beta.tolist() for t in self._llm_tools
            }
            state["llm"] = {
                "reliability_table": self.llm_router._agent.reliability_table.tolist(),
                "tool_names": [t.name for t in self.llm_router._tools],
                "categories": list(self._categories),
                "coverage_alpha": coverage_alpha,
                "coverage_beta": coverage_beta,
            }

        if self.depth_optimizer:
            depth_tools = self.depth_optimizer.tools
            coverage_alpha = {t.name: t._cov_alpha.tolist() for t in depth_tools}
            coverage_beta = {t.name: t._cov_beta.tolist() for t in depth_tools}
            state["depth"] = {
                "reliability_table": self.depth_optimizer.router._agent.reliability_table.tolist(),
                "tool_names": [t.name for t in self.depth_optimizer.router._tools],
                "categories": list(self._categories),
                "coverage_alpha": coverage_alpha,
                "coverage_beta": coverage_beta,
            }

        if self.feedback_judge:
            judge_tools = self.feedback_judge.tools
            coverage_alpha = {t.name: t._cov_alpha.tolist() for t in judge_tools}
            coverage_beta = {t.name: t._cov_beta.tolist() for t in judge_tools}
            state["feedback_judge"] = {
                "reliability_table": self.feedback_judge.router._agent.reliability_table.tolist(),
                "tool_names": [t.name for t in self.feedback_judge.router._tools],
                "categories": list(FEEDBACK_CATEGORIES),
                "coverage_alpha": coverage_alpha,
                "coverage_beta": coverage_beta,
            }

        if state:
            self._state_path.write_text(json.dumps(state, indent=2))
            if self._verbose:
                logger.info(f"Saved credence state to {self._state_path}")

    def _load_state(self) -> None:
        """Restore router states from disk, including coverage Betas."""
        if not self._state_path.exists():
            return

        try:
            state = json.loads(self._state_path.read_text())
        except (json.JSONDecodeError, OSError) as e:
            logger.warning(f"Could not load credence state: {e}")
            return

        # Category router
        if "category_router" in state:
            try:
                self.category_router._agent.reliability_table = np.array(
                    state["category_router"]["reliability_table"], dtype=np.float64,
                )
                if self._verbose:
                    logger.info("Restored category router state")
            except (ValueError, KeyError) as e:
                logger.warning(f"Could not restore category router state: {e}")

        # Retriever router
        if "retriever" in state and self.retriever_router:
            try:
                self.retriever_router._agent.reliability_table = np.array(
                    state["retriever"]["reliability_table"], dtype=np.float64,
                )
                # Restore coverage Betas
                cov_alpha = state["retriever"].get("coverage_alpha", {})
                cov_beta = state["retriever"].get("coverage_beta", {})
                for tool in self._retriever_tools:
                    if tool.name in cov_alpha:
                        tool._cov_alpha = np.array(cov_alpha[tool.name], dtype=np.float64)
                    if tool.name in cov_beta:
                        tool._cov_beta = np.array(cov_beta[tool.name], dtype=np.float64)
                # Refresh ToolConfigs with restored coverage
                self._refresh_tool_configs(self.retriever_router, self._retriever_tools)
                if self._verbose:
                    logger.info("Restored retriever router state")
            except (ValueError, KeyError) as e:
                logger.warning(f"Could not restore retriever state: {e}")

        # LLM router
        if "llm" in state and self.llm_router:
            try:
                self.llm_router._agent.reliability_table = np.array(
                    state["llm"]["reliability_table"], dtype=np.float64,
                )
                cov_alpha = state["llm"].get("coverage_alpha", {})
                cov_beta = state["llm"].get("coverage_beta", {})
                for tool in self._llm_tools:
                    if tool.name in cov_alpha:
                        tool._cov_alpha = np.array(cov_alpha[tool.name], dtype=np.float64)
                    if tool.name in cov_beta:
                        tool._cov_beta = np.array(cov_beta[tool.name], dtype=np.float64)
                self._refresh_tool_configs(self.llm_router, self._llm_tools)
                if self._verbose:
                    logger.info("Restored LLM router state")
            except (ValueError, KeyError) as e:
                logger.warning(f"Could not restore LLM state: {e}")

        # Depth optimizer
        if "depth" in state and self.depth_optimizer:
            try:
                self.depth_optimizer.router._agent.reliability_table = np.array(
                    state["depth"]["reliability_table"], dtype=np.float64,
                )
                cov_alpha = state["depth"].get("coverage_alpha", {})
                cov_beta = state["depth"].get("coverage_beta", {})
                for tool in self.depth_optimizer.tools:
                    if tool.name in cov_alpha:
                        tool._cov_alpha = np.array(cov_alpha[tool.name], dtype=np.float64)
                    if tool.name in cov_beta:
                        tool._cov_beta = np.array(cov_beta[tool.name], dtype=np.float64)
                self._refresh_tool_configs(self.depth_optimizer.router, self.depth_optimizer.tools)
                if self._verbose:
                    logger.info("Restored depth optimizer state")
            except (ValueError, KeyError) as e:
                logger.warning(f"Could not restore depth state: {e}")

        # Feedback judge
        if "feedback_judge" in state and self.feedback_judge:
            try:
                self.feedback_judge.router._agent.reliability_table = np.array(
                    state["feedback_judge"]["reliability_table"], dtype=np.float64,
                )
                cov_alpha = state["feedback_judge"].get("coverage_alpha", {})
                cov_beta = state["feedback_judge"].get("coverage_beta", {})
                for tool in self.feedback_judge.tools:
                    if tool.name in cov_alpha:
                        tool._cov_alpha = np.array(cov_alpha[tool.name], dtype=np.float64)
                    if tool.name in cov_beta:
                        tool._cov_beta = np.array(cov_beta[tool.name], dtype=np.float64)
                self._refresh_tool_configs(self.feedback_judge.router, self.feedback_judge.tools)
                if self._verbose:
                    logger.info("Restored feedback judge state")
            except (ValueError, KeyError) as e:
                logger.warning(f"Could not restore feedback judge state: {e}")

    def _refresh_tool_configs(self, router: Router, tools) -> None:
        """Refresh Router's cached ToolConfigs from tools' current coverage."""
        for idx, tool in enumerate(tools):
            old = router._tool_configs[idx]
            router._tool_configs[idx] = ToolConfig(
                cost=old.cost,
                coverage_by_category=tool.coverage(self._categories),
            )
