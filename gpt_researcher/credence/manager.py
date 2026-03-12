"""CredenceManager: owns Router instances and manages state persistence.

Central coordinator for all three integration phases. Each phase uses
a separate Router instance. State is persisted to JSON for cross-session learning.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from credence.inference.voi import ScoringRule
from credence_router.router import Router

from .categories import RESEARCH_CATEGORIES
from .config import get_credence_config
from .retriever_tool import RetrieverTool
from .llm_tool import LLMTool
from .depth_optimizer import SearchDepthOptimizer

logger = logging.getLogger(__name__)


class CredenceManager:
    """Owns Router instances for all three integration phases.

    Initialized from a GPT-Researcher Config object. Handles state
    persistence so learned reliability accumulates across research tasks.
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
        self._latency_weight = self._cred_cfg["credence_latency_weight"]
        self._verbose = self._cred_cfg["credence_verbose"]

        # Phase 1: Retriever routing
        self.retriever_router: Router | None = None
        if self._cred_cfg["credence_retriever_routing"] and retriever_classes:
            self._init_retriever_router(retriever_classes)

        # Phase 2: LLM model routing
        self.llm_router: Router | None = None
        if self._cred_cfg["credence_llm_routing"]:
            self._init_llm_router(cfg)

        # Phase 3: Search depth optimization
        self.depth_optimizer: SearchDepthOptimizer | None = None
        if self._cred_cfg["credence_search_depth_opt"]:
            self.depth_optimizer = SearchDepthOptimizer(
                categories=self._categories,
                latency_weight=self._latency_weight,
            )

        # Load persisted state if it exists
        self._load_state()

        if self._verbose:
            logger.info(
                f"CredenceManager initialized: "
                f"retriever_routing={self.retriever_router is not None}, "
                f"llm_routing={self.llm_router is not None}, "
                f"depth_opt={self.depth_optimizer is not None}"
            )

    @property
    def enabled(self) -> bool:
        return self._cred_cfg["credence_enabled"]

    def _init_retriever_router(self, retriever_classes: list) -> None:
        """Initialize Phase 1 retriever router."""
        # Filter out MCP retrievers — they're handled separately
        non_mcp = [
            rc for rc in retriever_classes
            if "mcpretriever" not in rc.__name__.lower()
        ]
        if len(non_mcp) < 2:
            logger.info("Fewer than 2 non-MCP retrievers, skipping retriever routing")
            return

        tools = [RetrieverTool(rc, self._categories) for rc in non_mcp]
        scoring = ScoringRule(reward_correct=0.01, penalty_wrong=-0.005, reward_abstain=0.0)

        self.retriever_router = Router(
            tools=tools,
            categories=self._categories,
            scoring=scoring,
            latency_weight=self._latency_weight,
        )
        if self._verbose:
            logger.info(f"Retriever router: {[t.name for t in tools]}")

    def _init_llm_router(self, cfg) -> None:
        """Initialize Phase 2 LLM model router."""
        tiers = []
        if hasattr(cfg, "fast_llm_model") and cfg.fast_llm_model:
            tiers.append(LLMTool("fast", cfg.fast_llm_model, self._categories))
        if hasattr(cfg, "smart_llm_model") and cfg.smart_llm_model:
            tiers.append(LLMTool("smart", cfg.smart_llm_model, self._categories))
        if hasattr(cfg, "strategic_llm_model") and cfg.strategic_llm_model:
            tiers.append(LLMTool("strategic", cfg.strategic_llm_model, self._categories))

        if len(tiers) < 2:
            logger.info("Fewer than 2 LLM tiers configured, skipping LLM routing")
            return

        scoring = ScoringRule(reward_correct=0.01, penalty_wrong=-0.005, reward_abstain=0.0)

        self.llm_router = Router(
            tools=tiers,
            categories=self._categories,
            scoring=scoring,
            latency_weight=self._latency_weight,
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
            # Return the chosen retriever + MCP retrievers
            chosen = [non_mcp[answer.choice]]
            return chosen + mcp
        else:
            # Abstained — use all retrievers
            return retriever_classes

    def report_retriever_outcome(self, correct: bool) -> None:
        """Report retriever routing outcome for learning."""
        if self.retriever_router:
            self.retriever_router.report_outcome(correct)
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

    def _save_state(self) -> None:
        """Persist all router states to disk."""
        state = {}
        if self.retriever_router:
            state["retriever"] = {
                "reliability_table": self.retriever_router._agent.reliability_table.tolist(),
                "tool_names": [t.name for t in self.retriever_router._tools],
                "categories": list(self._categories),
            }
        if self.llm_router:
            state["llm"] = {
                "reliability_table": self.llm_router._agent.reliability_table.tolist(),
                "tool_names": [t.name for t in self.llm_router._tools],
                "categories": list(self._categories),
            }
        if self.depth_optimizer:
            state["depth"] = {
                "reliability_table": self.depth_optimizer.router._agent.reliability_table.tolist(),
                "tool_names": [t.name for t in self.depth_optimizer.router._tools],
                "categories": list(self._categories),
            }

        if state:
            self._state_path.write_text(json.dumps(state, indent=2))
            if self._verbose:
                logger.info(f"Saved credence state to {self._state_path}")

    def _load_state(self) -> None:
        """Restore router states from disk."""
        if not self._state_path.exists():
            return

        try:
            state = json.loads(self._state_path.read_text())
        except (json.JSONDecodeError, OSError) as e:
            logger.warning(f"Could not load credence state: {e}")
            return

        import numpy as np

        if "retriever" in state and self.retriever_router:
            try:
                self.retriever_router._agent.reliability_table = np.array(
                    state["retriever"]["reliability_table"], dtype=np.float64,
                )
                if self._verbose:
                    logger.info("Restored retriever router state")
            except (ValueError, KeyError) as e:
                logger.warning(f"Could not restore retriever state: {e}")

        if "llm" in state and self.llm_router:
            try:
                self.llm_router._agent.reliability_table = np.array(
                    state["llm"]["reliability_table"], dtype=np.float64,
                )
                if self._verbose:
                    logger.info("Restored LLM router state")
            except (ValueError, KeyError) as e:
                logger.warning(f"Could not restore LLM state: {e}")

        if "depth" in state and self.depth_optimizer:
            try:
                self.depth_optimizer.router._agent.reliability_table = np.array(
                    state["depth"]["reliability_table"], dtype=np.float64,
                )
                if self._verbose:
                    logger.info("Restored depth optimizer state")
            except (ValueError, KeyError) as e:
                logger.warning(f"Could not restore depth state: {e}")
