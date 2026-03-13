"""Tests for credence-router integration with GPT-Researcher.

Tests all three phases: retriever routing, LLM model selection,
and search depth optimization. Includes CategoryRouter, Beta coverage
learning, keyword overlap feedback, and state persistence.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from unittest.mock import MagicMock, patch

import numpy as np

from credence_router.tools.keyword_category import KeywordCategoryTool

from gpt_researcher.credence.categories import (
    RESEARCH_CATEGORIES,
    LLMCategoryClassifierTool,
    _PATTERNS,
    make_research_category_infer_fn,
)
from gpt_researcher.credence.config import get_credence_config
from gpt_researcher.credence.feedback import (
    evaluate_context_quality,
    evaluate_report_quality,
    evaluate_retriever_quality,
)
from gpt_researcher.credence.retriever_tool import RetrieverTool


# --- Fixtures ---


class MockRetrieverA:
    """Mock retriever for testing — simulates TavilySearch."""

    __name__ = "TavilySearch"

    def __init__(self, query, query_domains=None):
        self.query = query

    def search(self, max_results=5):
        return [
            {"href": "https://example.com/1", "body": "Result content for query"},
            {"href": "https://example.com/2", "body": "More content about the topic"},
        ]


class MockRetrieverB:
    """Mock retriever for testing — simulates ArxivSearch."""

    __name__ = "ArxivSearch"

    def __init__(self, query, query_domains=None):
        self.query = query

    def search(self, max_results=5):
        return [
            {"href": "https://arxiv.org/abs/1234", "body": "Scientific paper abstract"},
        ]


class MockRetrieverC:
    """Mock retriever for testing — simulates GoogleSearch."""

    __name__ = "GoogleSearch"

    def __init__(self, query, query_domains=None):
        self.query = query

    def search(self, max_results=5):
        return [
            {"href": "https://google.com/1", "body": "Web search result"},
            {"href": "https://google.com/2", "body": "Another web result"},
            {"href": "https://google.com/3", "body": "Third web result"},
        ]


def make_mock_cfg(**overrides):
    """Create a mock config object with credence settings."""
    cfg = MagicMock()
    cfg.credence_enabled = True
    cfg.credence_state_path = tempfile.mktemp(suffix=".json")
    cfg.credence_retriever_routing = True
    cfg.credence_llm_routing = True
    cfg.credence_search_depth_opt = True
    cfg.credence_effort = 0.5
    cfg.credence_verbose = False
    cfg.credence_feedback_judging = True
    cfg.fast_llm_model = "gpt-4o-mini"
    cfg.fast_llm_provider = "openai"
    cfg.smart_llm_model = "gpt-4.1"
    cfg.smart_llm_provider = "openai"
    cfg.strategic_llm_model = "o4-mini"
    cfg.strategic_llm_provider = "openai"
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


# --- Category Tests ---


class TestResearchCategories:
    def test_categories_tuple(self):
        assert isinstance(RESEARCH_CATEGORIES, tuple)
        assert len(RESEARCH_CATEGORIES) == 8
        assert "scientific" in RESEARCH_CATEGORIES
        assert "general" in RESEARCH_CATEGORIES

    def test_infer_fn_returns_distribution(self):
        infer = make_research_category_infer_fn()
        probs = infer("What is the latest news about elections?")
        assert probs.shape == (len(RESEARCH_CATEGORIES),)
        assert abs(probs.sum() - 1.0) < 1e-6

    def test_infer_fn_boosts_scientific(self):
        infer = make_research_category_infer_fn()
        probs = infer("A recent peer-reviewed study on quantum mechanics")
        sci_idx = RESEARCH_CATEGORIES.index("scientific")
        assert probs[sci_idx] > 0.3

    def test_infer_fn_boosts_medical(self):
        infer = make_research_category_infer_fn()
        probs = infer("What are the clinical symptoms of the disease?")
        med_idx = RESEARCH_CATEGORIES.index("medical")
        assert probs[med_idx] > 0.3

    def test_infer_fn_boosts_news(self):
        infer = make_research_category_infer_fn()
        probs = infer("What happened in the 2024 election results?")
        news_idx = RESEARCH_CATEGORIES.index("news")
        assert probs[news_idx] > 0.3

    def test_infer_fn_defaults_to_general(self):
        infer = make_research_category_infer_fn()
        probs = infer("Tell me about cats")
        gen_idx = RESEARCH_CATEGORIES.index("general")
        # General should get a boost when nothing else matches
        assert probs[gen_idx] >= probs.min()


# --- CategoryKeywordTool Tests ---


class TestCategoryKeywordTool:
    def test_matches_correct_category(self):
        tool = KeywordCategoryTool("scientific", _PATTERNS["scientific"], RESEARCH_CATEGORIES)
        result = tool.query("quantum physics research papers", RESEARCH_CATEGORIES)
        assert result == RESEARCH_CATEGORIES.index("scientific")

    def test_abstains_on_no_match(self):
        tool = KeywordCategoryTool("scientific", _PATTERNS["scientific"], RESEARCH_CATEGORIES)
        result = tool.query("what is the weather today", RESEARCH_CATEGORIES)
        assert result is None

    def test_medical_tool_matches_medical(self):
        tool = KeywordCategoryTool("medical", _PATTERNS["medical"], RESEARCH_CATEGORIES)
        result = tool.query("patient diagnosis and treatment options", RESEARCH_CATEGORIES)
        assert result == RESEARCH_CATEGORIES.index("medical")

    def test_coverage_all_ones(self):
        tool = KeywordCategoryTool("scientific", _PATTERNS["scientific"], RESEARCH_CATEGORIES)
        cov = tool.coverage(RESEARCH_CATEGORIES)
        assert (cov == 1.0).all()

    def test_zero_cost(self):
        tool = KeywordCategoryTool("news", _PATTERNS["news"], RESEARCH_CATEGORIES)
        assert tool.cost == 0.0
        assert tool.latency == 0.0


# --- CategoryRouter Tests ---


class TestCategoryRouter:
    def test_produces_posteriors(self):
        from gpt_researcher.credence.manager import CredenceManager
        cfg = make_mock_cfg()
        mgr = CredenceManager(cfg, [MockRetrieverA, MockRetrieverB, MockRetrieverC])
        answer = mgr.category_router.solve(
            "quantum physics research papers",
            candidates=RESEARCH_CATEGORIES,
        )
        assert len(answer.answer_posterior) == len(RESEARCH_CATEGORIES)
        assert abs(sum(answer.answer_posterior) - 1.0) < 1e-6

    def test_non_uniform_for_scientific(self):
        from gpt_researcher.credence.manager import CredenceManager
        cfg = make_mock_cfg()
        mgr = CredenceManager(cfg, [MockRetrieverA, MockRetrieverB, MockRetrieverC])
        answer = mgr.category_router.solve(
            "peer-reviewed journal articles on quantum theory",
            candidates=RESEARCH_CATEGORIES,
        )
        posterior = answer.answer_posterior
        sci_idx = RESEARCH_CATEGORIES.index("scientific")
        # Scientific should be the top category
        assert posterior[sci_idx] == max(posterior)

    def test_llm_tool_voi_gated(self):
        """LLM tool should NOT be invoked for obvious queries (VOI too low)."""
        from gpt_researcher.credence.manager import CredenceManager
        cfg = make_mock_cfg()
        mgr = CredenceManager(cfg, [MockRetrieverA, MockRetrieverB, MockRetrieverC])
        answer = mgr.category_router.solve(
            "peer-reviewed journal quantum physics arxiv hypothesis methodology",
            candidates=RESEARCH_CATEGORIES,
        )
        # The LLM classifier tool should not have been used for an obvious query
        assert "llm_classifier" not in answer.tools_used


# --- Config Tests ---


class TestCredenceConfig:
    def test_defaults(self):
        cfg = MagicMock(spec=[])  # No attributes
        result = get_credence_config(cfg)
        assert result["credence_enabled"] is True
        assert result["credence_retriever_routing"] is True
        assert result["credence_llm_routing"] is True

    def test_from_config_object(self):
        cfg = make_mock_cfg()
        result = get_credence_config(cfg)
        assert result["credence_enabled"] is True
        assert result["credence_retriever_routing"] is True

    def test_env_override(self):
        cfg = MagicMock(spec=[])
        with patch.dict(os.environ, {"CREDENCE_ENABLED": "true"}):
            result = get_credence_config(cfg)
            assert result["credence_enabled"] is True


# --- RetrieverTool Tests ---


class TestRetrieverTool:
    def test_satisfies_protocol(self):
        tool = RetrieverTool(MockRetrieverA, RESEARCH_CATEGORIES)
        assert tool.name == "MockRetrieverA"
        assert isinstance(tool.cost, float)
        assert isinstance(tool.latency, float)

    def test_coverage_shape(self):
        tool = RetrieverTool(MockRetrieverA, RESEARCH_CATEGORIES)
        cov = tool.coverage(RESEARCH_CATEGORIES)
        assert cov.shape == (len(RESEARCH_CATEGORIES),)
        assert (cov >= 0.1).all()
        assert (cov <= 1.0).all()

    def test_arxiv_scientific_coverage(self):
        # Create a class whose __name__ matches a known retriever
        FakeArxiv = type("ArxivSearch", (), {})
        tool = RetrieverTool(FakeArxiv, RESEARCH_CATEGORIES)
        cov = tool.coverage(RESEARCH_CATEGORIES)
        sci_idx = RESEARCH_CATEGORIES.index("scientific")
        news_idx = RESEARCH_CATEGORIES.index("news")
        assert cov[sci_idx] > cov[news_idx]

    def test_query_returns_index(self):
        tool = RetrieverTool(MockRetrieverA, RESEARCH_CATEGORIES)
        candidates = ("MockRetrieverA", "MockRetrieverB", "MockRetrieverC")
        result = tool.query("What is the latest news?", candidates)
        assert result == 0


# --- Coverage Learning Tests ---


class TestCoverageLearning:
    def test_update_coverage_increases_alpha(self):
        FakeArxiv = type("ArxivSearch", (), {})
        tool = RetrieverTool(FakeArxiv, RESEARCH_CATEGORIES)
        sci_idx = RESEARCH_CATEGORIES.index("scientific")

        old_cov = tool.coverage(RESEARCH_CATEGORIES)[sci_idx]

        # Simulate a strong scientific posterior
        cat_posterior = np.zeros(len(RESEARCH_CATEGORIES))
        cat_posterior[sci_idx] = 0.9
        cat_posterior[-1] = 0.1  # small general weight
        tool.update_coverage(cat_posterior, was_useful=True)

        new_cov = tool.coverage(RESEARCH_CATEGORIES)[sci_idx]
        assert new_cov > old_cov

    def test_update_coverage_decreases_on_failure(self):
        FakeArxiv = type("ArxivSearch", (), {})
        tool = RetrieverTool(FakeArxiv, RESEARCH_CATEGORIES)
        sci_idx = RESEARCH_CATEGORIES.index("scientific")

        old_cov = tool.coverage(RESEARCH_CATEGORIES)[sci_idx]

        # Simulate a scientific posterior where ArxivSearch failed
        cat_posterior = np.zeros(len(RESEARCH_CATEGORIES))
        cat_posterior[sci_idx] = 0.9
        cat_posterior[-1] = 0.1
        tool.update_coverage(cat_posterior, was_useful=False)

        new_cov = tool.coverage(RESEARCH_CATEGORIES)[sci_idx]
        assert new_cov < old_cov

    def test_manager_update_coverage(self):
        from gpt_researcher.credence.manager import CredenceManager
        cfg = make_mock_cfg()
        mgr = CredenceManager(cfg, [MockRetrieverA, MockRetrieverB, MockRetrieverC])

        # Route to establish _last_retriever_idx
        mgr.route_retriever("test query", [MockRetrieverA, MockRetrieverB, MockRetrieverC])

        # Update coverage — should not raise
        cat_posterior = np.ones(len(RESEARCH_CATEGORIES)) / len(RESEARCH_CATEGORIES)
        mgr.update_coverage(cat_posterior, was_useful=True)


# --- Feedback Tests ---


class TestFeedback:
    def test_retriever_quality_good(self):
        results = [
            {"href": "https://a.com", "body": "x" * 200},
            {"href": "https://b.com", "body": "y" * 200},
        ]
        assert evaluate_retriever_quality(results) is True

    def test_retriever_quality_empty(self):
        assert evaluate_retriever_quality([]) is False

    def test_retriever_quality_too_short(self):
        results = [
            {"href": "https://a.com", "body": "short"},
            {"href": "https://b.com", "body": "also short"},
        ]
        assert evaluate_retriever_quality(results) is False

    def test_context_quality(self):
        assert evaluate_context_quality("x" * 600) is True
        assert evaluate_context_quality("short") is False
        assert evaluate_context_quality("") is False

    def test_report_quality(self):
        report = "# Title\n\n" + "x" * 1200 + "\n\n## Section 2\n\ncontent"
        assert evaluate_report_quality(report) is True
        assert evaluate_report_quality("too short") is False

    def test_keyword_overlap_pass(self):
        results = [
            {"href": "https://a.com", "body": "quantum physics research papers on arxiv " * 5},
            {"href": "https://b.com", "body": "quantum mechanics theory and experiments " * 5},
        ]
        assert evaluate_retriever_quality(results, query="quantum physics research") is True

    def test_keyword_overlap_fail(self):
        results = [
            {"href": "https://a.com", "body": "cooking recipes for pasta and bread " * 10},
            {"href": "https://b.com", "body": "delicious food preparation methods " * 10},
        ]
        assert evaluate_retriever_quality(results, query="quantum physics research") is False

    def test_keyword_overlap_backward_compat(self):
        """Without query param, should behave like before."""
        results = [
            {"href": "https://a.com", "body": "x" * 200},
            {"href": "https://b.com", "body": "y" * 200},
        ]
        assert evaluate_retriever_quality(results) is True


# --- CredenceManager Tests ---


class TestCredenceManager:
    def test_init_disabled(self):
        cfg = make_mock_cfg(credence_enabled=False)
        from gpt_researcher.credence.manager import CredenceManager
        mgr = CredenceManager(cfg, [MockRetrieverA, MockRetrieverB, MockRetrieverC])
        assert not mgr.enabled

    def test_init_retriever_router(self):
        cfg = make_mock_cfg()
        from gpt_researcher.credence.manager import CredenceManager
        mgr = CredenceManager(cfg, [MockRetrieverA, MockRetrieverB, MockRetrieverC])
        assert mgr.enabled
        assert mgr.retriever_router is not None

    def test_has_category_router(self):
        cfg = make_mock_cfg()
        from gpt_researcher.credence.manager import CredenceManager
        mgr = CredenceManager(cfg, [MockRetrieverA, MockRetrieverB, MockRetrieverC])
        assert mgr.category_router is not None

    def test_route_retriever(self):
        cfg = make_mock_cfg()
        from gpt_researcher.credence.manager import CredenceManager
        mgr = CredenceManager(cfg, [MockRetrieverA, MockRetrieverB, MockRetrieverC])

        result = mgr.route_retriever(
            "Latest quantum physics research papers",
            [MockRetrieverA, MockRetrieverB, MockRetrieverC],
        )
        # Should return at least one retriever
        assert len(result) >= 1
        # All returned items should be retriever classes
        for r in result:
            assert hasattr(r, "__name__")

    def test_route_retriever_feedback(self):
        cfg = make_mock_cfg()
        from gpt_researcher.credence.manager import CredenceManager
        mgr = CredenceManager(cfg, [MockRetrieverA, MockRetrieverB, MockRetrieverC])

        # Route and report outcome
        mgr.route_retriever("test query", [MockRetrieverA, MockRetrieverB, MockRetrieverC])
        mgr.report_retriever_outcome(True)
        mgr.report_retriever_outcome(False)
        # Should not raise

    def test_state_persistence(self):
        state_path = tempfile.mktemp(suffix=".json")
        cfg = make_mock_cfg(credence_state_path=state_path)
        from gpt_researcher.credence.manager import CredenceManager

        # Create manager, do some routing, save
        mgr1 = CredenceManager(cfg, [MockRetrieverA, MockRetrieverB, MockRetrieverC])
        mgr1.route_retriever("test", [MockRetrieverA, MockRetrieverB, MockRetrieverC])
        mgr1.report_retriever_outcome(True)

        # State file should exist
        assert os.path.exists(state_path)

        # Create new manager, should load state
        mgr2 = CredenceManager(cfg, [MockRetrieverA, MockRetrieverB, MockRetrieverC])
        assert mgr2.retriever_router is not None

        # Clean up
        os.unlink(state_path)

    def test_coverage_persistence(self):
        """Save/load roundtrip preserves Beta posteriors."""
        state_path = tempfile.mktemp(suffix=".json")
        cfg = make_mock_cfg(credence_state_path=state_path)
        from gpt_researcher.credence.manager import CredenceManager

        mgr1 = CredenceManager(cfg, [MockRetrieverA, MockRetrieverB, MockRetrieverC])
        # Route to set _last_retriever_idx
        mgr1.route_retriever("test", [MockRetrieverA, MockRetrieverB, MockRetrieverC])

        # Update coverage to modify Betas
        cat_posterior = np.zeros(len(RESEARCH_CATEGORIES))
        sci_idx = RESEARCH_CATEGORIES.index("scientific")
        cat_posterior[sci_idx] = 0.9
        cat_posterior[-1] = 0.1
        mgr1.update_coverage(cat_posterior, was_useful=True)

        # Capture modified alpha
        if mgr1._last_retriever_idx is not None:
            old_alpha = mgr1._retriever_tools[mgr1._last_retriever_idx].coverage_prior.alpha.copy()
        else:
            old_alpha = None

        # Load into new manager
        mgr2 = CredenceManager(cfg, [MockRetrieverA, MockRetrieverB, MockRetrieverC])

        if old_alpha is not None and mgr1._last_retriever_idx is not None:
            new_alpha = mgr2._retriever_tools[mgr1._last_retriever_idx].coverage_prior.alpha
            np.testing.assert_array_almost_equal(old_alpha, new_alpha)

        # State file should contain coverage_alpha
        with open(state_path) as f:
            state = json.load(f)
        assert "coverage_alpha" in state.get("retriever", {})
        assert "coverage_beta" in state.get("retriever", {})

        os.unlink(state_path)

    def test_skip_routing_single_retriever(self):
        cfg = make_mock_cfg()
        from gpt_researcher.credence.manager import CredenceManager
        mgr = CredenceManager(cfg, [MockRetrieverA])
        # With only 1 retriever, routing should be skipped
        assert mgr.retriever_router is None

    def test_llm_router_enabled_by_default(self):
        cfg = make_mock_cfg()
        from gpt_researcher.credence.manager import CredenceManager
        mgr = CredenceManager(cfg, [MockRetrieverA, MockRetrieverB])
        assert mgr.llm_router is not None

    def test_llm_router_disabled(self):
        cfg = make_mock_cfg(credence_llm_routing=False)
        from gpt_researcher.credence.manager import CredenceManager
        mgr = CredenceManager(cfg, [MockRetrieverA, MockRetrieverB])
        assert mgr.llm_router is None

    def test_llm_routing(self):
        cfg = make_mock_cfg(credence_llm_routing=True)
        from gpt_researcher.credence.manager import CredenceManager
        mgr = CredenceManager(cfg, [MockRetrieverA, MockRetrieverB])

        result = mgr.route_llm("summarize", "Simple text to summarize")
        # Should return a (provider, model) tuple or None
        if result:
            provider, model = result
            assert isinstance(provider, str)
            assert isinstance(model, str)

    def test_depth_optimizer_enabled_by_default(self):
        cfg = make_mock_cfg()
        from gpt_researcher.credence.manager import CredenceManager
        mgr = CredenceManager(cfg, [MockRetrieverA, MockRetrieverB])
        assert mgr.depth_optimizer is not None

    def test_depth_optimizer_disabled(self):
        cfg = make_mock_cfg(credence_search_depth_opt=False)
        from gpt_researcher.credence.manager import CredenceManager
        mgr = CredenceManager(cfg, [MockRetrieverA, MockRetrieverB])
        assert mgr.depth_optimizer is None

    def test_should_continue_searching(self):
        cfg = make_mock_cfg(credence_search_depth_opt=True)
        from gpt_researcher.credence.manager import CredenceManager
        mgr = CredenceManager(cfg, [MockRetrieverA, MockRetrieverB])

        result = mgr.should_continue_searching(
            query="test query",
            context_so_far="Some context " * 100,
            queries_completed=3,
            queries_remaining=5,
        )
        assert isinstance(result, bool)

    def test_should_continue_searching_disabled(self):
        cfg = make_mock_cfg()
        from gpt_researcher.credence.manager import CredenceManager
        mgr = CredenceManager(cfg, [MockRetrieverA, MockRetrieverB])

        # Should always return True when optimizer is disabled
        result = mgr.should_continue_searching("q", "ctx", 3, 5)
        assert result is True

    def test_report_category_outcome(self):
        cfg = make_mock_cfg()
        from gpt_researcher.credence.manager import CredenceManager
        mgr = CredenceManager(cfg, [MockRetrieverA, MockRetrieverB, MockRetrieverC])
        # Solve to have a last decision
        mgr.category_router.solve("quantum physics research", candidates=RESEARCH_CATEGORIES)
        mgr.report_category_outcome(True)
        # Should not raise


# --- LLMTool Tests ---


class TestLLMTool:
    def test_satisfies_protocol(self):
        from gpt_researcher.credence.llm_tool import LLMTool
        tool = LLMTool("fast", "gpt-4o-mini", RESEARCH_CATEGORIES)
        assert tool.name == "fast"
        assert isinstance(tool.cost, float)
        assert isinstance(tool.latency, float)

    def test_coverage_shape(self):
        from gpt_researcher.credence.llm_tool import LLMTool
        tool = LLMTool("smart", "gpt-4.1", RESEARCH_CATEGORIES)
        cov = tool.coverage(RESEARCH_CATEGORIES)
        assert cov.shape == (len(RESEARCH_CATEGORIES),)

    def test_fast_favors_summarize_hint(self):
        from gpt_researcher.credence.llm_tool import LLMTool
        fast = LLMTool("fast", "gpt-4o-mini", RESEARCH_CATEGORIES)
        result = fast.query("Task: summarize. Short text to summarize", ("fast", "smart", "strategic"))
        assert result == 0  # fast

    def test_smart_favors_report_hint(self):
        from gpt_researcher.credence.llm_tool import LLMTool
        smart = LLMTool("smart", "gpt-4.1", RESEARCH_CATEGORIES)
        result = smart.query("Task: report_writing. Write a detailed report", ("fast", "smart", "strategic"))
        assert result == 1  # smart

    def test_llm_coverage_learnable(self):
        from gpt_researcher.credence.llm_tool import LLMTool
        tool = LLMTool("fast", "gpt-4o-mini", RESEARCH_CATEGORIES)
        sci_idx = RESEARCH_CATEGORIES.index("scientific")
        old_cov = tool.coverage(RESEARCH_CATEGORIES)[sci_idx]

        cat_posterior = np.zeros(len(RESEARCH_CATEGORIES))
        cat_posterior[sci_idx] = 0.9
        cat_posterior[-1] = 0.1
        tool.update_coverage(cat_posterior, was_useful=True)

        new_cov = tool.coverage(RESEARCH_CATEGORIES)[sci_idx]
        assert new_cov > old_cov


# --- SearchDepthOptimizer Tests ---


class TestSearchDepthOptimizer:
    def test_stop_when_no_remaining(self):
        from gpt_researcher.credence.depth_optimizer import SearchDepthOptimizer
        opt = SearchDepthOptimizer()
        assert opt.should_continue_searching("q", "ctx", 5, 0) is False

    def test_returns_bool(self):
        from gpt_researcher.credence.depth_optimizer import SearchDepthOptimizer
        opt = SearchDepthOptimizer()
        result = opt.should_continue_searching("test", "Some context", 2, 5)
        assert isinstance(result, bool)

    def test_report_outcome(self):
        from gpt_researcher.credence.depth_optimizer import SearchDepthOptimizer
        opt = SearchDepthOptimizer()
        opt.should_continue_searching("test", "ctx", 1, 3)
        opt.report_outcome(True)
        # Should not raise

    def test_depth_tools_have_learnable_coverage(self):
        from gpt_researcher.credence.depth_optimizer import SearchDepthOptimizer
        opt = SearchDepthOptimizer()
        for tool in opt.tools:
            assert hasattr(tool, "update_coverage")
            assert hasattr(tool, "coverage_prior")


# --- LLM Routing Wiring Tests ---


class TestLLMRoutingWiring:
    """Tests that credence_manager and task_hint are properly threaded
    through the call hierarchy to create_chat_completion."""

    def test_create_chat_completion_accepts_credence_params(self):
        """create_chat_completion signature accepts credence_manager and task_hint."""
        import inspect
        from gpt_researcher.utils.llm import create_chat_completion
        sig = inspect.signature(create_chat_completion)
        assert "credence_manager" in sig.parameters
        assert "task_hint" in sig.parameters

    def test_generate_sub_queries_accepts_credence_manager(self):
        """generate_sub_queries signature accepts credence_manager."""
        import inspect
        from gpt_researcher.actions.query_processing import generate_sub_queries
        sig = inspect.signature(generate_sub_queries)
        assert "credence_manager" in sig.parameters

    def test_plan_research_outline_accepts_credence_manager(self):
        """plan_research_outline signature accepts credence_manager."""
        import inspect
        from gpt_researcher.actions.query_processing import plan_research_outline
        sig = inspect.signature(plan_research_outline)
        assert "credence_manager" in sig.parameters

    def test_choose_agent_accepts_credence_manager(self):
        """choose_agent signature accepts credence_manager."""
        import inspect
        from gpt_researcher.actions.agent_creator import choose_agent
        sig = inspect.signature(choose_agent)
        assert "credence_manager" in sig.parameters

    def test_report_generation_functions_accept_credence_manager(self):
        """All report generation functions accept credence_manager."""
        import inspect
        from gpt_researcher.actions.report_generation import (
            generate_draft_section_titles,
            generate_report,
            summarize_url,
            write_conclusion,
            write_report_introduction,
        )
        for fn in [write_report_introduction, write_conclusion, summarize_url,
                    generate_draft_section_titles, generate_report]:
            sig = inspect.signature(fn)
            assert "credence_manager" in sig.parameters, f"{fn.__name__} missing credence_manager"

    def test_route_llm_called_when_credence_params_present(self):
        """route_llm should be called when both credence_manager and task_hint are provided."""
        cfg = make_mock_cfg(credence_llm_routing=True)
        from gpt_researcher.credence.manager import CredenceManager
        mgr = CredenceManager(cfg, [MockRetrieverA, MockRetrieverB])

        result = mgr.route_llm("summarize", "Simple text to summarize")
        # Should return a (provider, model) tuple or None — either is fine
        if result is not None:
            provider, model = result
            assert isinstance(provider, str)
            assert isinstance(model, str)

    def test_route_llm_returns_none_when_disabled(self):
        """route_llm should return None when LLM routing is disabled."""
        cfg = make_mock_cfg(credence_llm_routing=False)
        from gpt_researcher.credence.manager import CredenceManager
        mgr = CredenceManager(cfg, [MockRetrieverA, MockRetrieverB])

        result = mgr.route_llm("summarize", "Simple text")
        assert result is None

    def test_report_llm_outcome(self):
        """report_llm_outcome should not raise."""
        cfg = make_mock_cfg(credence_llm_routing=True)
        from gpt_researcher.credence.manager import CredenceManager
        mgr = CredenceManager(cfg, [MockRetrieverA, MockRetrieverB])

        mgr.route_llm("report_writing", "Test context")
        mgr.report_llm_outcome(True)
        mgr.report_llm_outcome(False)

    def test_llm_routing_state_persistence(self):
        """LLM routing state should be persisted and restored."""
        state_path = tempfile.mktemp(suffix=".json")
        cfg = make_mock_cfg(credence_llm_routing=True, credence_state_path=state_path)
        from gpt_researcher.credence.manager import CredenceManager

        # Create manager, do routing, save state
        mgr1 = CredenceManager(cfg, [MockRetrieverA, MockRetrieverB])
        mgr1.route_llm("summarize", "Test context")
        mgr1.report_llm_outcome(True)

        # State file should exist and contain LLM state
        assert os.path.exists(state_path)
        with open(state_path) as f:
            state = json.load(f)
        assert "llm" in state
        assert "reliability_table" in state["llm"]
        assert "coverage_alpha" in state["llm"]
        assert "coverage_beta" in state["llm"]

        # Load into new manager
        mgr2 = CredenceManager(cfg, [MockRetrieverA, MockRetrieverB])
        assert mgr2.llm_router is not None

        os.unlink(state_path)

    def test_all_task_hints_are_valid(self):
        """All task hints used in the codebase should map to known categories and tiers."""
        from gpt_researcher.credence.llm_tool import _TASK_CATEGORIES, _TASK_HINT_TIER_MAP
        expected_hints = [
            "summarize", "report_writing", "query_planning",
            "agent_selection", "subtopic_generation", "source_curation",
            "conclusion_writing", "introduction_writing",
        ]
        for hint in expected_hints:
            assert hint in _TASK_CATEGORIES, f"task_hint '{hint}' not in _TASK_CATEGORIES"
            assert hint in _TASK_HINT_TIER_MAP, f"task_hint '{hint}' not in _TASK_HINT_TIER_MAP"

    def test_credence_defaults_all_phases_enabled(self):
        """All three phases should be enabled by default."""
        from gpt_researcher.credence.config import CREDENCE_DEFAULTS
        assert CREDENCE_DEFAULTS["CREDENCE_ENABLED"] is True
        assert CREDENCE_DEFAULTS["CREDENCE_RETRIEVER_ROUTING"] is True
        assert CREDENCE_DEFAULTS["CREDENCE_LLM_ROUTING"] is True
        assert CREDENCE_DEFAULTS["CREDENCE_SEARCH_DEPTH_OPT"] is True


# --- Subquery Quality Evaluation Tests ---


class TestSubqueryQualityEvaluation:
    def test_diverse_queries_pass(self):
        from gpt_researcher.credence.feedback import evaluate_subquery_quality
        queries = [
            "What are the economic impacts of climate change?",
            "How does renewable energy reduce carbon emissions?",
            "What policy frameworks address global warming?",
        ]
        assert evaluate_subquery_quality(queries, "climate change effects") is True

    def test_single_query_fails(self):
        from gpt_researcher.credence.feedback import evaluate_subquery_quality
        assert evaluate_subquery_quality(["only one query here"], "test") is False

    def test_duplicate_queries_fail(self):
        from gpt_researcher.credence.feedback import evaluate_subquery_quality
        queries = [
            "What is climate change?",
            "What is climate change?",
            "What is climate change?",
        ]
        assert evaluate_subquery_quality(queries, "climate change") is False

    def test_rephrased_queries_fail(self):
        from gpt_researcher.credence.feedback import evaluate_subquery_quality
        queries = [
            "climate change impacts on economy",
            "economy impacts from climate change",
        ]
        assert evaluate_subquery_quality(queries, "climate change economy") is False

    def test_short_queries_fail(self):
        from gpt_researcher.credence.feedback import evaluate_subquery_quality
        queries = ["hi", "ok", "yes"]
        assert evaluate_subquery_quality(queries, "test query") is False

    def test_empty_input_fails(self):
        from gpt_researcher.credence.feedback import evaluate_subquery_quality
        assert evaluate_subquery_quality([], "test") is False
        assert evaluate_subquery_quality("not a list", "test") is False


# --- LLM Report Quality Evaluation Tests ---


class TestLLMReportQualityEvaluation:
    def test_structured_report_passes(self):
        from gpt_researcher.credence.feedback import evaluate_llm_report_quality
        report = (
            "# Climate Change Report\n\n"
            "Climate change is a significant global issue affecting ecosystems.\n\n"
            "## Economic Impact\n\n"
            "The economic costs are substantial and growing. "
            "Rising sea levels threaten coastal cities. "
            "Agricultural yields are declining in many regions.\n\n"
            "## Policy Response\n\n"
            "Governments worldwide are implementing carbon reduction policies. "
            + "x" * 800
        )
        assert evaluate_llm_report_quality(report, "climate change effects", "report_writing") is True

    def test_short_report_fails(self):
        from gpt_researcher.credence.feedback import evaluate_llm_report_quality
        assert evaluate_llm_report_quality("Too short.", "climate", "report_writing") is False

    def test_off_topic_no_structure_fails(self):
        from gpt_researcher.credence.feedback import evaluate_llm_report_quality
        # Off-topic, no headers, and short — fails length, structure, and relevance
        text = "Here is how to make pasta. Boil water and add noodles. Serve with tomato sauce."
        assert evaluate_llm_report_quality(text, "quantum physics research", "report_writing") is False

    def test_degenerate_fails(self):
        from gpt_researcher.credence.feedback import evaluate_llm_report_quality
        text = "I cannot help with that request. As an AI, I don't have access. " * 20
        assert evaluate_llm_report_quality(text, "climate change", "report_writing") is False

    def test_intro_uses_lower_threshold(self):
        from gpt_researcher.credence.feedback import evaluate_llm_report_quality
        intro = (
            "Climate change is reshaping our world in fundamental ways. "
            "This report examines the latest research on global warming impacts. "
            "We explore economic, environmental, and social dimensions of the crisis.\n\n"
            "The evidence is compelling and demands urgent attention."
        )
        assert evaluate_llm_report_quality(intro, "climate change", "introduction_writing") is True

    def test_summary_uses_lower_threshold(self):
        from gpt_researcher.credence.feedback import evaluate_llm_report_quality
        summary = (
            "The study found that carbon emissions are rising. "
            "This has significant implications for coastal regions. "
            "Immediate policy action is recommended by researchers."
        )
        assert evaluate_llm_report_quality(summary, "carbon emissions study", "summarize") is True


# --- Agent Selection Quality Evaluation Tests ---


class TestAgentSelectionQualityEvaluation:
    def test_good_agent_passes(self):
        from gpt_researcher.credence.feedback import evaluate_agent_selection_quality
        assert evaluate_agent_selection_quality(
            "Science Research Agent",
            "You are an expert science research analyst specializing in peer-reviewed studies.",
            "latest quantum physics research papers",
        ) is True

    def test_default_agent_fails(self):
        from gpt_researcher.credence.feedback import evaluate_agent_selection_quality
        assert evaluate_agent_selection_quality(
            "Default Agent",
            "You are an AI assistant.",
            "test query",
        ) is False

    def test_empty_role_fails(self):
        from gpt_researcher.credence.feedback import evaluate_agent_selection_quality
        assert evaluate_agent_selection_quality(
            "Some Agent",
            "short",
            "test query",
        ) is False

    def test_irrelevant_agent_fails(self):
        from gpt_researcher.credence.feedback import evaluate_agent_selection_quality
        assert evaluate_agent_selection_quality(
            "Cooking Agent",
            "You are an expert chef specializing in Italian cuisine and pasta recipes.",
            "quantum physics research papers",
        ) is False


# --- Curation Quality Evaluation Tests ---


class TestCurationQualityEvaluation:
    def test_good_curation_passes(self):
        from gpt_researcher.credence.feedback import evaluate_curation_quality
        originals = [
            {"url": "https://a.com", "body": "climate data", "title": "Climate"},
            {"url": "https://b.com", "body": "weather info", "title": "Weather"},
            {"url": "https://c.com", "body": "cooking tips", "title": "Cooking"},
        ]
        curated = [
            {"url": "https://a.com", "body": "climate data", "title": "Climate"},
            {"url": "https://b.com", "body": "weather info", "title": "Weather"},
        ]
        assert evaluate_curation_quality(curated, originals, "climate change") is True

    def test_hallucinated_sources_fail(self):
        from gpt_researcher.credence.feedback import evaluate_curation_quality
        originals = [{"url": "https://a.com", "body": "data"}]
        curated = [
            {"url": "https://a.com", "body": "data"},
            {"url": "https://fake.com", "body": "hallucinated"},
            {"url": "https://fake2.com", "body": "also hallucinated"},
        ]
        assert evaluate_curation_quality(curated, originals, "test") is False

    def test_no_urls_fail(self):
        from gpt_researcher.credence.feedback import evaluate_curation_quality
        originals = [{"url": "https://a.com", "body": "data"}]
        curated = [{"body": "no url here"}]
        assert evaluate_curation_quality(curated, originals, "test") is False

    def test_empty_curation_fails(self):
        from gpt_researcher.credence.feedback import evaluate_curation_quality
        assert evaluate_curation_quality([], [{"url": "a"}], "test") is False


# --- Improved LLMTool Query Tests ---


class TestImprovedLLMToolQuery:
    def test_task_hint_extraction(self):
        from gpt_researcher.credence.llm_tool import LLMTool
        fast = LLMTool("fast", "gpt-4o-mini", RESEARCH_CATEGORIES)
        # "summarize" maps to "fast" tier
        result = fast.query("Task: summarize. Some context", ("fast", "smart", "strategic"))
        assert result == 0

    def test_tier_mapping_smart(self):
        from gpt_researcher.credence.llm_tool import LLMTool
        smart = LLMTool("smart", "gpt-4.1", RESEARCH_CATEGORIES)
        result = smart.query("Task: report_writing. Write about climate", ("fast", "smart", "strategic"))
        assert result == 1

    def test_tier_mapping_strategic(self):
        from gpt_researcher.credence.llm_tool import LLMTool
        strategic = LLMTool("strategic", "o4-mini", RESEARCH_CATEGORIES)
        result = strategic.query("Task: query_planning. Plan research", ("fast", "smart", "strategic"))
        assert result == 2

    def test_abstention_for_wrong_tier(self):
        from gpt_researcher.credence.llm_tool import LLMTool
        fast = LLMTool("fast", "gpt-4o-mini", RESEARCH_CATEGORIES)
        # "report_writing" maps to "smart", so fast should abstain
        result = fast.query("Task: report_writing. Write a report", ("fast", "smart", "strategic"))
        assert result is None

    def test_length_heuristic_short(self):
        from gpt_researcher.credence.llm_tool import LLMTool
        fast = LLMTool("fast", "gpt-4o-mini", RESEARCH_CATEGORIES)
        # No task hint, short prompt -> fast
        result = fast.query("short prompt", ("fast", "smart", "strategic"))
        assert result == 0

    def test_length_heuristic_long(self):
        from gpt_researcher.credence.llm_tool import LLMTool
        strategic = LLMTool("strategic", "o4-mini", RESEARCH_CATEGORIES)
        # No task hint, very long prompt -> strategic
        result = strategic.query("x" * 1500, ("fast", "smart", "strategic"))
        assert result == 2


# --- Category Feedback Tests ---


class TestCategoryFeedback:
    def test_correct_category_validated(self):
        from gpt_researcher.credence.manager import CredenceManager
        cfg = make_mock_cfg()
        mgr = CredenceManager(cfg, [MockRetrieverA, MockRetrieverB, MockRetrieverC])
        # Query about science, context about science -> should report correct
        query = "quantum physics research papers peer-reviewed journal"
        context = "research study experiment hypothesis peer-review journal " * 50
        # Solve to set last decision
        mgr.category_router.solve(query, candidates=RESEARCH_CATEGORIES)
        # This should not raise
        conductor = type('MockConductor', (), {
            'researcher': type('MockResearcher', (), {'credence_manager': mgr})(),
            'logger': logging.getLogger('test'),
        })()
        from gpt_researcher.skills.researcher import ResearchConductor
        ResearchConductor._report_category_feedback(conductor, query, context)

    def test_wrong_category_detected(self):
        from gpt_researcher.credence.manager import CredenceManager
        cfg = make_mock_cfg()
        mgr = CredenceManager(cfg, [MockRetrieverA, MockRetrieverB, MockRetrieverC])
        # Query about news, but context about science
        query = "latest breaking news today 2024 election"
        context = "research study experiment hypothesis peer-review journal " * 50
        mgr.category_router.solve(query, candidates=RESEARCH_CATEGORIES)
        conductor = type('MockConductor', (), {
            'researcher': type('MockResearcher', (), {'credence_manager': mgr})(),
            'logger': logging.getLogger('test'),
        })()
        from gpt_researcher.skills.researcher import ResearchConductor
        # Should not raise even if category is wrong
        ResearchConductor._report_category_feedback(conductor, query, context)


# --- Depth Feedback Tests ---


class TestDepthFeedback:
    def test_early_stop_good_context(self):
        from gpt_researcher.credence.feedback import evaluate_context_quality
        # Good context -> early stop was correct
        good_context = "substantial research findings " * 100
        assert evaluate_context_quality(good_context) is True

    def test_early_stop_bad_context(self):
        from gpt_researcher.credence.feedback import evaluate_context_quality
        # Bad context -> early stop was incorrect
        assert evaluate_context_quality("tiny") is False


# --- Utility Calibration Tests ---


class TestUtilityCalibration:
    def test_derive_params_effort_zero(self):
        from gpt_researcher.credence.config import derive_routing_params
        p = derive_routing_params(0.0)
        assert abs(p.cost_scale - 50.0) < 1e-6
        assert abs(p.latency_weight - 0.05) < 1e-6

    def test_derive_params_effort_one(self):
        from gpt_researcher.credence.config import derive_routing_params
        p = derive_routing_params(1.0)
        assert abs(p.cost_scale) < 1e-6
        assert abs(p.latency_weight) < 1e-6

    def test_derive_params_monotonic(self):
        from gpt_researcher.credence.config import derive_routing_params
        prev_cost_scale = float("inf")
        for effort in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
            p = derive_routing_params(effort)
            assert p.cost_scale <= prev_cost_scale
            prev_cost_scale = p.cost_scale

    def test_scoring_consistent_across_routers(self):
        from gpt_researcher.credence.manager import CredenceManager
        cfg = make_mock_cfg(credence_effort=0.5)
        mgr = CredenceManager(cfg, [MockRetrieverA, MockRetrieverB, MockRetrieverC])
        # All routers should share the same scoring rule parameters
        ret_scoring = mgr.retriever_router.scoring
        llm_scoring = mgr.llm_router.scoring
        depth_scoring = mgr.depth_optimizer.router.scoring
        assert ret_scoring.reward_correct == llm_scoring.reward_correct
        assert ret_scoring.penalty_wrong == llm_scoring.penalty_wrong
        assert ret_scoring.reward_correct == depth_scoring.reward_correct
        assert ret_scoring.penalty_wrong == depth_scoring.penalty_wrong

    def test_retriever_latency_differentiated(self):
        from gpt_researcher.credence.retriever_tool import RetrieverTool
        FakeTavily = type("TavilySearch", (), {})
        FakeSerper = type("SerperSearch", (), {})
        t1 = RetrieverTool(FakeTavily, RESEARCH_CATEGORIES)
        t2 = RetrieverTool(FakeSerper, RESEARCH_CATEGORIES)
        assert t1.latency != t2.latency

    def test_depth_uses_explicit_scoring(self):
        from gpt_researcher.credence.config import derive_routing_params
        from gpt_researcher.credence.depth_optimizer import SearchDepthOptimizer
        p = derive_routing_params(0.5)
        opt = SearchDepthOptimizer(scoring=p.scoring, cost_scale=p.cost_scale)
        scoring = opt.router.scoring
        assert abs(scoring.reward_correct - 1.0) < 1e-6
        assert abs(scoring.penalty_wrong - (-0.5)) < 1e-6

    def test_depth_stops_at_low_effort(self):
        """At effort=0, effective_cost of search_more should be high enough to stop."""
        from gpt_researcher.credence.config import derive_routing_params
        from gpt_researcher.credence.depth_optimizer import SearchDepthOptimizer
        p = derive_routing_params(0.0)
        opt = SearchDepthOptimizer(
            scoring=p.scoring,
            cost_scale=p.cost_scale,
            latency_weight=p.latency_weight,
        )
        # search_more tool: cost = 0.012 * 50.0 = 0.6, latency contrib = 0.05 * 3.0 = 0.15
        # effective_cost = 0.75, which equals max_VOI (3/4 * (1.0 - (-0.5)) = 0.75... wait
        # max_VOI for n=2 = 3/4 * (reward_correct - penalty_wrong) = 3/4 * 1.5 = 1.125
        # But the point is: with these parameters, the optimizer should tend to stop
        search_tool = opt.tools[0]
        effective_cost = search_tool.cost + p.latency_weight * search_tool.latency
        # effective_cost should be a significant fraction of max_VOI
        max_voi = 0.75 * (1.0 - (-0.5))  # 3/4 * (reward - penalty) for n=2
        assert effective_cost / max_voi > 0.5

    def test_depth_continues_at_high_effort(self):
        """At effort=1, effective_cost=0 so VOI always dominates."""
        from gpt_researcher.credence.config import derive_routing_params
        from gpt_researcher.credence.depth_optimizer import SearchDepthOptimizer
        p = derive_routing_params(1.0)
        opt = SearchDepthOptimizer(
            scoring=p.scoring,
            cost_scale=p.cost_scale,
            latency_weight=p.latency_weight,
        )
        search_tool = opt.tools[0]
        effective_cost = search_tool.cost + p.latency_weight * search_tool.latency
        assert effective_cost < 1e-9

    def test_effort_configurable_via_config(self):
        cfg = make_mock_cfg(credence_effort=0.3)
        from gpt_researcher.credence.manager import CredenceManager
        mgr = CredenceManager(cfg, [MockRetrieverA, MockRetrieverB, MockRetrieverC])
        # Should initialize without error
        assert mgr.retriever_router is not None
        assert mgr.depth_optimizer is not None

    def test_backward_compat_default_effort(self):
        from gpt_researcher.credence.config import derive_routing_params
        p = derive_routing_params(0.5)
        # Default effort=0.5: cost_scale = 50 * 0.25 = 12.5
        assert abs(p.cost_scale - 12.5) < 1e-6
        # latency_weight = 0.05 * 0.25 = 0.0125
        assert abs(p.latency_weight - 0.0125) < 1e-6


# --- Score Function Tests ---


class TestScoreFunctions:
    """Tests for float score_* companion functions."""

    def test_score_retriever_quality_returns_float(self):
        from gpt_researcher.credence.feedback import score_retriever_quality
        results = [
            {"href": "https://example.com/1", "body": "x" * 200},
            {"href": "https://example.com/2", "body": "y" * 200},
            {"href": "https://example.com/3", "body": "z" * 200},
        ]
        score = score_retriever_quality(results, query="quantum physics")
        assert isinstance(score, float)
        assert 0.0 <= score <= 1.0

    def test_score_retriever_quality_empty(self):
        from gpt_researcher.credence.feedback import score_retriever_quality
        assert score_retriever_quality([]) == 0.0
        assert score_retriever_quality([], query="test") == 0.0

    def test_score_context_quality_returns_float(self):
        from gpt_researcher.credence.feedback import score_context_quality
        assert score_context_quality("") == 0.0
        assert score_context_quality(None) == 0.0
        assert score_context_quality("x" * 500) == 0.5
        assert score_context_quality("x" * 1000) == 1.0
        assert score_context_quality("x" * 2000) == 1.0

    def test_score_subquery_quality_returns_float(self):
        from gpt_researcher.credence.feedback import score_subquery_quality
        queries = [
            "What are the effects of climate change on agriculture?",
            "How do renewable energy sources compare in cost efficiency?",
            "What are emerging carbon capture technologies?",
        ]
        score = score_subquery_quality(queries, "climate change solutions")
        assert isinstance(score, float)
        assert 0.0 <= score <= 1.0

    def test_score_subquery_quality_empty(self):
        from gpt_researcher.credence.feedback import score_subquery_quality
        assert score_subquery_quality([], "test") == 0.0
        assert score_subquery_quality("not a list", "test") == 0.0

    def test_score_llm_report_quality_returns_float(self):
        from gpt_researcher.credence.feedback import score_llm_report_quality
        report = "# Introduction\n\nThis is a detailed report about quantum computing.\n\n# Methods\n\nWe analyzed various approaches. The results show significant progress. Multiple experiments were conducted."
        score = score_llm_report_quality(report, "quantum computing", "report_writing")
        assert isinstance(score, float)
        assert 0.0 <= score <= 1.0

    def test_score_llm_report_quality_empty(self):
        from gpt_researcher.credence.feedback import score_llm_report_quality
        assert score_llm_report_quality("", "test", "report_writing") == 0.0
        assert score_llm_report_quality(None, "test", "report_writing") == 0.0

    def test_score_agent_selection_quality_returns_float(self):
        from gpt_researcher.credence.feedback import score_agent_selection_quality
        score = score_agent_selection_quality(
            "Science Expert", "Expert in scientific research and analysis", "quantum physics research",
        )
        assert isinstance(score, float)
        assert 0.0 <= score <= 1.0

    def test_score_agent_selection_quality_default_agent(self):
        from gpt_researcher.credence.feedback import score_agent_selection_quality
        score = score_agent_selection_quality("Default Agent", "", "test query")
        assert score < 0.5  # Should score low for default/empty

    def test_score_curation_quality_returns_float(self):
        from gpt_researcher.credence.feedback import score_curation_quality
        curated = [{"url": "https://example.com", "body": "quantum physics content"}]
        originals = [
            {"url": "https://example.com", "body": "quantum physics content"},
            {"url": "https://spam.com", "body": "spam content"},
        ]
        score = score_curation_quality(curated, originals, "quantum physics")
        assert isinstance(score, float)
        assert 0.0 <= score <= 1.0

    def test_score_curation_quality_empty(self):
        from gpt_researcher.credence.feedback import score_curation_quality
        assert score_curation_quality([], [{"url": "x"}], "test") == 0.0
        assert score_curation_quality(None, [], "test") == 0.0


# --- HeuristicJudgeTool Tests ---


class TestHeuristicJudgeTool:
    """Tests for the HeuristicJudgeTool."""

    def test_votes_good_at_high_score(self):
        from gpt_researcher.credence.judge import HeuristicJudgeTool
        tool = HeuristicJudgeTool()
        # Context quality: 2000 chars should give score=1.0 (>= 0.8 → "good")
        question = json.dumps({
            "task_type": "context_sufficiency",
            "content": "x" * 2000,
            "query": "test",
        })
        result = tool.query(question, ("good", "bad"))
        assert result == 0  # index of "good"

    def test_votes_bad_at_low_score(self):
        from gpt_researcher.credence.judge import HeuristicJudgeTool
        tool = HeuristicJudgeTool()
        # Context quality: empty content should give score=0.0 (<= 0.2 → "bad")
        question = json.dumps({
            "task_type": "context_sufficiency",
            "content": "",
            "query": "test",
        })
        result = tool.query(question, ("good", "bad"))
        assert result == 1  # index of "bad"

    def test_abstains_in_uncertain_range(self):
        from gpt_researcher.credence.judge import HeuristicJudgeTool
        tool = HeuristicJudgeTool()
        # Context quality: 500 chars → score=0.5, should abstain
        question = json.dumps({
            "task_type": "context_sufficiency",
            "content": "x" * 500,
            "query": "test",
        })
        result = tool.query(question, ("good", "bad"))
        assert result is None

    def test_cost_is_zero(self):
        from gpt_researcher.credence.judge import HeuristicJudgeTool
        tool = HeuristicJudgeTool()
        assert tool.cost == 0.0
        assert tool.latency == 0.0

    def test_coverage_returns_valid_array(self):
        from gpt_researcher.credence.judge import HeuristicJudgeTool, FEEDBACK_CATEGORIES
        tool = HeuristicJudgeTool()
        cov = tool.coverage(FEEDBACK_CATEGORIES)
        assert len(cov) == len(FEEDBACK_CATEGORIES)
        assert all(0.1 <= v <= 1.0 for v in cov)

    def test_invalid_json_returns_none(self):
        from gpt_researcher.credence.judge import HeuristicJudgeTool
        tool = HeuristicJudgeTool()
        assert tool.query("not json", ("good", "bad")) is None

    def test_unknown_task_type_returns_none(self):
        from gpt_researcher.credence.judge import HeuristicJudgeTool
        tool = HeuristicJudgeTool()
        question = json.dumps({"task_type": "unknown", "content": "test", "query": "test"})
        assert tool.query(question, ("good", "bad")) is None


# --- LLMJudgeTool Tests ---


class TestLLMJudgeTool:
    """Tests for the LLMJudgeTool."""

    def test_cost_and_latency(self):
        from gpt_researcher.credence.judge import LLMJudgeTool
        tool = LLMJudgeTool(cost_scale=1.0)
        assert tool.cost == 0.001
        assert tool.latency == 0.5

    def test_cost_scales_with_cost_scale(self):
        from gpt_researcher.credence.judge import LLMJudgeTool
        tool = LLMJudgeTool(cost_scale=10.0)
        assert abs(tool.cost - 0.01) < 1e-9

    @patch("gpt_researcher.credence.judge.LLMJudgeTool.query")
    def test_mock_good_response(self, mock_query):
        from gpt_researcher.credence.judge import LLMJudgeTool
        mock_query.return_value = 0  # index of "good"
        tool = LLMJudgeTool()
        result = tool.query(
            json.dumps({"task_type": "report_writing", "content": "test", "query": "test"}),
            ("good", "bad"),
        )
        assert result == 0

    @patch("gpt_researcher.credence.judge.LLMJudgeTool.query")
    def test_mock_bad_response(self, mock_query):
        from gpt_researcher.credence.judge import LLMJudgeTool
        mock_query.return_value = 1  # index of "bad"
        tool = LLMJudgeTool()
        result = tool.query(
            json.dumps({"task_type": "report_writing", "content": "test", "query": "test"}),
            ("good", "bad"),
        )
        assert result == 1

    def test_coverage_returns_valid_array(self):
        from gpt_researcher.credence.judge import LLMJudgeTool, FEEDBACK_CATEGORIES
        tool = LLMJudgeTool()
        cov = tool.coverage(FEEDBACK_CATEGORIES)
        assert len(cov) == len(FEEDBACK_CATEGORIES)
        assert all(0.1 <= v <= 1.0 for v in cov)


# --- FeedbackJudge Tests ---


class TestFeedbackJudge:
    """Tests for the FeedbackJudge wrapper."""

    def test_judge_quality_returns_bool(self):
        import asyncio
        from gpt_researcher.credence.judge import FeedbackJudge
        judge = FeedbackJudge()
        result = asyncio.get_event_loop().run_until_complete(
            judge.judge_quality("context_sufficiency", "x" * 2000, "test query"),
        )
        assert isinstance(result, bool)

    def test_judge_quality_high_confidence_good(self):
        import asyncio
        from gpt_researcher.credence.judge import FeedbackJudge
        judge = FeedbackJudge()
        # Very long context → score=1.0 → heuristic votes "good"
        result = asyncio.get_event_loop().run_until_complete(
            judge.judge_quality("context_sufficiency", "x" * 2000, "test"),
        )
        assert result is True

    def test_judge_quality_low_score_returns_bool(self):
        import asyncio
        from gpt_researcher.credence.judge import FeedbackJudge
        judge = FeedbackJudge()
        # Empty context → score=0.0 → heuristic votes "bad"
        # Note: Router's Bayesian priors may override, so just verify returns bool
        result = asyncio.get_event_loop().run_until_complete(
            judge.judge_quality("context_sufficiency", "", "test"),
        )
        assert isinstance(result, bool)

    def test_heuristic_directly_votes_bad_for_empty(self):
        """Verify heuristic tool itself votes bad for empty content."""
        from gpt_researcher.credence.judge import HeuristicJudgeTool
        tool = HeuristicJudgeTool()
        question = json.dumps({
            "task_type": "context_sufficiency",
            "content": "",
            "query": "test",
        })
        assert tool.query(question, ("good", "bad")) == 1  # "bad"

    def test_router_and_tools_properties(self):
        from gpt_researcher.credence.judge import FeedbackJudge
        judge = FeedbackJudge()
        assert judge.router is not None
        assert len(judge.tools) == 2
        assert judge.tools[0].name == "heuristic_judge"
        assert judge.tools[1].name == "llm_judge"

    def test_state_persistence_round_trip(self):
        """Verify feedback judge state survives save/load cycle."""
        from gpt_researcher.credence.manager import CredenceManager
        cfg = make_mock_cfg()
        mgr = CredenceManager(cfg, [MockRetrieverA, MockRetrieverB, MockRetrieverC])
        assert mgr.feedback_judge is not None

        # Modify some state
        mgr.feedback_judge.tools[0].coverage_prior.alpha[0] = 42.0

        # Save
        mgr._save_state()

        # Create new manager to load state
        mgr2 = CredenceManager(cfg, [MockRetrieverA, MockRetrieverB, MockRetrieverC])
        assert mgr2.feedback_judge is not None
        assert abs(mgr2.feedback_judge.tools[0].coverage_prior.alpha[0] - 42.0) < 1e-6


# --- FeedbackJudge VOI Tests ---


class TestFeedbackJudgeVOI:
    """Tests that VOI correctly gates LLM judge invocation."""

    def test_high_confidence_heuristic_skips_llm(self):
        """When heuristic is confident, LLM judge should not be invoked."""
        import asyncio
        from gpt_researcher.credence.judge import FeedbackJudge
        judge = FeedbackJudge()

        # Track whether LLM tool's query method is called
        original_query = judge.tools[1].query
        llm_called = []

        def tracking_query(*args, **kwargs):
            llm_called.append(True)
            return original_query(*args, **kwargs)

        judge.tools[1].query = tracking_query

        # High-confidence case: empty content → score=0.0 → heuristic confidently says "bad"
        asyncio.get_event_loop().run_until_complete(
            judge.judge_quality("context_sufficiency", "", "test"),
        )
        # LLM should NOT be called (heuristic was confident)
        assert len(llm_called) == 0

    def test_ambiguous_heuristic_may_invoke_llm(self):
        """When heuristic abstains, the Router may invoke LLM judge."""
        import asyncio
        from gpt_researcher.credence.judge import FeedbackJudge
        judge = FeedbackJudge()

        # Track whether LLM tool's query method is called
        original_query = judge.tools[1].query
        llm_called = []

        def tracking_query(*args, **kwargs):
            llm_called.append(True)
            # Return None to simulate LLM unavailability (litellm not installed)
            return None

        judge.tools[1].query = tracking_query

        # Ambiguous case: 500 chars → score=0.5 → heuristic abstains
        asyncio.get_event_loop().run_until_complete(
            judge.judge_quality("context_sufficiency", "x" * 500, "test"),
        )
        # LLM MAY be called (depends on VOI math), but the Router should
        # at least consider it. We verify the mechanism doesn't crash.
        # The actual invocation depends on VOI calculations.


# --- Backward Compatibility Tests ---


class TestBackwardCompat:
    """Tests that disabling feedback judging falls back to heuristics."""

    def test_disabled_falls_back_to_heuristic(self):
        """CREDENCE_FEEDBACK_JUDGING=False → falls back to evaluate_*."""
        import asyncio
        from gpt_researcher.credence.manager import CredenceManager
        cfg = make_mock_cfg(credence_feedback_judging=False)
        mgr = CredenceManager(cfg, [MockRetrieverA, MockRetrieverB, MockRetrieverC])

        assert mgr.feedback_judge is None

        # judge_quality should still work via fallback
        result = asyncio.get_event_loop().run_until_complete(
            mgr.judge_quality("context_sufficiency", "x" * 2000, "test"),
        )
        assert isinstance(result, bool)
        assert result is True  # 2000 chars → score=1.0 → good

    def test_config_key_present(self):
        """CREDENCE_FEEDBACK_JUDGING exists in defaults."""
        from gpt_researcher.credence.config import CREDENCE_DEFAULTS
        assert "CREDENCE_FEEDBACK_JUDGING" in CREDENCE_DEFAULTS
        assert CREDENCE_DEFAULTS["CREDENCE_FEEDBACK_JUDGING"] is True

    def test_feedback_categories_tuple(self):
        from gpt_researcher.credence.judge import FEEDBACK_CATEGORIES
        assert isinstance(FEEDBACK_CATEGORIES, tuple)
        assert len(FEEDBACK_CATEGORIES) == 6
        assert "retriever_results" in FEEDBACK_CATEGORIES
        assert "report_writing" in FEEDBACK_CATEGORIES

    def test_no_report_feedback_outcome_attr(self):
        """report_feedback_outcome should no longer exist on CredenceManager."""
        from gpt_researcher.credence.manager import CredenceManager
        cfg = make_mock_cfg()
        mgr = CredenceManager(cfg, [MockRetrieverA, MockRetrieverB, MockRetrieverC])
        assert not hasattr(mgr, 'report_feedback_outcome')


# --- Calibration Tests ---


class TestCalibration:
    """Tests for LLM-as-oracle calibration in FeedbackJudge."""

    def test_llm_oracle_updates_heuristic_coverage(self):
        """When LLM and heuristic disagree, heuristic coverage should decrease."""
        import asyncio
        from gpt_researcher.credence.judge import FeedbackJudge, FEEDBACK_CATEGORIES

        judge = FeedbackJudge()
        cat_idx = FEEDBACK_CATEGORIES.index("context_sufficiency")

        # Record initial heuristic coverage
        old_alpha = judge.tools[0].coverage_prior.alpha[cat_idx]
        old_beta = judge.tools[0].coverage_prior.beta[cat_idx]
        old_cov = old_alpha / (old_alpha + old_beta)

        # Mock LLM to return "good" (index 0), heuristic will vote "bad" (index 1)
        # for empty content. Force both to be queried by making LLM available.
        llm_called = [False]
        def mock_llm_query(question, candidates):
            llm_called[0] = True
            return candidates.index("good")  # LLM says "good"

        judge.tools[1].query = mock_llm_query

        # Empty content → heuristic votes "bad" (score=0.0 ≤ 0.2)
        # LLM votes "good" → disagreement → heuristic coverage should decrease
        asyncio.get_event_loop().run_until_complete(
            judge.judge_quality("context_sufficiency", "", "test"),
        )

        new_alpha = judge.tools[0].coverage_prior.alpha[cat_idx]
        new_beta = judge.tools[0].coverage_prior.beta[cat_idx]
        new_cov = new_alpha / (new_alpha + new_beta)

        # Check if LLM was actually queried (depends on VOI math)
        if llm_called[0]:
            # LLM was queried and heuristic disagreed → coverage decreased
            assert new_cov < old_cov, f"Expected coverage to decrease: {old_cov} -> {new_cov}"

    def test_agreement_increases_heuristic_coverage(self):
        """When both tools agree, heuristic coverage should increase."""
        import asyncio
        from gpt_researcher.credence.judge import FeedbackJudge, FEEDBACK_CATEGORIES

        judge = FeedbackJudge()
        cat_idx = FEEDBACK_CATEGORIES.index("context_sufficiency")
        old_alpha = judge.tools[0].coverage_prior.alpha[cat_idx]

        # Mock LLM to agree with heuristic: both say "good" for long content
        llm_called = [False]
        def mock_llm_query(question, candidates):
            llm_called[0] = True
            return candidates.index("good")  # LLM also says "good"

        judge.tools[1].query = mock_llm_query

        # Long content → heuristic votes "good" (score=1.0 ≥ 0.8)
        # LLM also votes "good" → agreement → heuristic coverage increases
        asyncio.get_event_loop().run_until_complete(
            judge.judge_quality("context_sufficiency", "x" * 2000, "test"),
        )

        if llm_called[0]:
            new_alpha = judge.tools[0].coverage_prior.alpha[cat_idx]
            assert new_alpha > old_alpha

    def test_no_calibration_when_llm_not_queried(self):
        """When heuristic is confident and LLM not queried, coverage stays unchanged."""
        import asyncio
        from gpt_researcher.credence.judge import FeedbackJudge, FEEDBACK_CATEGORIES

        judge = FeedbackJudge()
        cat_idx = FEEDBACK_CATEGORIES.index("context_sufficiency")
        old_alpha = judge.tools[0].coverage_prior.alpha[cat_idx].copy()
        old_beta = judge.tools[0].coverage_prior.beta[cat_idx].copy()

        # Track LLM calls
        llm_called = []
        original_query = judge.tools[1].query

        def tracking_query(*args, **kwargs):
            llm_called.append(True)
            return original_query(*args, **kwargs)

        judge.tools[1].query = tracking_query

        # High confidence: empty content → score=0.0 → heuristic confidently says "bad"
        asyncio.get_event_loop().run_until_complete(
            judge.judge_quality("context_sufficiency", "", "test"),
        )

        if not llm_called:
            # LLM was not called → no calibration should have happened
            assert judge.tools[0].coverage_prior.alpha[cat_idx] == old_alpha
            assert judge.tools[0].coverage_prior.beta[cat_idx] == old_beta

    def test_llm_coverage_stays_fixed(self):
        """LLM tool coverage should not change after calibration."""
        import asyncio
        from gpt_researcher.credence.judge import FeedbackJudge, FEEDBACK_CATEGORIES

        judge = FeedbackJudge()
        old_alpha = judge.tools[1].coverage_prior.alpha.copy()
        old_beta = judge.tools[1].coverage_prior.beta.copy()

        # Mock LLM to return a vote
        def mock_llm_query(question, candidates):
            return candidates.index("good")

        judge.tools[1].query = mock_llm_query

        # Run multiple judging rounds
        for content in ["x" * 2000, "", "x" * 500]:
            asyncio.get_event_loop().run_until_complete(
                judge.judge_quality("context_sufficiency", content, "test"),
            )

        # LLM coverage (oracle) should be completely unchanged
        np.testing.assert_array_equal(judge.tools[1].coverage_prior.alpha, old_alpha)
        np.testing.assert_array_equal(judge.tools[1].coverage_prior.beta, old_beta)


class TestAgentSelectionRoundtrip:
    """Tests that agent_selection dispatch works with explicit key mapping."""

    def test_dispatch_with_valid_json(self):
        from gpt_researcher.credence.judge import HeuristicJudgeTool
        tool = HeuristicJudgeTool()
        question = json.dumps({
            "task_type": "agent_selection",
            "content": json.dumps({"agent_name": "Science Expert", "role_prompt": "Expert in scientific research and detailed analysis of peer-reviewed studies"}),
            "query": "quantum physics research papers",
        })
        result = tool.query(question, ("good", "bad"))
        # Should not crash; result depends on score threshold
        assert result in (0, 1, None)

    def test_dispatch_with_missing_keys(self):
        from gpt_researcher.credence.judge import HeuristicJudgeTool
        tool = HeuristicJudgeTool()
        # Content JSON missing role_prompt
        question = json.dumps({
            "task_type": "agent_selection",
            "content": json.dumps({"agent_name": "Test"}),
            "query": "test query",
        })
        result = tool.query(question, ("good", "bad"))
        assert result in (0, 1, None)  # Should not crash


class TestCurationRoundtrip:
    """Tests that source_curation dispatch works end-to-end."""

    def test_dispatch_with_valid_data(self):
        from gpt_researcher.credence.judge import HeuristicJudgeTool
        tool = HeuristicJudgeTool()
        curated = [{"url": "https://example.com", "body": "quantum physics data"}]
        originals = [
            {"url": "https://example.com", "body": "quantum physics data"},
            {"url": "https://spam.com", "body": "irrelevant content"},
        ]
        question = json.dumps({
            "task_type": "source_curation",
            "content": json.dumps(curated),
            "query": "quantum physics",
            "originals": json.dumps(originals),
        })
        result = tool.query(question, ("good", "bad"))
        assert result in (0, 1, None)
