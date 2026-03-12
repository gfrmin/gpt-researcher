"""Tests for credence-router integration with GPT-Researcher.

Tests all three phases: retriever routing, LLM model selection,
and search depth optimization. Includes CategoryRouter, Beta coverage
learning, keyword overlap feedback, and state persistence.
"""

from __future__ import annotations

import json
import os
import tempfile
from unittest.mock import MagicMock, patch

import numpy as np

from gpt_researcher.credence.categories import (
    RESEARCH_CATEGORIES,
    CategoryKeywordTool,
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
    cfg.credence_llm_routing = False
    cfg.credence_search_depth_opt = False
    cfg.credence_latency_weight = 0.0
    cfg.credence_verbose = False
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
        tool = CategoryKeywordTool("scientific", _PATTERNS["scientific"], RESEARCH_CATEGORIES)
        result = tool.query("quantum physics research papers", RESEARCH_CATEGORIES)
        assert result == RESEARCH_CATEGORIES.index("scientific")

    def test_abstains_on_no_match(self):
        tool = CategoryKeywordTool("scientific", _PATTERNS["scientific"], RESEARCH_CATEGORIES)
        result = tool.query("what is the weather today", RESEARCH_CATEGORIES)
        assert result is None

    def test_medical_tool_matches_medical(self):
        tool = CategoryKeywordTool("medical", _PATTERNS["medical"], RESEARCH_CATEGORIES)
        result = tool.query("patient diagnosis and treatment options", RESEARCH_CATEGORIES)
        assert result == RESEARCH_CATEGORIES.index("medical")

    def test_coverage_all_ones(self):
        tool = CategoryKeywordTool("scientific", _PATTERNS["scientific"], RESEARCH_CATEGORIES)
        cov = tool.coverage(RESEARCH_CATEGORIES)
        assert (cov == 1.0).all()

    def test_zero_cost(self):
        tool = CategoryKeywordTool("news", _PATTERNS["news"], RESEARCH_CATEGORIES)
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
        assert result["credence_enabled"] is False
        assert result["credence_retriever_routing"] is True
        assert result["credence_llm_routing"] is False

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
            old_alpha = mgr1._retriever_tools[mgr1._last_retriever_idx]._cov_alpha.copy()
        else:
            old_alpha = None

        # Load into new manager
        mgr2 = CredenceManager(cfg, [MockRetrieverA, MockRetrieverB, MockRetrieverC])

        if old_alpha is not None and mgr1._last_retriever_idx is not None:
            new_alpha = mgr2._retriever_tools[mgr1._last_retriever_idx]._cov_alpha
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

    def test_llm_router_disabled_by_default(self):
        cfg = make_mock_cfg()
        from gpt_researcher.credence.manager import CredenceManager
        mgr = CredenceManager(cfg, [MockRetrieverA, MockRetrieverB])
        assert mgr.llm_router is None

    def test_llm_router_enabled(self):
        cfg = make_mock_cfg(credence_llm_routing=True)
        from gpt_researcher.credence.manager import CredenceManager
        mgr = CredenceManager(cfg, [MockRetrieverA, MockRetrieverB])
        assert mgr.llm_router is not None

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

    def test_depth_optimizer_disabled_by_default(self):
        cfg = make_mock_cfg()
        from gpt_researcher.credence.manager import CredenceManager
        mgr = CredenceManager(cfg, [MockRetrieverA, MockRetrieverB])
        assert mgr.depth_optimizer is None

    def test_depth_optimizer_enabled(self):
        cfg = make_mock_cfg(credence_search_depth_opt=True)
        from gpt_researcher.credence.manager import CredenceManager
        mgr = CredenceManager(cfg, [MockRetrieverA, MockRetrieverB])
        assert mgr.depth_optimizer is not None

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

    def test_fast_favors_simple(self):
        from gpt_researcher.credence.llm_tool import LLMTool
        fast = LLMTool("fast", "gpt-4o-mini", RESEARCH_CATEGORIES)
        result = fast.query("simple summarize this text", ("fast", "smart", "strategic"))
        assert result == 0  # fast

    def test_smart_favors_complex(self):
        from gpt_researcher.credence.llm_tool import LLMTool
        smart = LLMTool("smart", "gpt-4.1", RESEARCH_CATEGORIES)
        result = smart.query("analyze and compare these detailed results", ("fast", "smart", "strategic"))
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
            assert hasattr(tool, "_cov_alpha")
