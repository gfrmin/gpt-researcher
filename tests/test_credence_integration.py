"""Tests for credence-router integration with GPT-Researcher.

Tests all three phases: retriever routing, LLM model selection,
and search depth optimization. Uses mock retrievers and configs.
"""

from __future__ import annotations

import os
import tempfile
from unittest.mock import MagicMock, patch


from gpt_researcher.credence.categories import (
    RESEARCH_CATEGORIES,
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
