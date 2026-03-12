"""Benchmark harness for credence-router integration with GPT-Researcher.

Usage:
    # Baseline (no credence)
    CREDENCE_ENABLED=false python -m evals.credence_benchmark.run_benchmark --output baseline.json

    # Phase 1 only
    CREDENCE_ENABLED=true python -m evals.credence_benchmark.run_benchmark --output phase1.json

    # All phases
    CREDENCE_ENABLED=true CREDENCE_LLM_ROUTING=true CREDENCE_SEARCH_DEPTH_OPT=true \
        python -m evals.credence_benchmark.run_benchmark --output all_phases.json

    # Compare
    python -m evals.credence_benchmark.run_benchmark --compare baseline.json phase1.json all_phases.json

    # Simulated (no API keys needed)
    python -m evals.credence_benchmark.run_benchmark --simulate --output simulated.json
"""

from __future__ import annotations

import argparse
import asyncio
import os
import time
from datetime import datetime

from .metrics import BenchmarkResult, TaskMetrics, compare_results

# Research queries for benchmarking — span diverse categories
BENCHMARK_QUERIES = [
    "What are the latest advances in quantum computing in 2024?",
    "Compare the clinical efficacy of mRNA vs traditional vaccines",
    "How does Python's GIL affect multi-threaded performance?",
    "What were the major causes of the 2008 financial crisis?",
    "What are the legal implications of AI-generated art under US copyright law?",
    "How many people currently live in Tokyo metropolitan area?",
    "What is the current state of nuclear fusion research?",
    "Explain the differences between REST and GraphQL APIs",
]


async def run_single_task(query: str, simulate: bool = False) -> TaskMetrics:
    """Run a single research task and collect metrics."""
    metrics = TaskMetrics(query=query)

    if simulate:
        # Simulated mode — no API calls
        metrics.total_cost = 0.10 + (hash(query) % 10) * 0.01
        metrics.retriever_cost = metrics.total_cost * 0.3
        metrics.llm_cost = metrics.total_cost * 0.7
        metrics.wall_time = 5.0 + (hash(query) % 20)
        metrics.num_retriever_calls = 5 + (hash(query) % 10)
        metrics.num_llm_calls = 7 + (hash(query) % 10)
        metrics.num_sub_queries = 4
        metrics.num_sub_queries_executed = 4
        metrics.report_length = 2000 + (hash(query) % 3000)
        metrics.report_quality = 6.0 + (hash(query) % 4)
        metrics.credence_enabled = os.environ.get("CREDENCE_ENABLED", "false").lower() in ("true", "1")

        if metrics.credence_enabled:
            # Simulate credence savings
            metrics.num_retriever_calls = max(2, metrics.num_retriever_calls - 3)
            metrics.retriever_cost *= 0.6
            if os.environ.get("CREDENCE_LLM_ROUTING", "false").lower() in ("true", "1"):
                metrics.llm_cost *= 0.7
                metrics.credence_llm_routing = True
            if os.environ.get("CREDENCE_SEARCH_DEPTH_OPT", "false").lower() in ("true", "1"):
                metrics.num_sub_queries_executed = max(2, metrics.num_sub_queries - 1)
                metrics.wall_time *= 0.8
                metrics.credence_depth_opt = True
            metrics.total_cost = metrics.retriever_cost + metrics.llm_cost
            metrics.credence_retriever_routing = True

        return metrics

    # Real mode — requires API keys
    from gpt_researcher import GPTResearcher

    t_start = time.monotonic()

    researcher = GPTResearcher(
        query=query,
        report_type="research_report",
        verbose=False,
    )

    metrics.credence_enabled = researcher.credence_manager is not None
    if researcher.credence_manager:
        metrics.credence_retriever_routing = researcher.credence_manager.retriever_router is not None
        metrics.credence_llm_routing = researcher.credence_manager.llm_router is not None
        metrics.credence_depth_opt = researcher.credence_manager.depth_optimizer is not None

    metrics.retrievers_used = [r.__name__ for r in researcher.retrievers]

    await researcher.conduct_research()
    report = await researcher.write_report()

    metrics.wall_time = time.monotonic() - t_start
    metrics.total_cost = researcher.get_costs()
    metrics.report_length = len(report)
    # Approximate cost split (GPT-Researcher doesn't track this granularly)
    metrics.llm_cost = metrics.total_cost * 0.8
    metrics.retriever_cost = metrics.total_cost * 0.2

    return metrics


async def run_benchmark(
    queries: list[str],
    output_path: str,
    config_label: str = "",
    backend: str = "openai",
    simulate: bool = False,
) -> BenchmarkResult:
    """Run the full benchmark suite."""
    result = BenchmarkResult(
        config_label=config_label or _infer_config_label(),
        backend=backend,
        timestamp=datetime.now().isoformat(),
    )

    for i, query in enumerate(queries, 1):
        print(f"[{i}/{len(queries)}] {query[:60]}...")
        metrics = await run_single_task(query, simulate=simulate)
        result.tasks.append(metrics)
        print(f"  Cost: ${metrics.total_cost:.4f}  Time: {metrics.wall_time:.1f}s")

    result.save(output_path)
    print(f"\nResults saved to {output_path}")
    print(f"Average cost: ${result.avg_cost:.4f}")
    print(f"Average time: {result.avg_wall_time:.1f}s")

    return result


def _infer_config_label() -> str:
    """Infer a config label from environment variables."""
    parts = []
    credence = os.environ.get("CREDENCE_ENABLED", "false").lower() in ("true", "1")
    if not credence:
        return "baseline"
    parts.append("credence")
    if os.environ.get("CREDENCE_LLM_ROUTING", "false").lower() in ("true", "1"):
        parts.append("llm")
    if os.environ.get("CREDENCE_SEARCH_DEPTH_OPT", "false").lower() in ("true", "1"):
        parts.append("depth")
    return "+".join(parts) if parts else "credence"


def main():
    parser = argparse.ArgumentParser(description="Credence-router benchmark")
    parser.add_argument("--output", "-o", default="benchmark_results.json", help="Output file path")
    parser.add_argument("--backend", choices=["openai", "ollama"], default="openai")
    parser.add_argument("--simulate", action="store_true", help="Run in simulated mode (no API keys)")
    parser.add_argument("--compare", nargs="+", help="Compare result files")
    parser.add_argument("--queries", type=int, default=None, help="Number of queries to run (default: all)")
    parser.add_argument("--label", default="", help="Config label override")

    args = parser.parse_args()

    if args.compare:
        results = [BenchmarkResult.load(p) for p in args.compare]
        print(compare_results(*results))
        return

    queries = BENCHMARK_QUERIES
    if args.queries:
        queries = queries[: args.queries]

    asyncio.run(
        run_benchmark(
            queries=queries,
            output_path=args.output,
            config_label=args.label,
            backend=args.backend,
            simulate=args.simulate,
        )
    )


if __name__ == "__main__":
    main()
