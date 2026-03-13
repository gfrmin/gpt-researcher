#!/usr/bin/env python3
"""Benchmark: SearchDepthOptimizer vs always-search baseline.

Compares two strategies on synthetic fixture data:
1. Baseline: always process every sub-query
2. Credence: use VOI-based SearchDepthOptimizer to decide when to stop

No external API calls -- everything is synthetic.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

from gpt_researcher.credence.depth_optimizer import SearchDepthOptimizer
from gpt_researcher.credence.config import derive_routing_params

COST_PER_QUERY = 0.012
FIXTURES_PATH = Path(__file__).parent / "fixtures" / "depth_queries.json"


@dataclass
class QueryResult:
    query: str
    category: str
    total_steps: int
    steps_used: int
    final_quality: float
    cost: float
    stopped_early: bool


def load_fixtures() -> list[dict]:
    with open(FIXTURES_PATH) as f:
        return json.load(f)


def make_context(n_chars: int, query: str) -> str:
    """Generate a synthetic context string of approximately n_chars length."""
    seed = f"Research findings for: {query}. "
    filler = (
        "The analysis reveals significant patterns in the data collected "
        "across multiple sources. Further investigation confirms the initial "
        "hypothesis with supporting evidence from peer-reviewed publications. "
        "Additional context was gathered from authoritative databases and "
        "cross-referenced with domain expert commentary. "
    )
    base = seed + filler
    if n_chars <= len(base):
        return base[:n_chars]
    repeats = (n_chars // len(filler)) + 1
    return (seed + filler * repeats)[:n_chars]


def run_baseline(fixtures: list[dict]) -> list[QueryResult]:
    """Baseline strategy: always process every sub-query."""
    results = []
    for fix in fixtures:
        steps = fix["steps"]
        total = len(steps)
        final = steps[-1]
        results.append(QueryResult(
            query=fix["query"],
            category=fix["category"],
            total_steps=total,
            steps_used=total,
            final_quality=final["quality"],
            cost=total * COST_PER_QUERY,
            stopped_early=False,
        ))
    return results


def run_credence(fixtures: list[dict]) -> list[QueryResult]:
    """Credence strategy: use SearchDepthOptimizer to decide when to stop."""
    params = derive_routing_params(effort=0.5)
    results = []

    for fix in fixtures:
        steps = fix["steps"]
        total = len(steps)

        # Fresh optimizer per query to avoid cross-contamination
        optimizer = SearchDepthOptimizer(
            scoring=params["scoring"],
            cost_scale=params["cost_scale"],
            latency_weight=params["latency_weight"],
        )

        steps_used = 0
        final_quality = 0.0

        for i, step in enumerate(steps):
            # We always execute at least the first step
            steps_used = i + 1
            final_quality = step["quality"]
            context = make_context(step["context_chars"], fix["query"])

            remaining = total - steps_used
            if remaining == 0:
                break

            should_continue = optimizer.should_continue_searching(
                query=fix["query"],
                context_so_far=context,
                queries_completed=steps_used,
                queries_remaining=remaining,
            )
            if not should_continue:
                break

        results.append(QueryResult(
            query=fix["query"],
            category=fix["category"],
            total_steps=total,
            steps_used=steps_used,
            final_quality=final_quality,
            cost=steps_used * COST_PER_QUERY,
            stopped_early=steps_used < total,
        ))
    return results


def truncate(s: str, width: int) -> str:
    return s if len(s) <= width else s[: width - 3] + "..."


def print_results(baseline: list[QueryResult], credence: list[QueryResult]) -> None:
    n = len(baseline)

    # Per-query detail table
    print("\n## Per-Query Detail\n")
    hdr = (
        f"{'Query':<55} | {'Cat':<11} | {'Steps':>5} | "
        f"{'Base Q':>6} | {'Cred Q':>6} | {'Base $':>7} | {'Cred $':>7} | {'Early?'}"
    )
    print(hdr)
    print("-" * len(hdr))

    for b, c in zip(baseline, credence):
        label = truncate(b.query, 55)
        print(
            f"{label:<55} | {b.category:<11} | "
            f"{b.total_steps:>2}/{c.steps_used:<2} | "
            f"{b.final_quality:>6.3f} | {c.final_quality:>6.3f} | "
            f"${b.cost:>6.3f} | ${c.cost:>6.3f} | "
            f"{'yes' if c.stopped_early else 'no'}"
        )

    # Summary table
    avg_base_q = sum(r.steps_used for r in baseline) / n
    avg_cred_q = sum(r.steps_used for r in credence) / n
    avg_base_qual = sum(r.final_quality for r in baseline) / n
    avg_cred_qual = sum(r.final_quality for r in credence) / n
    total_base_cost = sum(r.cost for r in baseline)
    total_cred_cost = sum(r.cost for r in credence)
    savings_per_run = (total_base_cost - total_cred_cost) / n
    savings_pct = (1.0 - total_cred_cost / total_base_cost) * 100 if total_base_cost > 0 else 0.0
    quality_delta = avg_cred_qual - avg_base_qual
    early_stopped = sum(1 for r in credence if r.stopped_early)

    print("\n## Summary\n")
    print(
        f"{'Strategy':<12} | {'Avg Queries':>11} | {'Avg Quality':>11} | "
        f"{'Cost/Query':>10} | {'Total Cost':>10} | {'Savings/Run':>11}"
    )
    print(
        f"{'-'*12}-|-{'-'*11}-|-{'-'*11}-|-"
        f"{'-'*10}-|-{'-'*10}-|-{'-'*11}"
    )
    print(
        f"{'Baseline':<12} | {avg_base_q:>11.1f} | {avg_base_qual:>11.3f} | "
        f"{'$'+f'{COST_PER_QUERY:.3f}':>10} | {'$'+f'{total_base_cost:.3f}':>10} | "
        f"{'$0.000':>11}"
    )
    print(
        f"{'Credence':<12} | {avg_cred_q:>11.1f} | {avg_cred_qual:>11.3f} | "
        f"{'$'+f'{COST_PER_QUERY:.3f}':>10} | {'$'+f'{total_cred_cost:.3f}':>10} | "
        f"{'$'+f'{savings_per_run:.3f}':>11}"
    )

    # Efficiency: quality per dollar
    base_efficiency = avg_base_qual / (total_base_cost / n) if total_base_cost > 0 else 0
    cred_efficiency = avg_cred_qual / (total_cred_cost / n) if total_cred_cost > 0 else 0

    print(f"\nQueries that stopped early: {early_stopped}/{n}")
    print(f"Cost savings: {savings_pct:.1f}%")
    print(f"Quality delta (credence - baseline): {quality_delta:+.4f}")
    print(f"Efficiency (quality/$): baseline={base_efficiency:.1f}, credence={cred_efficiency:.1f}")
    if cred_efficiency > base_efficiency:
        print(f"Credence is {cred_efficiency/base_efficiency:.2f}x more cost-efficient")


def main() -> int:
    fixtures = load_fixtures()
    print(f"Loaded {len(fixtures)} fixture queries from {FIXTURES_PATH.name}")

    baseline = run_baseline(fixtures)
    credence = run_credence(fixtures)
    print_results(baseline, credence)
    return 0


if __name__ == "__main__":
    sys.exit(main())
