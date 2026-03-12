"""Metrics collection for credence-router benchmark.

Tracks cost, quality, retriever accuracy, and latency across research tasks.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class TaskMetrics:
    """Metrics for a single research task."""

    query: str = ""
    total_cost: float = 0.0
    retriever_cost: float = 0.0
    llm_cost: float = 0.0
    wall_time: float = 0.0
    num_retriever_calls: int = 0
    num_llm_calls: int = 0
    num_sub_queries: int = 0
    num_sub_queries_executed: int = 0
    report_length: int = 0
    report_quality: float = 0.0  # LLM-as-judge 0-10
    retrievers_used: list[str] = field(default_factory=list)
    credence_enabled: bool = False
    credence_retriever_routing: bool = False
    credence_llm_routing: bool = False
    credence_depth_opt: bool = False


@dataclass
class BenchmarkResult:
    """Aggregated benchmark results."""

    tasks: list[TaskMetrics] = field(default_factory=list)
    config_label: str = ""
    backend: str = "openai"  # or "ollama"
    timestamp: str = ""

    @property
    def avg_cost(self) -> float:
        costs = [t.total_cost for t in self.tasks]
        return sum(costs) / len(costs) if costs else 0.0

    @property
    def avg_wall_time(self) -> float:
        times = [t.wall_time for t in self.tasks]
        return sum(times) / len(times) if times else 0.0

    @property
    def avg_quality(self) -> float:
        quals = [t.report_quality for t in self.tasks]
        return sum(quals) / len(quals) if quals else 0.0

    @property
    def total_retriever_calls(self) -> int:
        return sum(t.num_retriever_calls for t in self.tasks)

    @property
    def total_llm_calls(self) -> int:
        return sum(t.num_llm_calls for t in self.tasks)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        data = {
            "config_label": self.config_label,
            "backend": self.backend,
            "timestamp": self.timestamp,
            "summary": {
                "num_tasks": len(self.tasks),
                "avg_cost": self.avg_cost,
                "avg_wall_time": self.avg_wall_time,
                "avg_quality": self.avg_quality,
                "total_retriever_calls": self.total_retriever_calls,
                "total_llm_calls": self.total_llm_calls,
            },
            "tasks": [asdict(t) for t in self.tasks],
        }
        path.write_text(json.dumps(data, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> BenchmarkResult:
        data = json.loads(Path(path).read_text())
        tasks = [TaskMetrics(**t) for t in data.get("tasks", [])]
        return cls(
            tasks=tasks,
            config_label=data.get("config_label", ""),
            backend=data.get("backend", ""),
            timestamp=data.get("timestamp", ""),
        )


def compare_results(*results: BenchmarkResult) -> str:
    """Generate a comparison table from multiple benchmark results."""
    lines = []
    header = f"{'Config':<25} {'Avg Cost':>10} {'Avg Time':>10} {'Avg Quality':>12} {'Retriever Calls':>16} {'LLM Calls':>10}"
    lines.append(header)
    lines.append("-" * len(header))

    for r in results:
        label = r.config_label or "unknown"
        lines.append(
            f"{label:<25} ${r.avg_cost:>9.4f} {r.avg_wall_time:>9.1f}s {r.avg_quality:>11.1f} {r.total_retriever_calls:>15} {r.total_llm_calls:>10}"
        )

    if len(results) >= 2:
        baseline = results[0]
        for r in results[1:]:
            if baseline.avg_cost > 0:
                savings = (1 - r.avg_cost / baseline.avg_cost) * 100
                lines.append(f"\n{r.config_label} vs {baseline.config_label}: {savings:.1f}% cost savings")

    return "\n".join(lines)
