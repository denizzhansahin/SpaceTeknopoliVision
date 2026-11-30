"""Strictly Separated Fusion Experiments and Baseline Ablation Evaluator.

Enforces Roadmap Section 1938 Acceptance Gate:
"Kabul: new branch improves at least one predeclared metric on a disjoint validation set
without violating latency/memory gate; otherwise feature remains experimental or is removed."
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class FusionExperimentConfig:
    """Toggles and budget constraints for experimental CV/Deep fusion research."""
    enable_cv_adapter: bool = False
    enable_geometry_conditioning: bool = False
    enable_soft_morphology: bool = False
    enable_auxiliary_edge: bool = False

    # Acceptance gate thresholds (§1938)
    primary_metric: str = "map_50"
    min_metric_improvement: float = 0.005  # At least +0.5% improvement required
    max_latency_overhead_ms: float = 3.0    # At most +3.0 ms latency overhead allowed
    max_memory_overhead_mb: float = 64.0    # At most +64 MB memory overhead allowed


@dataclass
class FusionExperimentResult:
    """Detailed evaluation result comparing baseline vs fused model on disjoint validation set."""
    experiment_name: str
    config: FusionExperimentConfig
    baseline_metrics: Dict[str, float]
    fused_metrics: Dict[str, float]
    metric_delta: float
    baseline_latency_ms: float
    fused_latency_ms: float
    latency_delta_ms: float
    baseline_memory_mb: float
    fused_memory_mb: float
    memory_delta_mb: float
    passed_acceptance_gate: bool
    verdict: str  # "ACCEPTED", "REJECTED_NO_IMPROVEMENT", "REJECTED_LATENCY_VIOLATION", "REJECTED_MEMORY_VIOLATION"
    reasons: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "experiment_name": self.experiment_name,
            "metric_delta": round(self.metric_delta, 4),
            "latency_delta_ms": round(self.latency_delta_ms, 3),
            "memory_delta_mb": round(self.memory_delta_mb, 2),
            "passed_acceptance_gate": self.passed_acceptance_gate,
            "verdict": self.verdict,
            "reasons": self.reasons,
            "baseline_metrics": {k: round(v, 4) for k, v in self.baseline_metrics.items()},
            "fused_metrics": {k: round(v, 4) for k, v in self.fused_metrics.items()},
        }


class FusionAblationEvaluator:
    """Evaluates experimental fusion models against baseline on a disjoint validation set."""

    def __init__(self, config: Optional[FusionExperimentConfig] = None):
        self.config = config or FusionExperimentConfig()

    def evaluate(
        self,
        experiment_name: str,
        baseline_metrics: Dict[str, float],
        fused_metrics: Dict[str, float],
        baseline_latency_ms: float,
        fused_latency_ms: float,
        baseline_memory_mb: float,
        fused_memory_mb: float,
    ) -> FusionExperimentResult:
        """Evaluate whether new experimental branch satisfies the Roadmap §1938 acceptance gate."""
        metric_key = self.config.primary_metric
        base_val = baseline_metrics.get(metric_key, 0.0)
        fused_val = fused_metrics.get(metric_key, 0.0)
        delta_metric = fused_val - base_val

        delta_latency = fused_latency_ms - baseline_latency_ms
        delta_memory = fused_memory_mb - baseline_memory_mb

        reasons: List[str] = []
        verdict = "ACCEPTED"
        passed = True

        # 1. Metric improvement requirement
        if delta_metric < self.config.min_metric_improvement:
            passed = False
            verdict = "REJECTED_NO_IMPROVEMENT"
            reasons.append(
                f"Failed metric improvement threshold: delta_{metric_key} = {delta_metric:+.4f} "
                f"< required {self.config.min_metric_improvement:+.4f}."
            )

        # 2. Latency budget check
        if delta_latency > self.config.max_latency_overhead_ms:
            passed = False
            verdict = "REJECTED_LATENCY_VIOLATION"
            reasons.append(
                f"Latency overhead violation: delta_latency = {delta_latency:+.2f} ms "
                f"> budget {self.config.max_latency_overhead_ms:+.2f} ms."
            )

        # 3. Memory budget check
        if delta_memory > self.config.max_memory_overhead_mb:
            passed = False
            verdict = "REJECTED_MEMORY_VIOLATION"
            reasons.append(
                f"Memory overhead violation: delta_memory = {delta_memory:+.2f} MB "
                f"> budget {self.config.max_memory_overhead_mb:+.2f} MB."
            )

        return FusionExperimentResult(
            experiment_name=experiment_name,
            config=self.config,
            baseline_metrics=baseline_metrics,
            fused_metrics=fused_metrics,
            metric_delta=delta_metric,
            baseline_latency_ms=baseline_latency_ms,
            fused_latency_ms=fused_latency_ms,
            latency_delta_ms=delta_latency,
            baseline_memory_mb=baseline_memory_mb,
            fused_memory_mb=fused_memory_mb,
            memory_delta_mb=delta_memory,
            passed_acceptance_gate=passed,
            verdict=verdict,
            reasons=reasons,
        )
