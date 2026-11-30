"""SpaceTeknopoliVision - Benchmark Runner & Bootstrap CI Unit Tests (Phase Y2).

Validates:
1. BootstrapEvaluator empirical confidence intervals (95% CI) and standard error.
2. BootstrapEvaluator paired hypothesis testing and statistical significance.
3. MachineFingerprint hardware collection (OS, CPU, SIMD, RAM).
4. LatencyPercentiles calculation (p50, p90, p95, p99, mean, std).
5. BenchmarkRunner end-to-end breakdown and Markdown report generation.
"""

from pathlib import Path
import numpy as np
import pytest

from spaceteknopolivision.evaluation.benchmark_runner import (
    BenchmarkReport,
    BenchmarkRunner,
    LatencyPercentiles,
    MachineFingerprint,
)
from spaceteknopolivision.evaluation.confidence_intervals import (
    BootstrapEvaluator,
    ConfidenceInterval,
)


def test_bootstrap_evaluator_confidence_intervals():
    # Synthetic normal values centered at 0.85
    rng = np.random.RandomState(42)
    scores = rng.normal(loc=0.85, scale=0.04, size=100).clip(0.0, 1.0)

    ci = BootstrapEvaluator.compute_ci(scores, B=500, alpha=0.05, seed=42)
    assert isinstance(ci, ConfidenceInterval)
    assert ci.lower <= ci.mean <= ci.upper
    assert 0.80 <= ci.mean <= 0.90
    assert ci.confidence_level == 0.95
    assert ci.std_err > 0.0

    d = ci.to_dict()
    assert "lower" in d
    assert "mean" in d
    assert "upper" in d
    assert "std_err" in d


def test_bootstrap_paired_hypothesis_test():
    rng = np.random.RandomState(42)
    base_scores = rng.normal(loc=0.75, scale=0.05, size=50)

    # Identical models
    res_ident = BootstrapEvaluator.paired_hypothesis_test(base_scores, base_scores, B=300)
    assert res_ident["mean_diff"] == 0.0
    assert not res_ident["is_statistically_significant"]

    # Significantly improved candidate model (+10% gain)
    cand_scores = base_scores + rng.normal(loc=0.10, scale=0.01, size=50)
    res_sig = BootstrapEvaluator.paired_hypothesis_test(base_scores, cand_scores, B=500)
    assert res_sig["mean_diff"] > 0.08
    assert res_sig["is_statistically_significant"]
    assert res_sig["p_value"] < 0.05


def test_machine_fingerprint_collection():
    fp = MachineFingerprint.collect()
    assert fp.os != ""
    assert fp.architecture != ""
    assert fp.logical_cores >= 1
    assert fp.ram_total_gb > 0.0
    assert fp.python_version != ""
    assert fp.compiler != ""

    d = fp.to_dict()
    assert "simd_features" in d
    assert "hostname" in d


def test_latency_percentiles_calculation():
    timings = [10.0, 12.0, 15.0, 20.0, 25.0, 30.0, 50.0, 100.0]
    p = LatencyPercentiles.from_timings(timings)
    assert p.min == 10.0
    assert p.max == 100.0
    assert p.p50 <= p.p90 <= p.p95 <= p.p99
    assert p.mean > 0.0
    assert p.std > 0.0


def test_benchmark_runner_execution_and_markdown(tmp_path: Path):
    runner = BenchmarkRunner(warmup_iters=2, bootstrap_B=200)

    images = [np.ones((64, 64, 3), dtype=np.uint8) for _ in range(15)]
    scores = [0.90 + i * 0.005 for i in range(15)]

    def dummy_predict(img):
        # Mock result with to_dict method
        class MockResult:
            def to_dict(self):
                return {"boxes": []}
        return MockResult()

    report = runner.run_benchmark(
        model_id="mock_stv_detector",
        predict_fn=dummy_predict,
        sample_images=images,
        sample_scores=scores,
        benchmark_id="test_bm_01",
    )

    assert isinstance(report, BenchmarkReport)
    assert report.model_id == "mock_stv_detector"
    assert report.sample_count == 15
    assert report.fps > 0.0
    assert report.total_latency.mean > 0.0
    assert report.peak_rss_mb > 0.0
    assert "confidence_score" in report.metrics_ci

    # Markdown rendering
    md = report.to_markdown()
    assert "# Benchmark Report: `mock_stv_detector`" in md
    assert "Latency Breakdown" in md
    assert "Task Quality Metrics" in md

    # Save and reload
    out_file = tmp_path / "benchmark_report.json"
    report.save(out_file)
    assert out_file.exists()
