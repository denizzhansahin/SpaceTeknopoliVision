#!/usr/bin/env python3
"""
SpaceTeknopoliVision (STV) - Phase 2 Microbenchmark Tool.
Compares inference throughput, latency, and memory consumption with and without
Temporal State Cache (TSC) and Spatial Entity Memory.
Conforms to Planlama-21 Section 5.5, 6 (Faz 2) & 9.4.
"""

import gc
import json
import os
import resource
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

# Ensure workspace root in path
WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from spaceteknopolivision.contracts.temporal_memory import (
    Box2D,
    EntityObservation,
    FrameContext,
    Point3D,
)
from spaceteknopolivision.memory import (
    MemoryConfig,
    TemporalMemoryCoordinator,
)
from spaceteknopolivision.sdk import PipelineConfig, STVEngine, STVPipeline


def get_current_rss_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    if sys.platform == "darwin":
        return usage.ru_maxrss / (1024.0 * 1024.0)
    return usage.ru_maxrss / 1024.0


def calculate_percentiles(latencies_ms: List[float]) -> Dict[str, float]:
    ordered = sorted(latencies_ms)
    n = len(ordered)
    if n == 0:
        return {"p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "mean_ms": 0.0}

    def q(p: float) -> float:
        idx = max(0, min(n - 1, int(p * n + 0.999999) - 1))
        return ordered[idx]

    return {
        "mean_ms": round(statistics.fmean(ordered), 3),
        "median_ms": round(statistics.median(ordered), 3),
        "p50_ms": round(q(0.50), 3),
        "p95_ms": round(q(0.95), 3),
        "p99_ms": round(q(0.99), 3),
    }


def run_phase2_microbenchmark(
    num_frames: int = 150,
    warmup_frames: int = 20,
) -> Dict[str, Any]:
    print(f"[*] Starting Phase 2 Microbenchmark (Frames: {num_frames}, Warmup: {warmup_frames})...")
    engine = STVEngine()

    # 1. Benchmark Reference Mode (Memory OFF)
    print("  -> Benchmarking Reference Mode (Memory Cache OFF)...")
    cfg_off = PipelineConfig(
        tasks=["detect"],
        robotic_ai=False,
        memory_config=MemoryConfig(
            temporal_feature_cache=False,
            temporal_state_cache=False,
            spatial_entity_memory=False,
        ),
    )

    dummy_frame = np.zeros((640, 640, 3), dtype=np.uint8)
    latencies_off: List[float] = []

    with STVPipeline(engine, cfg_off) as pipeline:
        for i in range(num_frames + warmup_frames):
            t0 = time.perf_counter()
            _ = pipeline.infer(dummy_frame)
            t1 = time.perf_counter()
            if i >= warmup_frames:
                latencies_off.append((t1 - t0) * 1000.0)

    stats_off = calculate_percentiles(latencies_off)
    fps_off = round(1000.0 / stats_off["mean_ms"], 1) if stats_off["mean_ms"] > 0 else 0.0
    rss_off = round(get_current_rss_mb(), 2)

    # 2. Benchmark Phase 2 Mode (TSC + Spatial Memory ON)
    print("  -> Benchmarking Phase 2 Mode (TSC + Spatial Memory ON)...")
    cfg_on = PipelineConfig(
        tasks=["detect"],
        robotic_ai=False,
        memory_config=MemoryConfig(
            temporal_feature_cache=False,
            temporal_state_cache=True,
            spatial_entity_memory=True,
            max_memory_mb=512,
        ),
    )

    latencies_on: List[float] = []
    with STVPipeline(engine, cfg_on) as pipeline:
        for i in range(num_frames + warmup_frames):
            t0 = time.perf_counter()
            _ = pipeline.infer(dummy_frame)
            t1 = time.perf_counter()
            if i >= warmup_frames:
                latencies_on.append((t1 - t0) * 1000.0)
        final_telemetry = pipeline.memory_coordinator.telemetry_report()

    stats_on = calculate_percentiles(latencies_on)
    fps_on = round(1000.0 / stats_on["mean_ms"], 1) if stats_on["mean_ms"] > 0 else 0.0
    rss_on = round(get_current_rss_mb(), 2)

    overhead_ms = round(stats_on["mean_ms"] - stats_off["mean_ms"], 3)
    p95_delta_ms = round(stats_on["p95_ms"] - stats_off["p95_ms"], 3)

    report = {
        "benchmark_name": "STV Phase 2 Temporal & Spatial Memory Microbenchmark",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "configuration": {
            "num_frames": num_frames,
            "warmup_frames": warmup_frames,
            "resolution": [640, 640],
            "budget_mb": 512,
        },
        "reference_baseline_off": {
            "throughput_fps": fps_off,
            "latency_ms": stats_off,
            "rss_mb": rss_off,
        },
        "phase2_memory_on": {
            "throughput_fps": fps_on,
            "latency_ms": stats_on,
            "rss_mb": rss_on,
            "telemetry": final_telemetry,
        },
        "comparison": {
            "mean_overhead_ms": overhead_ms,
            "p95_delta_ms": p95_delta_ms,
            "budget_compliance": rss_on <= 512.0,
            "status": "PASSED" if rss_on <= 512.0 and abs(overhead_ms) < 2.0 else "REVIEW_REQUIRED",
        },
    }

    out_path = WORKSPACE_ROOT / "artifacts" / "verification" / "phase2_microbenchmark_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"[✓] Microbenchmark finished successfully. Output: {out_path}")
    print(f"    Baseline OFF: {fps_off} FPS, p50: {stats_off['p50_ms']} ms, p95: {stats_off['p95_ms']} ms, RSS: {rss_off} MB")
    print(f"    Phase 2  ON : {fps_on} FPS, p50: {stats_on['p50_ms']} ms, p95: {stats_on['p95_ms']} ms, RSS: {rss_on} MB")
    print(f"    Overhead    : {overhead_ms} ms (Budget <= 512 MB: {report['comparison']['budget_compliance']})")
    return report


if __name__ == "__main__":
    run_phase2_microbenchmark()
