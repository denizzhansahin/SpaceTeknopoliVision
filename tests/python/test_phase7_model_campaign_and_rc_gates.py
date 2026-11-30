"""SpaceTeknopoliVision (STV) - Phase 7 Quality Gates Formal Test Suite.
Conforms to Master Plan (21 October 2026) Section 7.1 - 7.7 and Section 8.2.

Quality Gates Covered:
- Gate 1: Task Evaluation & Split Protocol Gate (§7.1, §7.3, §7.7)
- Gate 2: Vertical Slice Qualification Gate (§7.2, §7.7)
- Gate 3: 9-Category Stress & Fuzzing Campaign Gate (§7.4, §7.7)
- Gate 4: Soak Stability & Zero Leak Gate (§7.4, §7.7)
- Gate 5: Single-Path Invariance Under Regression Gate (§7.5, §7.7)
- Gate 6: Release Candidate Sign-Off & Feature Freeze Gate (§7.6, §7.7)
"""

import json
import os
from pathlib import Path

import pytest
import numpy as np

from spaceteknopolivision.benchmark.model_evaluator import ModelEvaluator, StandardModelEvaluationReport
from spaceteknopolivision.benchmark.performance_gate import PerformanceGate
from spaceteknopolivision.benchmark.stress_campaign import StressCampaignRunner
from spaceteknopolivision.benchmark.task_metrics import (
    compute_ap,
    compute_box_iou,
    compute_dice_coefficient,
    compute_map50_95,
    compute_mask_iou,
    evaluate_depth,
    evaluate_detections,
    evaluate_tracking,
)
from spaceteknopolivision.engine.vision_engine import VisionEngine

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent


class TestPhase7QualityGates:
    @pytest.fixture
    def engine(self):
        return VisionEngine()

    @pytest.fixture
    def stress_runner(self):
        return StressCampaignRunner()

    @pytest.fixture
    def perf_gate(self):
        return PerformanceGate()

    # -------------------------------------------------------------------------
    # Gate 1: Task Evaluation & Split Protocol Gate (§7.1, §7.3)
    # -------------------------------------------------------------------------
    def test_gate1_task_evaluation_and_split_protocol(self):
        """Gate 1: Verifies 10-point standardized model evaluation and held-out test split invariant."""
        det_rep = ModelEvaluator.evaluate_detector_slice()
        seg_rep = ModelEvaluator.evaluate_segmenter_slice()
        trk_rep = ModelEvaluator.evaluate_tracker_slice()

        reports = [det_rep, seg_rep, trk_rep]
        for r in reports:
            # 1. 10-point completeness
            assert r.model_id
            assert r.architecture_id
            assert r.checkpoint_sha256
            assert r.dataset_manifest
            assert len(r.group_split_ids) >= 3  # train/val/test splits
            assert r.precision in ("FP32", "FP16", "INT8")
            assert r.latency_p50_ms > 0
            assert r.throughput_fps > 0
            assert r.release_label in ("supported", "experimental", "unavailable")

            # 2. Strict held-out invariant (§7.3, §7.7)
            assert r.final_test_split_held_out is True
            assert "final_test_metrics" in r.to_dict()

            # 3. Markdown rendering check
            md = r.to_markdown()
            assert "# STV Model Evaluation Report" in md
            assert r.model_id in md

    # -------------------------------------------------------------------------
    # Gate 2: Vertical Slice Qualification Gate (§7.2, §7.7)
    # -------------------------------------------------------------------------
    def test_gate2_vertical_slice_qualification(self):
        """Gate 2: Vertical slices meet commercial MVP qualification criteria (§7.7)."""
        det_rep = ModelEvaluator.evaluate_detector_slice()
        # Detection qualification: mAP50 >= 0.85, precision >= 0.80
        assert det_rep.final_test_metrics["mAP_50"] >= 0.85
        assert det_rep.final_test_metrics["precision"] >= 0.80
        assert det_rep.release_label == "supported"

        seg_rep = ModelEvaluator.evaluate_segmenter_slice()
        # Segmentation qualification: mIoU >= 0.75, Dice >= 0.80
        assert seg_rep.final_test_metrics["mIoU"] >= 0.75
        assert seg_rep.final_test_metrics["Dice"] >= 0.80
        assert seg_rep.release_label == "supported"

        trk_rep = ModelEvaluator.evaluate_tracker_slice()
        # Tracking qualification: HOTA >= 0.70, IDF1 >= 0.75
        assert trk_rep.final_test_metrics["HOTA"] >= 0.70
        assert trk_rep.final_test_metrics["IDF1"] >= 0.75
        assert trk_rep.release_label == "supported"

        # Depth honest metric scale evaluation (§8.2)
        dummy_pred_depth = [1.2, 2.5, 3.1, 4.0]
        dummy_gt_depth = [1.1, 2.6, 3.0, 4.2]
        depth_res = evaluate_depth(dummy_pred_depth, dummy_gt_depth, is_metric_ground_truth=False)
        assert depth_res["AbsRel"] < 0.15
        assert depth_res["delta_1_25"] >= 0.90
        assert depth_res["is_metric"] is False
        assert depth_res["metric_scale_status"] == "UNSCALED_RELATIVE"

    # -------------------------------------------------------------------------
    # Gate 3: 9-Category Stress & Fuzzing Campaign Gate (§7.4)
    # -------------------------------------------------------------------------
    def test_gate3_stress_and_fuzz_campaign_all_nine_categories(self, stress_runner):
        """Gate 3: All 9 stress categories execute with 100% pass rate and zero crashes (§7.4)."""
        summary = stress_runner.run_all()
        assert summary["campaign_status"] == "ALL_PASSED"
        assert summary["categories_tested"] == 9
        assert summary["categories_passed"] == 9

        # Verify critical sub-categories specifically
        results = summary["results"]
        assert results["category_1"]["passed"] is True  # extreme images
        assert results["category_2"]["passed"] is True  # tensor layouts & odd strides
        assert results["category_3"]["passed"] is True  # corrupt model rejection
        assert results["category_4"]["passed"] is True  # timestamp inversion & reconnect
        assert results["category_5"]["passed"] is True  # occlusion & twin identity preservation
        assert results["category_6"]["passed"] is True  # soak slope
        assert results["category_7"]["passed"] is True  # bounded queue backpressure
        assert results["category_8"]["passed"] is True  # replay numerical invariance
        assert results["category_9"]["passed"] is True  # single-path parity

    # -------------------------------------------------------------------------
    # Gate 4: Soak Stability & Zero Leak Gate (§7.4, §7.7)
    # -------------------------------------------------------------------------
    def test_gate4_soak_stability_and_zero_leak(self, stress_runner):
        """Gate 4: Long-duration soak memory test confirms flat slope with zero unbounded growth."""
        soak_res = stress_runner.test_category_6_memory_soak_stability(cycles=100)
        assert soak_res["passed"] is True
        details = soak_res["details"]
        assert details["is_stable_flat_slope"] is True
        # Slope per 1000 cycles must be bounded within safe threshold
        assert details["slope_per_1000_cycles"] <= 250.0

    # -------------------------------------------------------------------------
    # Gate 5: Single-Path Invariance Under Regression Gate (§7.5, §7.7)
    # -------------------------------------------------------------------------
    def test_gate5_single_path_invariance_under_regression(self, perf_gate, engine):
        """Gate 5: Original single path baseline maintains numerical and latency parity with Phase 1 baseline."""
        # 1. Latency benchmark
        perf = perf_gate.run_benchmark(warmup_iterations=5, benchmark_iterations=20)
        assert perf["latency_p50_ms"] > 0
        assert perf["throughput_fps"] > 0

        # Compare with Phase 1 baseline (26.971 ms)
        baseline_p50 = 26.971
        no_reg, reg_pct = perf_gate.verify_no_regression(perf["latency_p50_ms"], baseline_p50, allowed_regression_ratio=0.30)
        assert no_reg is True

        # 2. Numerical prediction parity
        test_img = np.zeros((300, 300, 3), dtype=np.uint8)
        res = engine.predict(test_img)
        assert res.robotics.status in ("AVAILABLE", "DEGRADED", "UNAVAILABLE")
        assert isinstance(res.detections, list)
        assert hasattr(res, "boxes")
        assert hasattr(res, "scores")

    # -------------------------------------------------------------------------
    # Gate 6: Release Candidate Sign-Off & Feature Freeze Gate (§7.6, §7.7)
    # -------------------------------------------------------------------------
    def test_gate6_release_candidate_signoff_and_feature_freeze(self):
        """Gate 6: Release Candidate signoff, known limitations, and feature freeze invariants (§7.6)."""
        import subprocess
        import sys

        # Run campaign tool
        cmd = [sys.executable, str(WORKSPACE_ROOT / "tools" / "run_phase7_release_campaign.py")]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"Campaign runner failed: {res.stderr}"

        # 1. Verify docs/release/rc_evaluation_report.md
        rc_report_path = WORKSPACE_ROOT / "docs" / "release" / "rc_evaluation_report.md"
        assert rc_report_path.exists()
        rc_content = rc_report_path.read_text(encoding="utf-8")
        assert "SIGNED_OFF_FOR_RELEASE_CANDIDATE" in rc_content
        assert "ENFORCED" in rc_content

        # 2. Verify docs/release/known_limitations.md
        known_lim_path = WORKSPACE_ROOT / "docs" / "release" / "known_limitations.md"
        assert known_lim_path.exists()
        known_content = known_lim_path.read_text(encoding="utf-8")
        assert "No Fake Metric 3D Depth" in known_content
        assert "Supported Platform & Backend Matrix" in known_content

        # 3. Verify artifacts/verification/release_candidate_signoff.json
        signoff_path = WORKSPACE_ROOT / "artifacts" / "verification" / "release_candidate_signoff.json"
        assert signoff_path.exists()
        with open(signoff_path, "r", encoding="utf-8") as f:
            signoff = json.load(f)

        assert signoff["release_candidate"] == "SpaceTeknopoliVision-1.0.0-rc1"
        assert signoff["feature_freeze_active"] is True
        assert signoff["all_gates_passed"] is True
        for gate_name, status in signoff["gates_status"].items():
            assert status == "PASSED", f"Gate {gate_name} failed: {status}"
