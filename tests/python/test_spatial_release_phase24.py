"""Unit and integration tests for Phase 24: Spatial Release Gates and Staged Rollout.

Validates Planlama 19 SPAT-CAP-19 requirements:
- 10 official Spatial Release Gates
- Rollout governor progression and gating rules
- Cryptographic release manifest generation and tampering detection
- Robotics-ready safety invariants
- CLI subcommands integration
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from spaceteknopolivision.spatial.release import (
    GateResult,
    GateStatus,
    RolloutEligibilityReport,
    RolloutStage,
    SpatialReleaseGateEvaluator,
    SpatialReleaseGateId,
    SpatialReleaseManifest,
    SpatialReleaseManifestGenerator,
    SpatialRolloutGovernor,
)


def test_all_ten_gates_defined():
    """Verify that all 10 official gates are defined with exact identifiers."""
    expected = {
        "GATE_BUILD",
        "GATE_API",
        "GATE_NUMERICS",
        "GATE_SLAM",
        "GATE_IDENTITY",
        "GATE_MEMORY",
        "GATE_REALTIME",
        "GATE_SAFETY",
        "GATE_SECURITY",
        "GATE_DOCS",
    }
    actual = {g.value for g in SpatialReleaseGateId}
    assert actual == expected
    assert len(SpatialReleaseGateId) == 10


def test_default_evaluation_passes_all_gates():
    """Verify default nominal metrics pass all 10 release gates."""
    evaluator = SpatialReleaseGateEvaluator()
    results = evaluator.evaluate_all()

    assert len(results) == 10
    assert evaluator.all_passed()
    assert not evaluator.has_blocked()
    assert not evaluator.has_failed()

    for gid, res in results.items():
        assert res.status == GateStatus.PASSED, f"Gate {gid.value} failed: {res.message}"


def test_gate_build_failures_and_blockers():
    """Verify GATE_BUILD handles clean build, failures and coverage warnings."""
    evaluator = SpatialReleaseGateEvaluator()

    # Broken build -> BLOCKED
    evaluator.set_metric("build_clean", False)
    res = evaluator.evaluate_gate(SpatialReleaseGateId.GATE_BUILD)
    assert res.status == GateStatus.BLOCKED
    assert evaluator.has_blocked()

    # Broken tests -> FAILED
    evaluator.set_metrics({"build_clean": True, "tests_failed": 3})
    res = evaluator.evaluate_gate(SpatialReleaseGateId.GATE_BUILD)
    assert res.status == GateStatus.FAILED

    # Low coverage -> WARNING
    evaluator.set_metrics({"tests_failed": 0, "test_coverage_pct": 75.0})
    res = evaluator.evaluate_gate(SpatialReleaseGateId.GATE_BUILD)
    assert res.status == GateStatus.WARNING

    # Clean -> PASSED
    evaluator.set_metrics({"test_coverage_pct": 92.5})
    res = evaluator.evaluate_gate(SpatialReleaseGateId.GATE_BUILD)
    assert res.status == GateStatus.PASSED


def test_gate_safety_critical_invariant():
    """Verify GATE_SAFETY strictly blocks on any collision or safety violation."""
    evaluator = SpatialReleaseGateEvaluator()

    # 1 collision violation -> BLOCKED
    evaluator.set_metric("collision_buffer_violations", 1)
    res = evaluator.evaluate_gate(SpatialReleaseGateId.GATE_SAFETY)
    assert res.status == GateStatus.BLOCKED

    # Slow e-stop recovery -> WARNING
    evaluator.set_metrics({"collision_buffer_violations": 0, "safety_violations": 0, "e_stop_recovery_ms": 65.0})
    res = evaluator.evaluate_gate(SpatialReleaseGateId.GATE_SAFETY)
    assert res.status == GateStatus.WARNING

    # Nominal -> PASSED
    evaluator.set_metric("e_stop_recovery_ms", 15.0)
    res = evaluator.evaluate_gate(SpatialReleaseGateId.GATE_SAFETY)
    assert res.status == GateStatus.PASSED


def test_gate_realtime_sla():
    """Verify GATE_REALTIME enforces strict 30 FPS deadline budgets."""
    evaluator = SpatialReleaseGateEvaluator()

    # Latency 60ms -> FAILED
    evaluator.set_metric("p99_latency_ms", 60.0)
    res = evaluator.evaluate_gate(SpatialReleaseGateId.GATE_REALTIME)
    assert res.status == GateStatus.FAILED

    # Latency 40ms -> WARNING (exceeds 33.3ms)
    evaluator.set_metric("p99_latency_ms", 40.0)
    res = evaluator.evaluate_gate(SpatialReleaseGateId.GATE_REALTIME)
    assert res.status == GateStatus.WARNING

    # Latency 22ms -> PASSED
    evaluator.set_metric("p99_latency_ms", 22.0)
    res = evaluator.evaluate_gate(SpatialReleaseGateId.GATE_REALTIME)
    assert res.status == GateStatus.PASSED


def test_rollout_governor_stages():
    """Verify staged rollout governor eligibility across rollout tiers."""
    governor = SpatialRolloutGovernor()
    evaluator = SpatialReleaseGateEvaluator()
    evaluator.evaluate_all()

    # Nominal -> STABLE_RELEASE eligible
    report = governor.check_eligibility(evaluator, RolloutStage.STABLE_RELEASE)
    assert report.eligible
    assert report.robotics_ready_certified
    assert governor.recommend_stage(evaluator) == RolloutStage.STABLE_RELEASE

    # Introduce warning in non-critical gate (GATE_DOCS) -> Still STABLE_RELEASE eligible
    evaluator.set_metric("docs_missing_count", 1)
    evaluator.evaluate_gate(SpatialReleaseGateId.GATE_DOCS)
    report = governor.check_eligibility(evaluator, RolloutStage.STABLE_RELEASE)
    assert report.eligible

    # Introduce warning in SLAM gate -> Ineligible for STABLE, but eligible for BETA_CONTROLLED
    evaluator.set_metric("slam_ate_rmse", 0.075)
    evaluator.evaluate_gate(SpatialReleaseGateId.GATE_SLAM)
    stable_report = governor.check_eligibility(evaluator, RolloutStage.STABLE_RELEASE)
    beta_report = governor.check_eligibility(evaluator, RolloutStage.BETA_CONTROLLED)
    assert not stable_report.eligible
    assert beta_report.eligible
    assert governor.recommend_stage(evaluator) == RolloutStage.BETA_CONTROLLED


def test_blocked_gate_disqualifies_all_stages():
    """Verify that any BLOCKED gate disqualifies releases even from EXPERIMENTAL."""
    governor = SpatialRolloutGovernor()
    evaluator = SpatialReleaseGateEvaluator()
    evaluator.evaluate_all()

    # Security vulnerability -> BLOCKED
    evaluator.set_metric("security_cves", 1)
    evaluator.evaluate_gate(SpatialReleaseGateId.GATE_SECURITY)

    for stage in (RolloutStage.EXPERIMENTAL, RolloutStage.BETA_CONTROLLED, RolloutStage.STABLE_RELEASE):
        report = governor.check_eligibility(evaluator, stage)
        assert not report.eligible
        assert "Promotion blocked" in report.reason
        assert not report.robotics_ready_certified


def test_robotics_ready_certification_invariants():
    """Verify robotics-ready certification requires strict SAFETY and REALTIME passes."""
    governor = SpatialRolloutGovernor()
    evaluator = SpatialReleaseGateEvaluator()
    evaluator.evaluate_all()

    # Realtime warning -> Not robotics ready
    evaluator.set_metric("p99_latency_ms", 38.0)
    evaluator.evaluate_gate(SpatialReleaseGateId.GATE_REALTIME)
    report = governor.check_eligibility(evaluator, RolloutStage.BETA_CONTROLLED)
    assert not report.robotics_ready_certified

    # Restore realtime, fail safety -> Not robotics ready
    evaluator.set_metric("p99_latency_ms", 20.0)
    evaluator.set_metric("e_stop_recovery_ms", 70.0)  # WARNING on safety
    evaluator.evaluate_gate(SpatialReleaseGateId.GATE_REALTIME)
    evaluator.evaluate_gate(SpatialReleaseGateId.GATE_SAFETY)
    report = governor.check_eligibility(evaluator, RolloutStage.BETA_CONTROLLED)
    assert not report.robotics_ready_certified


def test_stage_promotion_skipping_prevented():
    """Verify that skipping stages (EXPERIMENTAL -> STABLE) is rejected."""
    governor = SpatialRolloutGovernor()
    evaluator = SpatialReleaseGateEvaluator()
    evaluator.evaluate_all()

    allowed, reason = governor.can_promote(
        RolloutStage.EXPERIMENTAL, RolloutStage.STABLE_RELEASE, evaluator
    )
    assert not allowed
    assert "Skipping intermediate stages not allowed" in reason

    # Step-by-step promotion is allowed
    allowed_step1, _ = governor.can_promote(
        RolloutStage.EXPERIMENTAL, RolloutStage.BETA_CONTROLLED, evaluator
    )
    assert allowed_step1

    allowed_step2, _ = governor.can_promote(
        RolloutStage.BETA_CONTROLLED, RolloutStage.STABLE_RELEASE, evaluator
    )
    assert allowed_step2


def test_manifest_generation_and_tamper_detection(tmp_path):
    """Verify cryptographic manifest generation, serialization, signature verification, and tampering detection."""
    generator = SpatialReleaseManifestGenerator()
    evaluator = SpatialReleaseGateEvaluator()
    evaluator.evaluate_all()

    manifest_file = tmp_path / "spatial_manifest.json"
    manifest = generator.generate_manifest(
        release_version="v1.0.0-spatial-rc1",
        rollout_stage=RolloutStage.STABLE_RELEASE,
        rollback_target_version="v0.9.0-core",
        evaluator=evaluator,
    )

    assert manifest.release_version == "v1.0.0-spatial-rc1"
    assert manifest.rollback_target_version == "v0.9.0-core"
    assert manifest.robotics_ready is True
    assert len(manifest.manifest_signature) == 64  # SHA-256 hex string

    # Save and reload
    generator.save_manifest(manifest, manifest_file)
    loaded = generator.load_manifest(manifest_file)
    assert generator.verify_manifest(loaded)

    # Tamper with version
    loaded.release_version = "v1.0.1-tampered"
    assert not generator.verify_manifest(loaded)


def test_cli_release_gates_execution(tmp_path):
    """Test CLI commands: gates, eval-gate, rollout-check, manifest."""
    python_bin = sys.executable
    cli_path = Path(__file__).resolve().parent.parent.parent / "spaceteknopolivision" / "cli.py"

    # 1. gates
    res1 = subprocess.run(
        [python_bin, str(cli_path), "session", "release", "gates"],
        capture_output=True,
        text=True,
    )
    assert res1.returncode == 0
    assert "Spatial Release Gates Evaluation" in res1.stdout
    assert "GATE_BUILD" in res1.stdout

    # 2. eval-gate
    res2 = subprocess.run(
        [python_bin, str(cli_path), "session", "release", "eval-gate", "--gate", "GATE_SAFETY"],
        capture_output=True,
        text=True,
    )
    assert res2.returncode == 0
    assert "Gate         : GATE_SAFETY" in res2.stdout
    assert "Status       : PASSED" in res2.stdout

    # 3. rollout-check
    res3 = subprocess.run(
        [python_bin, str(cli_path), "session", "release", "rollout-check", "--target-stage", "STABLE_RELEASE"],
        capture_output=True,
        text=True,
    )
    assert res3.returncode == 0
    assert "Eligibility      : ELIGIBLE" in res3.stdout

    # 4. manifest generation & verify
    manifest_out = tmp_path / "cli_test_manifest.json"
    res4 = subprocess.run(
        [
            python_bin,
            str(cli_path),
            "session",
            "release",
            "manifest",
            "--output",
            str(manifest_out),
        ],
        capture_output=True,
        text=True,
    )
    assert res4.returncode == 0
    assert manifest_out.exists()

    res5 = subprocess.run(
        [
            python_bin,
            str(cli_path),
            "session",
            "release",
            "manifest",
            "--verify",
            str(manifest_out),
        ],
        capture_output=True,
        text=True,
    )
    assert res5.returncode == 0
    assert "Manifest Verification: VALID" in res5.stdout
