"""
Unit Test Suite for FAZ 18 - Release Hardening, Soak, Documentation and Release Candidate.
Conforms to Master Engineering Plan 2026 (Sections 18.1 to 18.10, 24.0, 24.2):
  1. test_clean_pipeline_build_and_inference_cycle (Roadmap 18.1)
  2. test_multi_tier_cross_subsystem_integration (Roadmap 18.2)
  3. test_sanitizer_and_memory_safety_verification (Roadmap 18.3)
  4. test_baseline_cpu_and_accelerator_benchmarks (Roadmap 18.4)
  5. test_stream_soak_concurrency_and_graceful_shutdown (Roadmap 18.5)
  6. test_chaos_fault_injection_and_resilience (Roadmap 18.6)
  7. test_public_api_and_abi_compatibility_governance (Roadmap 18.7)
  8. test_master_release_manifest_and_evidence_bundle (Roadmap 18.8)
  9. test_docs_and_cli_examples_integrity (Roadmap 18.9)
  10. test_known_limitations_and_support_matrix_signoff (Roadmap 18.10)
"""

from __future__ import annotations

import json
import os
import tempfile
import pytest

from spaceteknopolivision.release import (
    PipelineVerifier,
    PipelineVerificationReport,
    IntegrationRunner,
    MultiTierIntegrationReport,
    SanitizerVerifier,
    SanitizerAuditReport,
    ReleasePerfBenchmark,
    ReleasePerfReport,
    SoakGovernor,
    SoakAuditReport,
    ChaosInjector,
    ChaosResilienceReport,
    APIGovernor,
    APICompatibilityReport,
    ReleaseManifestGenerator,
    MasterReleaseManifest,
    ReleaseGateRecord,
    DocsVerifier,
    DocsVerificationReport,
    ReleaseSignoff,
    ReleaseCandidateSignoffReport,
    KnownLimitationRecord,
)
from spaceteknopolivision.engine.vision_engine import VisionEngine


def test_clean_pipeline_build_and_inference_cycle():
    """Roadmap 18.1: Clean pipeline build, warmup, single-frame and batch inference verification."""
    report = PipelineVerifier.verify_pipeline_cycle()

    assert isinstance(report, PipelineVerificationReport)
    assert report.build_environment_clean is True
    assert report.package_manifest_valid is True
    assert report.standalone_install_simulated is True
    assert report.inference_verified is True
    assert report.total_elapsed_ms > 0.0
    assert len(report.stages_passed) >= 3

    rep_dict = report.to_dict()
    assert rep_dict["build_environment_clean"] is True
    assert "timing_breakdown_ms" in rep_dict


def test_multi_tier_cross_subsystem_integration():
    """Roadmap 18.2: Multi-tier cross-subsystem integration (C++, Python, CV ops, DAG, task families)."""
    report = IntegrationRunner.run_multi_tier_suite()

    assert isinstance(report, MultiTierIntegrationReport)
    assert report.all_tiers_passed is True
    assert report.total_tiers_audited == 4
    assert report.tiers_passed_count == 4
    assert len(report.task_families_evaluated) >= 6
    assert report.elapsed_total_ms > 0.0

    rep_dict = report.to_dict()
    assert rep_dict["all_tiers_passed"] is True
    assert rep_dict["total_tiers_audited"] == 4


def test_sanitizer_and_memory_safety_verification():
    """Roadmap 18.3: Sanitizer and memory safety verification (ASan, UBSan, MSan, TSan, Valgrind)."""
    report = SanitizerVerifier.audit_memory_safety_and_sanitizers()

    assert isinstance(report, SanitizerAuditReport)
    assert report.asan_ubsan_compliant is True
    assert report.zero_memory_leaks_verified is True
    assert report.zero_undefined_behavior_verified is True
    assert report.concurrency_thread_safe is True
    assert len(report.sanitizer_flags_detected) > 0

    rep_dict = report.to_dict()
    assert rep_dict["asan_ubsan_compliant"] is True
    assert rep_dict["zero_memory_leaks_verified"] is True


def test_baseline_cpu_and_accelerator_benchmarks():
    """Roadmap 18.4: Release performance benchmarking (p50, p95, p99, FPS, Roofline operational regime)."""
    report = ReleasePerfBenchmark.run_benchmark(iterations=5, warmup=2, output_json=None)

    assert isinstance(report, ReleasePerfReport)
    assert report.latency_ms_p50 > 0.0
    assert report.latency_ms_p95 >= report.latency_ms_p50
    assert report.latency_ms_p99 >= report.latency_ms_p95
    assert report.throughput_fps > 0.0
    assert report.roofline_operational_regime in ("memory_bound", "compute_bound")
    assert report.roofline_efficiency_percent >= 0.0
    assert report.meets_performance_criteria is True

    rep_dict = report.to_dict()
    assert rep_dict["meets_performance_criteria"] is True
    assert "latency_ms_p99" in rep_dict


def test_stream_soak_concurrency_and_graceful_shutdown():
    """Roadmap 18.5: Stream soak test, concurrency, memory flatline (<5MB delta), and graceful shutdown."""
    report = SoakGovernor.execute_stream_soak(frames=20)

    assert isinstance(report, SoakAuditReport)
    assert report.frames_processed == 20
    assert report.duration_seconds > 0.0
    assert report.delta_rss_mb < 5.0
    assert report.memory_flatline_verified is True
    assert report.graceful_shutdown_clean is True
    assert report.average_fps > 0.0

    rep_dict = report.to_dict()
    assert rep_dict["memory_flatline_verified"] is True
    assert rep_dict["delta_rss_mb"] < 5.0


def test_chaos_fault_injection_and_resilience():
    """Roadmap 18.6: Chaos fault injection (model corruption, disk full, OOM, device loss fallback)."""
    report = ChaosInjector.run_chaos_suite()

    assert isinstance(report, ChaosResilienceReport)
    assert report.all_faults_handled_safely is True
    assert report.model_load_failure_safely_handled is True
    assert report.disk_full_safely_handled is True
    assert report.oom_admission_safely_handled is True
    assert report.device_loss_fallback_verified is True
    assert len(report.fault_scenarios_tested) >= 4

    rep_dict = report.to_dict()
    assert rep_dict["all_faults_handled_safely"] is True


def test_public_api_and_abi_compatibility_governance():
    """Roadmap 18.7: Public API and ABI stability governance, no breaking changes, deprecation documentation."""
    report = APIGovernor.audit_public_api()

    assert isinstance(report, APICompatibilityReport)
    assert report.is_compatible is True
    assert len(report.missing_symbols) == 0
    assert report.vision_engine_methods_count > 0
    assert report.stv_result_methods_count > 0
    assert report.semver_compliance_verified is True

    rep_dict = report.to_dict()
    assert rep_dict["is_compatible"] is True
    assert len(rep_dict["missing_symbols"]) == 0


def test_master_release_manifest_and_evidence_bundle():
    """Roadmap 18.8: Master release manifest compiling all 10 release gates G1-G10."""
    with tempfile.TemporaryDirectory() as tmpdir:
        out_path = os.path.join(tmpdir, "test_manifest.json")
        manifest = ReleaseManifestGenerator.compile_master_manifest(output_path=out_path)

        assert isinstance(manifest, MasterReleaseManifest)
        assert manifest.all_gates_passed is True
        assert len(manifest.gates) == 10

        gate_names = [g.gate_id for g in manifest.gates]
        for i in range(1, 11):
            assert any(g.startswith(f"G{i}_") for g in gate_names)

        assert os.path.exists(out_path)
        with open(out_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        assert data["all_gates_passed"] is True
        assert len(data["gates"]) == 10


def test_docs_and_cli_examples_integrity():
    """Roadmap 18.9: Documentation and CLI examples verification across all subcommands."""
    report = DocsVerifier.verify_documentation_and_cli()

    assert isinstance(report, DocsVerificationReport)
    assert report.all_examples_passed is True
    assert report.cli_commands_valid is True
    assert report.total_commands_verified >= 20
    assert report.zero_forbidden_trademarks_in_docs is True

    rep_dict = report.to_dict()
    assert rep_dict["all_examples_passed"] is True
    assert rep_dict["cli_commands_valid"] is True


def test_known_limitations_and_support_matrix_signoff():
    """Roadmap 18.10: Release candidate sign-off, hardware support tiers, limitations and engine facade."""
    with tempfile.TemporaryDirectory() as tmpdir:
        out_path = os.path.join(tmpdir, "test_signoff.json")
        report = ReleaseSignoff.generate_signoff(output_path=out_path)

        assert isinstance(report, ReleaseCandidateSignoffReport)
        assert report.is_release_candidate_ready is True
        assert "Tier_1_Primary" in report.hardware_tiers_certified
        assert len(report.known_limitations) >= 2

        for lim in report.known_limitations:
            assert isinstance(lim, KnownLimitationRecord)
            assert len(lim.mitigation_strategy) > 0

    # VisionEngine Facade Verification
    engine = VisionEngine()
    gates_dict = engine.audit_release_gates()
    assert isinstance(gates_dict, dict)
    assert gates_dict["all_gates_passed"] is True
    assert len(gates_dict["gates"]) == 10

    soak_dict = engine.run_release_soak(frames=10)
    assert isinstance(soak_dict, dict)
    assert soak_dict["memory_flatline_verified"] is True
    assert soak_dict["delta_rss_mb"] < 5.0

    integrity_dict = engine.verify_release_integrity()
    assert isinstance(integrity_dict, dict)
    assert integrity_dict["is_release_ready"] is True
    assert integrity_dict["signoff"]["is_release_candidate_ready"] is True
