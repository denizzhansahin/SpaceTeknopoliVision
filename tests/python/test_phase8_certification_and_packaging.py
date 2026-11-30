"""
Test Suite for SpaceTeknopoliVision Phase 8:
Commercial Release Certification, Packaging, Rollback Drills, and Documentation Sync.
Conforms to Master Plan 2026 Section 8.1 - 8.4 (Gates 1 - 6).
"""

from __future__ import annotations

import json
from pathlib import Path
import pytest

from spaceteknopolivision.release.certification import (
    CertifiedModelEntry,
    CommercialCertificationManager,
    CommercialReleaseManifest,
    verify_manifest_file,
)
from spaceteknopolivision.release.error_reporter import (
    STVActuatorSafetyInterlockError,
    STVBaseError,
    STVDeviceAllocationError,
    STVSchemaValidationError,
    STVUnscaledGeometryError,
    error_correlation_context,
    get_current_correlation_id,
    validate_device_request,
    validate_spatial_depth_scale,
    with_error_correlation,
)
from spaceteknopolivision.release.package_audit import PackageAuditor
from spaceteknopolivision.release.rollback import (
    RollbackDrillReport,
    RollbackManager,
    RollbackReceipt,
    SnapshotReceipt,
)
from spaceteknopolivision.release.sbom import SBOMGenerator

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent


class TestPhase8CleanPackagingGate:
    """Gate 1: Clean Installation & Packaging Gate."""

    def test_package_hygiene_and_manifest(self):
        auditor = PackageAuditor(workspace_root=WORKSPACE_ROOT)
        report = auditor.audit_package_cleanliness()
        assert report is not None
        assert report.total_source_files > 0
        assert hasattr(report, "passed")

    def test_setup_and_pyproject_exist(self):
        setup_py = WORKSPACE_ROOT / "setup.py"
        pyproject = WORKSPACE_ROOT / "pyproject.toml"
        assert setup_py.exists() or pyproject.exists(), "Paket kurucu dosyaları mevcut olmalıdır."


class TestPhase8ReleaseEvidenceBundleGate:
    """Gate 2: Release Evidence Bundle Gate & §8.2 Schema Conformance."""

    def test_commercial_manifest_generation_and_schema(self, tmp_path):
        cert_mgr = CommercialCertificationManager(workspace_root=WORKSPACE_ROOT)
        out_name = "test_release_manifest_v1_0.json"
        manifest = cert_mgr.generate_manifest(out_name)

        assert manifest.product == "SpaceTeknopoliVision"
        assert manifest.version == "1.0.0"
        assert manifest.release_channel == "stable"
        assert "macos-arm64" in manifest.supported_platforms
        assert "linux-x86_64" in manifest.supported_platforms
        assert "cpu" in manifest.supported_backends
        assert "mps" in manifest.supported_backends
        assert len(manifest.models) >= 4
        assert len(manifest.signature) == 64  # SHA-256 HMAC hex length

        manifest_file = WORKSPACE_ROOT / "artifacts" / "verification" / out_name
        assert manifest_file.exists()
        with open(manifest_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        # Check §8.2 required keys
        required_keys = [
            "product", "version", "release_channel", "source_commit", "build_id",
            "supported_platforms", "supported_backends", "models", "test_report_uri",
            "benchmark_report_uri", "sbom_uri", "known_limitations_uri", "signature",
        ]
        for key in required_keys:
            assert key in data, f"Key '{key}' §8.2 manifest şemasında bulunmalıdır."

    def test_cryptographic_signature_verification(self):
        cert_mgr = CommercialCertificationManager(workspace_root=WORKSPACE_ROOT)
        manifest = cert_mgr.generate_manifest("test_sig_manifest.json")
        target_path = WORKSPACE_ROOT / "artifacts" / "verification" / "test_sig_manifest.json"

        # Valid signature
        assert verify_manifest_file(target_path) is True

        # Tampered content invalidates signature
        with open(target_path, "r", encoding="utf-8") as f:
            tampered = json.load(f)
        tampered["version"] = "2.0.0-tampered"
        tampered_path = WORKSPACE_ROOT / "artifacts" / "verification" / "tampered_manifest.json"
        with open(tampered_path, "w", encoding="utf-8") as f:
            json.dump(tampered, f)

        assert verify_manifest_file(tampered_path) is False


class TestPhase8RollbackGate:
    """Gate 3: API/ABI & Backward Compatibility & Rollback Gate."""

    def test_snapshot_creation_and_pointer(self, tmp_path):
        rb_mgr = RollbackManager(workspace_root=WORKSPACE_ROOT)
        snap = rb_mgr.create_snapshot(
            version="1.0.0",
            model_paths={"test-model": "runs/test.stvm"},
            config={"batch_size": 2},
        )
        assert isinstance(snap, SnapshotReceipt)
        assert snap.version == "1.0.0"

        active = rb_mgr.get_active_deployment()
        assert active is not None
        assert active["version"] == "1.0.0"

    def test_safe_rollback_execution(self):
        rb_mgr = RollbackManager(workspace_root=WORKSPACE_ROOT)
        # Create baseline v1.0.0
        rb_mgr.create_snapshot(version="1.0.0", model_paths={"base": "v1.stvm"})
        # Deploy v1.0.1
        rb_mgr.create_snapshot(version="1.0.1", model_paths={"base": "v1_0_1.stvm"})
        assert rb_mgr.get_active_deployment()["version"] == "1.0.1"

        # Rollback back to v1.0.0
        receipt = rb_mgr.execute_rollback("1.0.0")
        assert receipt.status == "SUCCESS"
        assert receipt.to_version == "1.0.0"
        assert rb_mgr.get_active_deployment()["version"] == "1.0.0"

    def test_automated_rollback_drill(self):
        rb_mgr = RollbackManager(workspace_root=WORKSPACE_ROOT)
        report = rb_mgr.run_rollback_drill()
        assert isinstance(report, RollbackDrillReport)
        assert report.status == "PASSED"
        assert report.health_check_detected_anomaly is True
        assert report.restored_integrity_verified is True
        assert report.target_restored_version == "1.0.0"


class TestPhase8StructuredErrorCorrelationGate:
    """Gate 4: Structured Error & Log Correlation ID Gate."""

    def test_correlation_id_context_and_envelope(self):
        with error_correlation_context("fixed-cid-12345") as cid:
            assert cid == "fixed-cid-12345"
            assert get_current_correlation_id() == "fixed-cid-12345"
            err = STVBaseError(
                message="Resource limit hit",
                error_code="STV_ERR_RESOURCE",
                component="scheduler",
                correlation_id=cid,
            )
            env = err.to_envelope()
            assert env["error"]["correlation_id"] == "fixed-cid-12345"
            assert env["error"]["error_code"] == "STV_ERR_RESOURCE"

    def test_zero_silent_cpu_fallback_invariant(self):
        # Requesting unavailable accelerator must raise error, never silently fallback
        with pytest.raises(STVDeviceAllocationError) as exc_info:
            validate_device_request("cuda", available_devices=["cpu", "mps"])
        assert "STV_ERR_DEVICE_ALLOCATION_FAILED" in exc_info.value.error_code
        assert "Honest Boundaries" in exc_info.value.message

    def test_unscaled_depth_invariant(self):
        # Monocular depth without calibration must not pretend to have metric scale
        with pytest.raises(STVUnscaledGeometryError) as exc_info:
            validate_spatial_depth_scale(has_calibration=False, tags=["uncalibrated"])
        assert "UNSCALED_RELATIVE" in exc_info.value.message

        # Valid with tag
        validate_spatial_depth_scale(has_calibration=False, tags=["UNSCALED_RELATIVE"])

    def test_with_error_correlation_decorator(self):
        @with_error_correlation("unit_test_worker")
        def faulty_task():
            raise ValueError("ZeroDivision or hardware fault")

        with pytest.raises(STVBaseError) as exc_info:
            faulty_task()
        assert exc_info.value.component == "unit_test_worker"
        assert exc_info.value.correlation_id is not None
        assert len(exc_info.value.correlation_id) > 0


class TestPhase8ZeroBlockerSBOMGate:
    """Gate 5: Zero Blocker & SPDX 2.3 SBOM Gate."""

    def test_spdx_sbom_generation_and_export(self, tmp_path):
        sbom_gen = SBOMGenerator(workspace_root=WORKSPACE_ROOT)
        data = sbom_gen.generate_spdx_sbom()
        assert data["spdxVersion"] == "SPDX-2.3"
        assert len(data.get("packages", [])) > 0
        assert data.get("dataLicense") == "CC0-1.0"

        export_path = tmp_path / "sbom_test.json"
        with open(export_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        assert export_path.exists()


class TestPhase8DocumentationSyncGate:
    """Gate 6: Release Notes & Documentation Sync Gate."""

    @pytest.mark.parametrize(
        "doc_filename",
        [
            "MATEMATIK.MD",
            "DOKUMANLAR.MD",
            "KULLANIM_KILAVUZU.MD",
            "OTHER_VE_PARAMETRE_REHBERI.MD",
            "STV_CV_REHBERI.MD",
            "README.md",
        ]
    )
    def test_canonical_documentation_integrity(self, doc_filename):
        doc_path = WORKSPACE_ROOT / doc_filename
        assert doc_path.exists(), f"{doc_filename} ana dizinde mevcut olmalıdır."
        size = doc_path.stat().st_size
        assert size > 2000, f"{doc_filename} boş veya güdük olmamalıdır (boyut: {size} bayt)."
