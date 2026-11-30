"""
tests/python/test_master_production_release.py
Unit and integration tests for Plan 18 Faz Y12 — Master Production Release & Capability Claims.

Verifies:
1. 36/36 Plan 18 capabilities are 100% in RELEASED state with verified evidence.
2. 0 forbidden trademarks across the codebase.
3. Plan 18 Rule 7 compliance: Zero unsubstantiated marketing buzzwords.
4. Metric coverage across all 12 task families.
5. Deployment quality gates operational validation.
6. ModelProvenanceCard and SignedModelManifest end-to-end integration.
7. SPDX 2.3 SBOM and release manifest schema integrity.
8. Clean package distribution audit.
9. Canonical documentation synchronization.
10. Official capability claims sign-off generation.
"""

import json
import tempfile
from pathlib import Path
import pytest

from spaceteknopolivision.release.capability_claims import (
    CapabilityClaimsAuditor,
    CapabilityAuditReport,
)
from spaceteknopolivision.release.sbom import (
    SBOMGenerator,
    PROHIBITED_VISION_TRADEMARKS,
)
from spaceteknopolivision.release.provenance import (
    DatasetProvenance,
    ModelProvenanceCard,
)
from spaceteknopolivision.release.package_audit import PackageAuditor
from spaceteknopolivision.security.model_signer import (
    ModelSigner,
    ModelVerifier,
    SignedModelManifest,
    ModelTamperError,
)

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent
ARTIFACTS_DIR = WORKSPACE_ROOT / "artifacts" / "verification"
DOCS_DIR = WORKSPACE_ROOT / "docs"


def test_all_36_capabilities_released_and_verified():
    """Verify that all 36 capabilities are in RELEASED status with zero unverified claims."""
    auditor = CapabilityClaimsAuditor(WORKSPACE_ROOT)
    report = auditor.audit_all_capabilities()

    assert report.total_capabilities == 36, f"Expected 36 capabilities, got {report.total_capabilities}"
    assert report.released_count == 36, f"Expected 36 RELEASED capabilities, got {report.released_count}"
    assert report.specified_count == 0, f"Expected 0 SPECIFIED capabilities, got {report.specified_count}"
    assert report.proposed_count == 0, f"Expected 0 PROPOSED capabilities, got {report.proposed_count}"
    assert report.is_100_percent_released is True
    assert len(report.missing_evidence_files) == 0, f"Missing evidence: {report.missing_evidence_files}"


def test_zero_forbidden_trademarks_across_all_repo():
    """Verify strictly zero forbidden computer vision library trademarks across repository."""
    generator = SBOMGenerator(WORKSPACE_ROOT)
    violations = generator.scan_for_forbidden_trademarks()
    assert len(violations) == 0, f"Found {len(violations)} prohibited trademarks: {violations}"


def test_rule7_unsubstantiated_claims_guard():
    """Verify Plan 18 Rule 7: Zero bare marketing hype claims without benchmark context."""
    auditor = CapabilityClaimsAuditor(WORKSPACE_ROOT)
    flagged = auditor.scan_for_unsubstantiated_claims()
    assert len(flagged) == 0, f"Found unsubstantiated claims: {flagged}"


def test_task_families_metric_coverage():
    """Verify metric functions exist and are callable for all 12 task families."""
    auditor = CapabilityClaimsAuditor(WORKSPACE_ROOT)
    status = auditor.verify_task_metrics_coverage()

    assert len(status) == 12, f"Expected 12 task families, got {len(status)}"
    for family, is_covered in status.items():
        assert is_covered is True, f"Task family '{family}' lacks metric function!"


def test_deployment_quality_gates_operational():
    """Verify deployment quality gates (Quantization, Canary, Rollback, Signature)."""
    auditor = CapabilityClaimsAuditor(WORKSPACE_ROOT)
    assert auditor.verify_deployment_quality_gates() is True


def test_model_provenance_card_and_signature_link():
    """Verify NIST AI RMF compliant Model Card and cryptographic HMAC-SHA256 signing."""
    dataset = DatasetProvenance(
        dataset_name="stv_universal_vision_v1",
        dataset_version="1.0.0",
        data_source_origin="Synthetic & Validated Clean Source",
        license_or_consent="STV-PRAL",
        sha256_checksum="a" * 64,
        num_samples=1000,
        domains=["aerospace", "industrial", "robotics"],
    )

    card = ModelProvenanceCard(
        model_id="stv_net_universal_v1",
        architecture_name="STVNet-AnisoCSP",
        revision="r1.0",
        creation_date_utc="2026-10-18T16:00:00Z",
        author="Denizhan Sahin",
        intended_use="Low-power edge real-time computer vision",
        out_of_scope_use="Unsupported non-standard color spaces",
        training_dataset=dataset,
        validation_metrics={"mAP_50": 0.885, "fps": 125.0},
        calibration_metrics={"ECE": 0.021, "Brier": 0.035},
    )

    d = card.to_dict()
    assert d["model_id"] == "stv_net_universal_v1"
    assert d["compliance"] == "NIST AI Risk Management Framework (NIST AI RMF 1.0)"
    assert d["training_dataset"]["name"] == "stv_universal_vision_v1"

    # Signature verification link using temporary model weights file
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_model = Path(tmp_dir) / "signed_test.stvm"
        tmp_model.write_bytes(b"model_weights_buffer_payload")

        signer = ModelSigner(secret_key="master_release_key_stv_2026")
        manifest = signer.sign_model(
            model_path=str(tmp_model),
            model_id=card.model_id,
            version=card.revision,
            dataset_lineage_hash="lineage_hash_12345"
        )
        verifier = ModelVerifier(secret_key="master_release_key_stv_2026")
        assert verifier.verify(str(tmp_model), manifest) is True

        # Tamper rejection
        tampered_tmp = Path(tmp_dir) / "tampered_test.stvm"
        tampered_tmp.write_bytes(b"corrupted_weights_buffer")
        with pytest.raises(ModelTamperError):
            verifier.verify(str(tampered_tmp), manifest)


def test_spdx_sbom_and_release_manifest_integrity():
    """Verify SPDX 2.3 SBOM and release manifest schemas."""
    sbom_file = ARTIFACTS_DIR / "spdx_sbom.json"
    assert sbom_file.exists(), f"Missing {sbom_file}"
    with open(sbom_file, "r", encoding="utf-8") as f:
        sbom_data = json.load(f)
    assert sbom_data.get("spdxVersion") == "SPDX-2.3"
    assert len(sbom_data.get("packages", [])) >= 5

    manifest_file = ARTIFACTS_DIR / "release_manifest.json"
    assert manifest_file.exists(), f"Missing {manifest_file}"
    with open(manifest_file, "r", encoding="utf-8") as f:
        rel_data = json.load(f)
    ver = rel_data.get("release_version") or rel_data.get("version")
    assert ver == "1.0.0"
    if "status" in rel_data:
        assert rel_data.get("status") == "RELEASE_APPROVED"


def test_clean_package_distribution_integrity():
    """Verify package tree contains zero dirty/unwanted build artifacts."""
    auditor = PackageAuditor(WORKSPACE_ROOT)
    pkg_report = auditor.audit_package_cleanliness()
    assert pkg_report.passed is True
    assert len(pkg_report.unwanted_files) == 0


def test_canonical_docs_synchronization():
    """Verify docs/CAPABILITIES.md and docs/CHANGELOG_PLAN18.md are up-to-date."""
    cap_md = DOCS_DIR / "CAPABILITIES.md"
    assert cap_md.exists(), f"Missing {cap_md}"
    cap_content = cap_md.read_text(encoding="utf-8")
    assert "Plan 18 Canonical Capability Matrix" in cap_content
    assert "36 (100.0%)" in cap_content
    assert "cap.task.monocular_depth" in cap_content
    assert "cap.task.industrial_anomaly_localization" in cap_content

    cl_md = DOCS_DIR / "CHANGELOG_PLAN18.md"
    assert cl_md.exists(), f"Missing {cl_md}"
    cl_content = cl_md.read_text(encoding="utf-8")
    assert "Plan 18 Master Production Release" in cl_content
    assert "Faz Y12" in cl_content


def test_claims_signoff_generation():
    """Verify generation of official signed capability claims document."""
    auditor = CapabilityClaimsAuditor(WORKSPACE_ROOT)
    signoff_file = auditor.generate_claims_signoff()
    assert signoff_file.exists()

    with open(signoff_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert data.get("status") == "APPROVED"
    assert data.get("summary", {}).get("release_completeness_pct") == 100.0
    assert data.get("summary", {}).get("released_count") == 36
    assert data.get("summary", {}).get("quality_gates_operational") is True
    assert len(data.get("provenance", {}).get("rules_verified", [])) >= 7
