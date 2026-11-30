"""
Unit Test Suite for FAZ 17 - Security, .stvm, Packaging and Supply Chain.
Conforms to Master Engineering Plan 2026 (Sections 17.1 to 17.10, 20.0):
  1. test_stvm_parser_threat_review_and_safe_rejection
  2. test_bounds_and_integer_overflow_protection
  3. test_cryptographic_nonce_and_aes_gcm_governance
  4. test_model_signature_and_author_provenance
  5. test_dependency_license_audit_and_spdx_sbom
  6. test_clean_wheel_packaging_and_inspection
  7. test_version_and_backward_compatibility_strategy
  8. test_signed_model_and_preprocessing_manifest
  9. test_release_reproducibility
  10. test_atomic_upgrade_and_offline_rollback
"""

import hashlib
import json
import os
import struct
import tempfile
import pytest

from spaceteknopolivision.security.stvm_threat_shield import (
    STVMThreatShield,
    STVMSecurityRejectionError,
    STVMHeaderRecord,
    ThreatAuditResult,
    HEADER_FORMAT,
    HEADER_SIZE,
    MAGIC_STVM,
)
from spaceteknopolivision.security.crypto_governor import (
    CryptoGovernor,
    CryptoGovernanceReport,
    NonceReuseViolationError,
    DecryptionIntegrityError,
)
from spaceteknopolivision.security.provenance import (
    PreprocessingContractManifest,
    ModelProvenanceManifest,
    ModelProvenanceSigner,
    ModelProvenanceVerifier,
    ProvenanceIntegrityError,
)
from spaceteknopolivision.security.sbom import (
    SBOMGenerator,
    LicenseComplianceAuditor,
    LicenseAuditReport,
)
from spaceteknopolivision.security.package_verifier import (
    PackageVerifier,
    PackagingValidationReport,
    ReproducibilityReport,
)
from spaceteknopolivision.security.version_governor import (
    VersionGovernor,
    VersionCompatibilityMatrix,
    UpgradeRollbackAuditReport,
)
from spaceteknopolivision.security.secret_scanner import (
    SecretScanner,
    SecretFinding,
    SecretScanReport,
)
from spaceteknopolivision.engine.vision_engine import VisionEngine


def test_stvm_parser_threat_review_and_safe_rejection():
    """1. Validates safe rejection of malformed STVM payloads without arbitrary code execution."""
    # Sub-case A: Truncated header (< 128 bytes)
    truncated = b"STVM\x01\x00"
    with pytest.raises(STVMSecurityRejectionError) as exc_info:
        STVMThreatShield.validate_header_bytes(truncated)
    assert "truncated" in str(exc_info.value).lower()

    # Sub-case B: Threat surface audit identifies truncated payload as CRITICAL
    audit = STVMThreatShield.audit_threat_surface(truncated)
    assert not audit.is_safe
    assert audit.threat_level == "CRITICAL"
    assert audit.diagnostics["zero_arbitrary_code_execution"] is True

    # Sub-case C: Invalid magic bytes
    bad_magic = struct.pack("<I", 0xDEADBEEF) + b"\x00" * (HEADER_SIZE - 4)
    with pytest.raises(STVMSecurityRejectionError) as exc_info:
        STVMThreatShield.validate_header_bytes(bad_magic)
    assert "magic" in str(exc_info.value).lower()

    # Sub-case D: Unsupported future major version (e.g. 99)
    bad_ver = struct.pack("<IHH", MAGIC_STVM, 99, 0) + b"\x00" * (HEADER_SIZE - 8)
    with pytest.raises(STVMSecurityRejectionError) as exc_info:
        STVMThreatShield.validate_header_bytes(bad_ver)
    assert "version" in str(exc_info.value).lower()


def test_bounds_and_integer_overflow_protection():
    """2. Validates integer overflow defense and allocation pre-budget enforcement."""
    # Synthesize valid base header (128 bytes header + 16 bytes meta + 16 bytes weights = 160 bytes)
    magic = MAGIC_STVM
    v_maj, v_min = 1, 0
    task_flag = 1
    prec_flag = 0
    is_enc = 0
    meta_off = 128
    meta_size = 16
    graph_off = 0
    graph_size = 0
    weights_off = 144
    weights_size = 16
    iv = b"\x00" * 12
    tag = b"\x00" * 16
    reserved = b"\x00" * 32

    valid_hdr = struct.pack(
        HEADER_FORMAT,
        magic, v_maj, v_min, task_flag, prec_flag, is_enc,
        meta_off, meta_size, graph_off, graph_size, weights_off, weights_size,
        iv, tag, reserved
    )
    assert len(valid_hdr) == HEADER_SIZE
    valid_payload = valid_hdr + b"M" * 16 + b"W" * 16

    record = STVMThreatShield.validate_header_bytes(valid_payload)
    assert record.magic == MAGIC_STVM
    assert record.file_length == 160

    # Sub-case A: Pre-allocation OOM bomb (declaring 32 MB metadata exceeds MAX_METADATA_BYTES of 16 MB)
    oversized_meta = struct.pack(
        HEADER_FORMAT,
        magic, v_maj, v_min, task_flag, prec_flag, is_enc,
        meta_off, 32 * 1024 * 1024, graph_off, graph_size, weights_off, weights_size,
        iv, tag, reserved
    ) + b"\x00" * 32
    with pytest.raises(STVMSecurityRejectionError) as exc_info:
        STVMThreatShield.validate_header_bytes(oversized_meta)
    assert "oom" in str(exc_info.value).lower() or "budget" in str(exc_info.value).lower()

    # Sub-case B: Integer overflow in block offset + size
    overflow_hdr = struct.pack(
        HEADER_FORMAT,
        magic, v_maj, v_min, task_flag, prec_flag, is_enc,
        meta_off, meta_size, graph_off, graph_size, 0xFFFFFFFFFFFFFFF0, 0x20,
        iv, tag, reserved
    ) + b"\x00" * 32
    with pytest.raises(STVMSecurityRejectionError) as exc_info:
        STVMThreatShield.validate_header_bytes(overflow_hdr)
    assert "overflow" in str(exc_info.value).lower()


def test_cryptographic_nonce_and_aes_gcm_governance():
    """3. Validates NIST SP 800-38D AES-256-GCM nonce uniqueness and authenticated encryption."""
    key = b"0123456789abcdef0123456789abcdef"  # 32 bytes
    plaintext = b"SpaceTeknopoliVision Secure Payload Layer 17"

    gov = CryptoGovernor(key=key)

    # Sub-case A: Normal encryption and decryption
    ciphertext, nonce, tag = gov.encrypt_payload(plaintext)
    assert len(nonce) == 12
    assert len(tag) == 16
    assert ciphertext != plaintext

    decrypted = gov.decrypt_payload(ciphertext, nonce, tag)
    assert decrypted == plaintext

    # Sub-case B: Nonce reuse violation detection
    with pytest.raises(NonceReuseViolationError):
        # Attempting to re-encrypt with the exact same nonce for the same key
        gov.encrypt_payload(b"Second message", nonce=nonce)

    # Sub-case C: Decryption integrity failure (tampered ciphertext)
    tampered_bytes = bytearray(ciphertext)
    tampered_bytes[0] ^= 0x55
    with pytest.raises(DecryptionIntegrityError):
        gov.decrypt_payload(bytes(tampered_bytes), nonce, tag)

    # Sub-case D: Key redaction and governance report
    report = gov.get_audit_report()
    assert report.algorithm == "AES-256-GCM"
    assert report.nonce_reuse_protection_active is True
    assert report.key_length_bits == 256
    redacted = CryptoGovernor.redact_secrets("Key is 0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef end")
    assert "[REDACTED_32B_KEY]" in redacted


def test_model_signature_and_author_provenance():
    """4. Validates model provenance signing, verification, and tamper detection."""
    weights = b"SynthesizedWeightsTensorDataForFAZ17Verification"
    manifest = ModelProvenanceSigner.sign_weights(
        weights_bytes=weights,
        model_id="stv_edge_detector_v1",
        version="1.0.0",
        author="Denizhan Sahin",
        dataset_lineage_hash="lineage_sha256_mock_abc123",
        secret_key="ProductionReleaseSigningKeySecret",
    )
    assert manifest.model_id == "stv_edge_detector_v1"
    assert manifest.signature_algorithm == "HMAC-SHA256"

    # Sub-case A: Valid verification
    is_valid = ModelProvenanceVerifier.verify_model(
        weights_bytes=weights,
        manifest=manifest,
        secret_key="ProductionReleaseSigningKeySecret",
    )
    assert is_valid is True

    # Sub-case B: Tampered weights byte fails verification
    tampered_weights = b"SynthesizedWeightsTensorDataForFAZ17VerificatioX"
    is_valid_tampered = ModelProvenanceVerifier.verify_model(
        weights_bytes=tampered_weights,
        manifest=manifest,
        secret_key="ProductionReleaseSigningKeySecret",
    )
    assert is_valid_tampered is False

    # Sub-case C: Wrong secret key fails verification
    is_valid_wrong_key = ModelProvenanceVerifier.verify_model(
        weights_bytes=weights,
        manifest=manifest,
        secret_key="WrongSecretKeyAttackerProvided",
    )
    assert is_valid_wrong_key is False


def test_dependency_license_audit_and_spdx_sbom():
    """5. Validates SPDX 2.3 SBOM generation, license compliance, and zero forbidden libraries."""
    sbom_doc = SBOMGenerator.generate_spdx_2_3_json()
    assert sbom_doc["spdxVersion"] == "SPDX-2.3"
    assert "packages" in sbom_doc
    assert len(sbom_doc["packages"]) >= 1

    auditor = LicenseComplianceAuditor()
    report = auditor.audit(sbom_doc)
    assert report.zero_forbidden_libraries_verified is True
    assert report.compliant_count == report.total_dependencies
    assert report.non_compliant_count == 0


def test_clean_wheel_packaging_and_inspection():
    """6. Validates packaging hygiene: zero VCS traces, zero cache dirs, valid wheel structure."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        # Create a mock clean package distribution tree
        pkg_dir = os.path.join(tmp_dir, "spaceteknopolivision")
        os.makedirs(pkg_dir, exist_ok=True)
        with open(os.path.join(pkg_dir, "__init__.py"), "w", encoding="utf-8") as f:
            f.write("# Clean mock package\n")
        with open(os.path.join(pkg_dir, "core.py"), "w", encoding="utf-8") as f:
            f.write("def run(): pass\n")

        verifier = PackageVerifier()
        report = verifier.audit_distribution_hygiene(pkg_dir)
        assert report.is_clean is True
        assert report.vcs_artifacts_found == 0
        assert report.bytecode_caches_found == 0

        # Inject forbidden dirty directory (.git)
        git_dir = os.path.join(pkg_dir, ".git")
        os.makedirs(git_dir, exist_ok=True)
        dirty_report = verifier.audit_distribution_hygiene(pkg_dir)
        assert dirty_report.is_clean is False
        assert dirty_report.vcs_artifacts_found > 0


def test_version_and_backward_compatibility_strategy():
    """7. Validates SemVer 2.0.0 compliance and legacy v1.0 to v1.1 schema migration."""
    matrix = VersionGovernor.get_compatibility_matrix()
    assert matrix.runtime_version == "1.0.0"
    assert matrix.backward_compatible is True

    # Simulate legacy v1.0 manifest metadata without preprocessing contract
    legacy_meta = {
        "model_id": "legacy_detector",
        "input_height": 640,
        "input_width": 640,
    }
    migrated, applied = VersionGovernor.migrate_manifest_v1_0_to_v1_1(legacy_meta)
    assert applied is True
    assert migrated["schema_version"] == "1.1"
    assert "preprocessing_contract" in migrated
    assert migrated["preprocessing_contract"]["color_space"] == "RGB"
    assert migrated["preprocessing_contract"]["input_height"] == 640


def test_signed_model_and_preprocessing_manifest():
    """8. Validates cryptographically bound preprocessing contract in model manifest."""
    contract = PreprocessingContractManifest(
        input_height=640,
        input_width=640,
        color_space="RGB",
        pixel_format="U8_C3",
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
        enable_letterbox=True,
    )
    weights = b"ModelWeightsBoundToPreprocessingContract"
    manifest = ModelProvenanceSigner.sign_weights(
        weights_bytes=weights,
        model_id="bound_pipeline_model",
        version="1.1.0",
        author="Denizhan Sahin",
        dataset_lineage_hash="lineage_sha256_mock_xyz",
        secret_key="StrictSecretSigningKey2026",
        preprocessing_contract=contract,
    )
    assert manifest.preprocessing_contract is not None
    assert manifest.preprocessing_contract.input_height == 640

    # Serialization and deserialization roundtrip
    serialized = manifest.to_dict()
    roundtrip = ModelProvenanceManifest.from_dict(serialized)
    assert roundtrip.preprocessing_contract.input_width == 640
    assert roundtrip.signature == manifest.signature

    # Verifier confirms contract
    is_valid = ModelProvenanceVerifier.verify_model(
        weights_bytes=weights,
        manifest=roundtrip,
        secret_key="StrictSecretSigningKey2026",
    )
    assert is_valid is True


def test_release_reproducibility():
    """9. Validates bit-accurate export reproducibility for identical inputs and seeds."""
    weights = b"DeterministicModelExportStreamData12345"
    verifier = PackageVerifier()
    rep_report = verifier.certify_export_reproducibility(
        source_model_bytes=weights,
        reproduced_model_bytes=weights,
    )
    assert rep_report.is_reproducible is True
    assert rep_report.byte_drift_count == 0
    assert rep_report.sha256_original == rep_report.sha256_reproduced


def test_atomic_upgrade_and_offline_rollback():
    """10. Validates atomic model deployment, regression trigger, and instant rollback."""
    # Sub-case A: Corrupted candidate triggers immediate safe rollback
    fail_report = VersionGovernor.simulate_upgrade_rollback(
        candidate_corrupted=True,
        simulate_latency_spike=False,
    )
    assert fail_report.upgrade_successful is False
    assert fail_report.rollback_triggered is True
    assert fail_report.active_model_after_test == "stv_baseline_golden_v1_0.stvm"
    assert "INTEGRITY_FAILURE" in fail_report.rollback_reason

    # Sub-case B: Clean candidate completes upgrade without rollback
    clean_report = VersionGovernor.simulate_upgrade_rollback(
        candidate_corrupted=False,
        simulate_latency_spike=False,
    )
    assert clean_report.upgrade_successful is True
    assert clean_report.rollback_triggered is False
    assert clean_report.active_model_after_test == "stv_candidate_deploy_v1_1.stvm"
