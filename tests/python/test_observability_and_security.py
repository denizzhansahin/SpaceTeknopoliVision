"""Unit tests for Phase Y11: Production Observability, Provenance Security, Offline Rollback, and Parser Robustness."""

import json
import os
import tempfile
from pathlib import Path
import numpy as np
import pytest

from spaceteknopolivision.security import (
    ModelSigner,
    ModelVerifier,
    ModelTamperError,
    SignedModelManifest,
    compute_file_sha256,
    OfflineRollbackBundle,
    OfflineRollbackManager,
    OfflineBundleState,
    OfflineRollbackError,
    ParserFuzzer,
    FuzzCampaignReport,
)
from spaceteknopolivision.monitoring import (
    StructuredTelemetryEvent,
    TelemetryEventType,
    TelemetryPrivacyGuard,
    PrivacyViolationError,
    BoundedDiskTelemetryLogger,
)


@pytest.fixture
def temp_dir():
    with tempfile.TemporaryDirectory() as tmp:
        yield Path(tmp)


def test_model_signer_manifest_creation(temp_dir):
    """Test generating a signed cryptographic model manifest."""
    weights_path = temp_dir / "model.stvm"
    weights_path.write_bytes(b"STVM_MODEL_WEIGHTS_VERSION_1_BINARY_DATA_XYZ_123456789")

    secret_key = "space_defense_security_key_2026"
    signer = ModelSigner(secret_key=secret_key, author="SatVisionTeam", license_spdx="Proprietary")

    manifest = signer.sign_model(
        model_path=weights_path,
        model_id="stv_net_satellite_v1",
        version="1.2.0",
        dataset_lineage_hash="lineage_sha256_mock_abc123",
        config_hash="config_sha256_mock_def456",
    )

    assert manifest.model_id == "stv_net_satellite_v1"
    assert manifest.version == "1.2.0"
    assert manifest.author == "SatVisionTeam"
    assert len(manifest.model_hash_sha256) == 64
    assert len(manifest.signature) == 64
    assert manifest.signature_algorithm == "HMAC-SHA256"

    # Test JSON serialization roundtrip
    manifest_path = temp_dir / "model.stvm.manifest.json"
    manifest.save(manifest_path)
    loaded = SignedModelManifest.load(manifest_path)
    assert loaded == manifest


def test_model_verifier_clean_success(temp_dir):
    """Test verification of untampered model and manifest."""
    weights_path = temp_dir / "model.stvm"
    weights_path.write_bytes(b"AUTHENTIC_MODEL_WEIGHTS_PAYLOAD_ABC")

    secret_key = "space_defense_security_key_2026"
    signer = ModelSigner(secret_key=secret_key)
    manifest = signer.sign_model(
        model_path=weights_path,
        model_id="stv_model_clean",
        version="1.0.0",
        dataset_lineage_hash="lin_hash_1",
    )

    verifier = ModelVerifier(secret_key=secret_key)
    assert verifier.verify(weights_path, manifest) is True


def test_model_verifier_single_byte_weight_tamper(temp_dir):
    """Test that modifying even a single byte of model weights triggers ModelTamperError."""
    weights_path = temp_dir / "model.stvm"
    weights_data = bytearray(b"AUTHENTIC_MODEL_WEIGHTS_PAYLOAD_ABC_12345678")
    weights_path.write_bytes(weights_data)

    secret_key = "space_defense_security_key_2026"
    signer = ModelSigner(secret_key=secret_key)
    manifest = signer.sign_model(
        model_path=weights_path,
        model_id="stv_model_tamper_test",
        version="1.0.0",
        dataset_lineage_hash="lin_hash_1",
    )

    # Tamper with single byte
    weights_data[10] ^= 0xFF
    weights_path.write_bytes(weights_data)

    verifier = ModelVerifier(secret_key=secret_key)
    with pytest.raises(ModelTamperError, match="weights hash mismatch"):
        verifier.verify(weights_path, manifest)


def test_model_verifier_manifest_tamper(temp_dir):
    """Test that tampering with manifest fields triggers signature failure."""
    weights_path = temp_dir / "model.stvm"
    weights_path.write_bytes(b"AUTHENTIC_MODEL_PAYLOAD")

    secret_key = "space_defense_security_key_2026"
    signer = ModelSigner(secret_key=secret_key)
    manifest = signer.sign_model(
        model_path=weights_path,
        model_id="stv_model_tamper_manifest",
        version="1.0.0",
        dataset_lineage_hash="clean_lineage_hash",
    )

    # Tamper with lineage hash
    manifest.dataset_lineage_hash = "malicious_injected_lineage_hash"

    verifier = ModelVerifier(secret_key=secret_key)
    with pytest.raises(ModelTamperError, match="signature verification failed"):
        verifier.verify(weights_path, manifest)


def test_offline_rollback_bundle_initialization(temp_dir):
    """Test air-gapped OfflineRollbackManager candidate activation."""
    secret_key = "air_gapped_key_99"
    bundle = OfflineRollbackBundle.create(temp_dir / "bundle")

    # Create candidate model
    bundle.candidate_model_path.write_bytes(b"CANDIDATE_V2_MODEL_WEIGHTS_123")
    signer = ModelSigner(secret_key)
    cand_manifest = signer.sign_model(
        bundle.candidate_model_path,
        model_id="candidate_v2",
        version="2.0.0",
        dataset_lineage_hash="cand_lineage",
    )
    cand_manifest.save(bundle.candidate_manifest_path)

    # Create baseline model
    bundle.baseline_model_path.write_bytes(b"BASELINE_V1_GOLDEN_WEIGHTS_456")
    base_manifest = signer.sign_model(
        bundle.baseline_model_path,
        model_id="baseline_v1",
        version="1.0.0",
        dataset_lineage_hash="base_lineage",
    )
    base_manifest.save(bundle.baseline_manifest_path)

    manager = OfflineRollbackManager(bundle, secret_key)
    manager.activate_candidate()

    assert manager.state == OfflineBundleState.CANDIDATE_ACTIVE
    active_path = manager.get_active_model_path()
    assert active_path == bundle.candidate_model_path.resolve()


def test_offline_rollback_manager_lifecycle(temp_dir):
    """Test offline atomic switch from candidate to baseline upon safety trip."""
    secret_key = "air_gapped_key_99"
    bundle = OfflineRollbackBundle.create(temp_dir / "bundle")

    signer = ModelSigner(secret_key)
    bundle.candidate_model_path.write_bytes(b"CANDIDATE_WEIGHTS")
    signer.sign_model(bundle.candidate_model_path, "cand_v2", "2.0", "l2").save(bundle.candidate_manifest_path)

    bundle.baseline_model_path.write_bytes(b"BASELINE_GOLDEN_WEIGHTS")
    signer.sign_model(bundle.baseline_model_path, "base_v1", "1.0", "l1").save(bundle.baseline_manifest_path)

    manager = OfflineRollbackManager(bundle, secret_key)
    manager.activate_candidate()
    assert manager.get_active_model_path() == bundle.candidate_model_path.resolve()

    # Trigger rollback
    manager.trigger_rollback(reason="P95 latency exceeded SLA threshold")
    assert manager.state == OfflineBundleState.ROLLED_BACK
    assert manager.get_active_model_path() == bundle.baseline_model_path.resolve()
    assert len(manager.audit_trail) >= 2


def test_offline_rollback_zero_network(temp_dir, monkeypatch):
    """Test that offline rollback executes purely locally with socket networking disabled."""
    import socket

    # Defend against any external network call
    def guarded_socket(*args, **kwargs):
        raise RuntimeError("Network disabled in air-gapped test environment")

    monkeypatch.setattr(socket, "socket", guarded_socket)

    secret_key = "air_gapped_key_99"
    bundle = OfflineRollbackBundle.create(temp_dir / "bundle")
    signer = ModelSigner(secret_key)
    bundle.candidate_model_path.write_bytes(b"CANDIDATE_DATA")
    signer.sign_model(bundle.candidate_model_path, "c", "1", "l").save(bundle.candidate_manifest_path)
    bundle.baseline_model_path.write_bytes(b"BASELINE_DATA")
    signer.sign_model(bundle.baseline_model_path, "b", "1", "l").save(bundle.baseline_manifest_path)

    manager = OfflineRollbackManager(bundle, secret_key)
    manager.activate_candidate()
    manager.trigger_rollback("Air-gapped verification")
    assert manager.state == OfflineBundleState.ROLLED_BACK


def test_offline_rollback_corrupt_baseline_guard(temp_dir):
    """Test that if baseline model on disk is corrupted, rollback safely rejects it."""
    secret_key = "air_gapped_key_99"
    bundle = OfflineRollbackBundle.create(temp_dir / "bundle")
    signer = ModelSigner(secret_key)

    bundle.candidate_model_path.write_bytes(b"CANDIDATE_DATA")
    signer.sign_model(bundle.candidate_model_path, "cand", "2", "l").save(bundle.candidate_manifest_path)

    bundle.baseline_model_path.write_bytes(b"BASELINE_DATA")
    signer.sign_model(bundle.baseline_model_path, "base", "1", "l").save(bundle.baseline_manifest_path)

    manager = OfflineRollbackManager(bundle, secret_key)
    manager.activate_candidate()

    # Corrupt baseline file while dormant
    bundle.baseline_model_path.write_bytes(b"CORRUPTED_TAMPERED_BYTES")

    with pytest.raises(OfflineRollbackError, match="re-verification failed"):
        manager.trigger_rollback("Canary drift trigger")

    assert manager.state == OfflineBundleState.TAMPER_DETECTED


def test_telemetry_privacy_guard_clean_event():
    """Test TelemetryPrivacyGuard accepts clean, aggregate telemetry metrics."""
    event = StructuredTelemetryEvent(
        event_type=TelemetryEventType.INFERENCE,
        model_id="stv_net_detection",
        device_id="edge_soc_arm64",
        latency_p50_us=12500.0,
        latency_p95_us=18400.0,
        memory_rss_bytes=104857600,
        error_code=0,
        drift_alarm_score=0.08,
        metrics={"iou": 0.82, "confidence": 0.94},
    )

    clean_dict = TelemetryPrivacyGuard.inspect(event)
    assert clean_dict["model_id"] == "stv_net_detection"
    assert clean_dict["metrics"]["iou"] == 0.82


def test_telemetry_privacy_guard_rejects_raw_tensors_and_pii():
    """Test TelemetryPrivacyGuard strictly rejects raw image arrays and PII keys."""
    # 1. Rejects NumPy array
    bad_event_array = {
        "model_id": "stv_net",
        "device_id": "edge",
        "output": np.zeros((10, 10)),
    }
    with pytest.raises(PrivacyViolationError, match="raw tensor/array"):
        TelemetryPrivacyGuard.inspect(bad_event_array)

    # 2. Rejects raw image key
    bad_event_key = {
        "model_id": "stv_net",
        "device_id": "edge",
        "raw_image_data": "base64_data_here",
    }
    with pytest.raises(PrivacyViolationError, match="forbidden key"):
        TelemetryPrivacyGuard.inspect(bad_event_key)


def test_bounded_disk_telemetry_logger_rotation(temp_dir):
    """Test BoundedDiskTelemetryLogger rotates files and honors capacity limit."""
    log_dir = temp_dir / "telemetry_logs"
    # Small file size (500 bytes) and max 3 files to trigger rotation
    logger = BoundedDiskTelemetryLogger(
        log_dir=log_dir,
        max_files=3,
        max_bytes_per_file=500,
    )

    # Write 30 events to force multiple rotations
    for i in range(30):
        event = StructuredTelemetryEvent(
            event_type=TelemetryEventType.INFERENCE,
            model_id=f"stv_model_{i}",
            device_id="node_1",
            latency_p50_us=100.0 + i,
        )
        logger.write_event(event)

    log_files = list(log_dir.glob("telemetry_*.jsonl"))
    assert len(log_files) <= 3

    # Check reading recent events
    recent = logger.read_recent_events(limit=10)
    assert len(recent) == 10
    assert "model_id" in recent[0]


def test_parser_fuzzer_manifest_mutations(temp_dir):
    """Test ParserFuzzer against 50 mutated manifest permutations with zero crashes."""
    secret_key = "fuzz_key_123"
    signer = ModelSigner(secret_key)
    weights_path = temp_dir / "fuzz_model.stvm"
    weights_path.write_bytes(b"FUZZ_MODEL_VALID_BYTES_XYZ")

    manifest = signer.sign_model(weights_path, "fuzz_model", "1.0", "lineage_hash")
    base_dict = manifest.to_dict()

    verifier = ModelVerifier(secret_key)

    def _test_target(d: dict):
        m = SignedModelManifest.from_dict(d)
        verifier.verify(weights_path, m)

    report = ParserFuzzer.run_manifest_fuzz_campaign(
        base_manifest_dict=base_dict,
        verifier_fn=_test_target,
        num_iterations=50,
    )

    assert report.passed
    assert report.crashes == 0
    assert report.rejections == 50
    assert len(report.unhandled_exceptions) == 0
