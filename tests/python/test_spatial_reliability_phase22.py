"""Phase 22 test suite: Long-Term Reliability, Privacy and Security.

Tests:
1. Schema & Data Structures: RetentionPolicy, PrivacyProfile, ArtifactHeader, AuditLogEntry, SoakTestResult, SbomLicenseReport.
2. Atomic Storage & Cryptographic Verification: Atomic writes, SHA-256 header validation, corruption rejection, crash recovery.
3. Retention Policy & Data Purging: Raw video purging, entity deletion, index rebuild triggering, audit logging.
4. Privacy-Preserving Log Redactor: IPv4, phone numbers, email addresses, auth tokens, recursive dictionary redaction.
5. Soak Stability Harness: Flat regression slope (PASS), leaking memory slope (FAIL), duration and peak metrics.
6. SBOM & Licensing Audit: Permissive commercial compliance, GPL contagion detection guard.
7. CLI Parity: `stv session reliability audit-privacy`, `verify-checksums`, `soak-check`, `purge-data`, `sbom-scan`.
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import pytest

from spaceteknopolivision.spatial.reliability import (
    ArtifactHeader,
    AtomicStorageManager,
    AuditActionType,
    AuditLogEntry,
    LogRedactor,
    PrivacyProfile,
    RetentionManager,
    RetentionPolicy,
    SbomLicenseAuditor,
    SbomLicenseReport,
    SoakStabilityHarness,
    SoakTestResult,
)
from spaceteknopolivision.cli import main


class TestReliabilitySchema:
    def test_schema_defaults_and_serialization(self) -> None:
        profile = PrivacyProfile(
            profile_id="home_robot_privacy",
            retention_policy=RetentionPolicy.KEYFRAMES_ONLY,
            anonymize_faces=True,
            redact_logs=True,
            encrypt_at_rest=False,
        )
        assert profile.retention_policy == RetentionPolicy.KEYFRAMES_ONLY
        p_dict = profile.to_dict()
        assert p_dict["retention_policy"] == "KEYFRAMES_ONLY"
        assert p_dict["anonymize_faces"] is True

        entry = AuditLogEntry(
            audit_id="aud_001",
            action=AuditActionType.PURGE,
            target_id="entity_phone_001",
            timestamp_utc="2026-10-20T12:00:00Z",
            details={"reason": "User requested forget"},
            sha256_signature="abcdef1234567890",
        )
        e_dict = entry.to_dict()
        assert e_dict["action"] == "PURGE"
        assert e_dict["target_id"] == "entity_phone_001"


class TestAtomicStorageAndCorruption:
    def test_atomic_write_and_read_verified(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            file_path = Path(tmpdir) / "map_test.stvsmap"
            payload = b"SPATIAL_MAP_METRIC_GRID_AND_POSE_GRAPH_DATA"

            hdr = AtomicStorageManager.write_atomic(file_path, payload)
            assert hdr.magic == "SVSM"
            assert hdr.payload_size == len(payload)
            assert len(hdr.sha256_checksum) == 64
            assert file_path.exists()
            assert not file_path.with_suffix(".stvsmap.tmp").exists()

            # Read and verify
            read_hdr, read_payload = AtomicStorageManager.read_verified(file_path)
            assert read_hdr.magic == "SVSM"
            assert read_hdr.sha256_checksum == hdr.sha256_checksum
            assert read_payload == payload

    def test_corrupted_file_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            file_path = Path(tmpdir) / "corrupt_test.stvsmap"
            payload = b"ORIGINAL_VALID_PAYLOAD_BYTES"
            AtomicStorageManager.write_atomic(file_path, payload)

            # Corrupt payload by appending a byte
            with open(file_path, "ab") as f:
                f.write(b"CORRUPTION")

            # Reading corrupted file must fail!
            with pytest.raises(ValueError, match="Corruption detected"):
                AtomicStorageManager.read_verified(file_path)

    def test_crash_recovery_cleans_orphans(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            dir_path = Path(tmpdir)
            valid_file = dir_path / "valid.stvsmap"
            AtomicStorageManager.write_atomic(valid_file, b"VALID_BYTES")

            # Create orphaned interrupted write
            orphan_tmp = dir_path / "interrupted.stvsmap.tmp"
            with open(orphan_tmp, "wb") as f:
                f.write(b"INTERRUPTED_INCOMPLETE_WRITE")

            res = AtomicStorageManager.recover_directory_after_crash(dir_path)
            assert len(res["cleaned_orphans"]) == 1
            assert not orphan_tmp.exists()
            assert len(res["valid_files"]) == 1
            assert res["crash_recovery_status"] == "CLEAN"


class TestRetentionAndPurge:
    def test_purge_raw_video(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            s_dir = Path(tmpdir)
            video_file = s_dir / "stream.mp4"
            with open(video_file, "wb") as f:
                f.write(b"FAKE_VIDEO_CONTENT" * 100)

            crop_file = s_dir / "keyframe_01.png"
            with open(crop_file, "wb") as f:
                f.write(b"KEYFRAME_IMAGE")

            mgr = RetentionManager(PrivacyProfile("test", RetentionPolicy.KEYFRAMES_ONLY))
            res = mgr.purge_raw_video(s_dir)

            assert res["deleted_files_count"] == 1
            assert not video_file.exists()
            assert crop_file.exists()  # Keyframe preserved!

    def test_purge_entity_and_audit(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            st_dir = Path(tmpdir)
            crop1 = st_dir / "crop_phone_01_a.png"
            crop2 = st_dir / "crop_phone_01_b.png"
            crop3 = st_dir / "crop_cup_02.png"

            for c in (crop1, crop2, crop3):
                c.write_text("dummy")

            mgr = RetentionManager()
            res = mgr.purge_entity("phone_01", st_dir)

            assert res["status"] == "PURGED"
            assert res["deleted_crops"] == 2
            assert res["requires_index_rebuild"] is True
            assert not crop1.exists()
            assert not crop2.exists()
            assert crop3.exists()

            # Verify audit trail
            assert len(mgr.audit_entries) == 1
            audit = mgr.audit_entries[0]
            assert audit.action == AuditActionType.PURGE
            assert audit.target_id == "phone_01"
            assert len(audit.sha256_signature) == 64


class TestLogRedaction:
    def test_redact_pii_strings(self) -> None:
        raw = "User deniz from 192.168.1.42 with email deniz@example.com called +90 555 123 4567 using token=secretKey12345678"
        redacted = LogRedactor.redact(raw)

        assert "192.168.1.42" not in redacted
        assert "[REDACTED_IP]" in redacted

        assert "deniz@example.com" not in redacted
        assert "[REDACTED_EMAIL]" in redacted

        assert "555 123 4567" not in redacted
        assert "[REDACTED_PHONE]" in redacted

        assert "secretKey12345678" not in redacted
        assert "[REDACTED_TOKEN]" in redacted

    def test_redact_dictionary(self) -> None:
        payload = {
            "session": "sess_01",
            "metadata": {
                "user_ip": "10.0.0.1",
                "phone": "555-444-3333",
            },
            "tokens": ["api_key=abcdef123456789"],
        }
        sanitized = LogRedactor.redact_dict(payload)
        assert sanitized["metadata"]["user_ip"] == "[REDACTED_IP]"
        assert sanitized["metadata"]["phone"] == "[REDACTED_PHONE]"
        assert "api_key=[REDACTED_TOKEN]" in sanitized["tokens"][0]


class TestSoakStabilityHarness:
    def test_stable_soak_run(self) -> None:
        harness = SoakStabilityHarness(max_leak_rate_kb_per_hour=1024.0)
        # Constant 200 MB memory over 24 hours
        samples = [(float(h), 200.0) for h in range(25)]
        res = harness.evaluate_telemetry(samples, target_soak_hours=24.0)

        assert res.leak_detected is False
        assert res.status == "PASS_STABLE"
        assert res.growth_rate_kb_per_hour == 0.0

    def test_leaking_soak_run(self) -> None:
        harness = SoakStabilityHarness(max_leak_rate_kb_per_hour=1024.0)
        # Memory grows 5 MB every hour (5 * 1024 = 5120 KB/h > 1024)
        samples = [(float(h), 150.0 + h * 5.0) for h in range(25)]
        res = harness.evaluate_telemetry(samples, target_soak_hours=24.0)

        assert res.leak_detected is True
        assert res.status == "FAIL_MEMORY_LEAK"
        assert res.growth_rate_kb_per_hour > 4000.0


class TestSbomLicenseAuditor:
    def test_core_dependencies_compliance(self) -> None:
        report = SbomLicenseAuditor.audit_sbom()
        assert isinstance(report, SbomLicenseReport)
        assert report.gpl_contagion_detected is False
        assert report.commercial_compliant is True
        assert report.total_packages >= 7

    def test_gpl_contagion_detection(self) -> None:
        restricted = [{"package": "external_gpl_lib", "version": "1.0", "license": "GPL-3.0"}]
        report = SbomLicenseAuditor.audit_sbom(custom_packages=restricted)
        assert report.gpl_contagion_detected is True
        assert report.commercial_compliant is False


class TestSecurityCliCommands:
    def test_cli_security_audit_privacy(self, capsys: pytest.CaptureFixture[str]) -> None:
        exit_code = main(["session", "reliability", "audit-privacy", "--policy", "embeddings_only", "--json"])
        assert exit_code == 0
        captured = capsys.readouterr()
        data = json.loads(captured.out)
        assert data["profile"]["retention_policy"] == "EMBEDDINGS_ONLY"
        assert data["log_redaction_verified"] is True

    def test_cli_security_verify_checksums(self, capsys: pytest.CaptureFixture[str]) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            file_path = Path(tmpdir) / "test.stvsmap"
            AtomicStorageManager.write_atomic(file_path, b"MAP_DATA")

            exit_code = main(["session", "reliability", "verify-checksums", "--path", str(file_path), "--json"])
            assert exit_code == 0
            captured = capsys.readouterr()
            data = json.loads(captured.out)
            assert data["status"] == "VALID"
            assert data["magic"] == "SVSM"

    def test_cli_security_soak_check(self, capsys: pytest.CaptureFixture[str]) -> None:
        exit_code = main(["session", "reliability", "soak-check", "--duration-hours", "24", "--json"])
        assert exit_code == 0
        captured = capsys.readouterr()
        data = json.loads(captured.out)
        assert data["leak_detected"] is False
        assert data["status"] == "PASS_STABLE"

    def test_cli_security_purge_data(self, capsys: pytest.CaptureFixture[str]) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            exit_code = main(["session", "reliability", "purge-data", "--session-dir", str(tmpdir), "--purge-raw-video", "--json"])
            assert exit_code == 0
            captured = capsys.readouterr()
            data = json.loads(captured.out)
            assert data["operation"] == "purge_data"

    def test_cli_security_sbom_scan(self, capsys: pytest.CaptureFixture[str]) -> None:
        exit_code = main(["session", "reliability", "sbom-scan", "--json"])
        assert exit_code == 0
        captured = capsys.readouterr()
        data = json.loads(captured.out)
        assert data["gpl_contagion_detected"] is False
        assert data["commercial_compliant"] is True
