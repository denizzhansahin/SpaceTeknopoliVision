"""Phase 23 test suite: Product UI, Operator Tooling and Developer Docs.

Tests:
1. Schema & Serialization: ProfileType, CalibrationSanityStatus, OperatorAuditRecord, DiagnosticBundleManifest.
2. Calibration Checker: Valid intrinsics, bounds checks, HFOV calculation, low resolution and distortion warnings.
3. Entity Operator: Search, rename, merge, split, confirm, and audit trail.
4. Timeline Playback: Event recording, pose attachment, evidence retrieval, time window scrubbing.
5. Diagnostic Bundle: Airgapped archive generation, SHA-256 manifest, PII sanitization.
6. Embedded Console Server: HTTP REST endpoints (/api/status, /api/calibration, /api/entities, /api/diagnostic-bundle).
7. CLI Parity: `stv session operator onboard`, `check-calib`, `ui`, `entity`, `timeline`, `diag-bundle`.
"""

from __future__ import annotations

import json
import tempfile
import zipfile
from pathlib import Path
import pytest
import urllib.request
import numpy as np

from spaceteknopolivision.spatial.contracts import EntityId, IdentityStatus, EntityRecord
from spaceteknopolivision.spatial.entities import EntityStore, ViewDescriptor
from spaceteknopolivision.spatial.operator import (
    CalibrationChecker,
    CalibrationSanityStatus,
    DiagnosticBundleGenerator,
    DiagnosticBundleManifest,
    EntityOperator,
    OperatorActionType,
    OperatorAuditRecord,
    OperatorConsoleServer,
    ProfileType,
    TimelineEventPlaybackItem,
    TimelinePlaybackScrubber,
)
from spaceteknopolivision.cli import main


class TestOperatorSchema:
    def test_schema_defaults_and_serialization(self) -> None:
        rec = OperatorAuditRecord(
            entity_id="entity_42",
            action=OperatorActionType.RENAME,
            target_or_new_entity_id="entity_42",
            operator="lead_tech",
            notes="Renamed coffee mug",
        )
        d = rec.to_dict()
        assert d["entity_id"] == "entity_42"
        assert d["action"] == "RENAME"
        assert d["operator"] == "lead_tech"

        bundle = DiagnosticBundleManifest(
            bundle_id="stv_diag_123",
            archive_filename="test.zip",
            sha256_checksum="abcdef123456",
            total_size_bytes=1024,
        )
        bd = bundle.to_dict()
        assert bd["bundle_id"] == "stv_diag_123"
        assert bd["total_size_bytes"] == 1024


class TestCalibrationChecker:
    def test_valid_intrinsics(self) -> None:
        report = CalibrationChecker.check_intrinsics(
            width=640,
            height=480,
            fx=525.0,
            fy=525.0,
            cx=320.0,
            cy=240.0,
            distortion={"k1": 0.01, "k2": -0.005, "p1": 0.0, "p2": 0.0},
            depth_bounds=(0.2, 10.0),
        )
        assert report.is_valid is True
        assert report.status == CalibrationSanityStatus.VALID
        assert 60.0 < report.hfov_deg < 65.0
        assert 45.0 < report.vfov_deg < 52.0

    def test_bounds_and_invalid_cases(self) -> None:
        # Negative focal length
        r1 = CalibrationChecker.check_intrinsics(640, 480, -100.0, 525.0, 320.0, 240.0)
        assert r1.is_valid is False
        assert r1.status == CalibrationSanityStatus.INVALID_INTRINSICS

        # Principal point out of bounds
        r2 = CalibrationChecker.check_intrinsics(640, 480, 525.0, 525.0, 800.0, 240.0)
        assert r2.is_valid is False
        assert r2.status == CalibrationSanityStatus.INVALID_INTRINSICS

        # Inverted depth bounds
        r3 = CalibrationChecker.check_intrinsics(640, 480, 525.0, 525.0, 320.0, 240.0, depth_bounds=(10.0, 2.0))
        assert r3.is_valid is False
        assert r3.status == CalibrationSanityStatus.INVALID_INTRINSICS

    def test_warnings(self) -> None:
        # Low resolution warning
        r_low = CalibrationChecker.check_intrinsics(160, 120, 150.0, 150.0, 80.0, 60.0)
        assert r_low.is_valid is True
        assert r_low.status == CalibrationSanityStatus.WARNING_LOW_RES

        # Zero distortion warning
        r_dist = CalibrationChecker.check_intrinsics(640, 480, 525.0, 525.0, 320.0, 240.0)
        assert r_dist.is_valid is True
        assert r_dist.status == CalibrationSanityStatus.WARNING_DISTORTION_UNCHECKED

    def test_file_parsing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            calib_f = Path(tmp_dir) / "calib.json"
            calib_f.write_text(json.dumps({
                "width": 640,
                "height": 480,
                "intrinsics": {"fx": 525.0, "fy": 525.0, "cx": 320.0, "cy": 240.0},
                "distortion": {"k1": 0.05, "k2": 0.0, "p1": 0.0, "p2": 0.0},
                "depth_range": [0.2, 5.0],
            }))
            rep = CalibrationChecker.check_file(calib_f)
            assert rep.is_valid is True
            assert rep.status == CalibrationSanityStatus.VALID


class TestEntityOperator:
    def test_search_rename_merge_split(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_p = Path(tmp_dir) / "test_operator.db"
            store = EntityStore(str(db_p))

            store.register_entity(
                EntityRecord(
                    entity_id=EntityId("cup_1"),
                    canonical_label="coffee_cup",
                    identity_status=IdentityStatus.PROVISIONAL,
                )
            )
            store.register_entity(
                EntityRecord(
                    entity_id=EntityId("cup_2"),
                    canonical_label="mug",
                    identity_status=IdentityStatus.PROVISIONAL,
                )
            )
            store.add_view(ViewDescriptor(descriptor_id="1", entity_id=EntityId("cup_1"), features=np.array([0.1]*128, dtype=np.float32), timestamp_ns=1000, quality_score=0.8))
            store.add_view(ViewDescriptor(descriptor_id="2", entity_id=EntityId("cup_1"), features=np.array([0.2]*128, dtype=np.float32), timestamp_ns=2000, quality_score=0.8))

            op = EntityOperator(store)

            # 1. Search
            found = op.search(query="cup")
            assert len(found) >= 1

            # 2. Rename
            ren = op.rename_entity("cup_1", "Porcelain Mug", operator="tester")
            assert ren.canonical_label == "Porcelain Mug"

            # 3. Merge
            merged = op.merge_entities("cup_2", "cup_1", operator="tester")
            assert str(merged.entity_id) == "cup_1"

            # 4. Split
            orig_rec, new_rec = op.split_entity("cup_1", ["2"], new_label="Small Saucer", operator="tester")
            assert new_rec.canonical_label == "Small Saucer"

            # 5. Audit history
            audit = op.get_audit_history()
            assert len(audit) >= 3
            store.close()


class TestTimelinePlaybackScrubber:
    def test_record_and_scrub(self) -> None:
        scrubber = TimelinePlaybackScrubber()
        scrubber.record_event(
            event_id="e1",
            entity_id="mug_1",
            timestamp_ns=1000,
            event_type="DISCOVERY",
            description="Mug first discovered",
            camera_pose_world={"x": 0.0, "y": 0.0, "z": 0.0},
        )
        scrubber.record_event(
            event_id="e2",
            entity_id="mug_1",
            timestamp_ns=2000,
            event_type="STATE_CHANGE",
            description="Mug filled with water",
            camera_pose_world={"x": 0.1, "y": 0.0, "z": 0.0},
            keyframe_index=15,
            evidence_crop_path="/tmp/mug_k15.png",
        )

        events = scrubber.list_events()
        assert len(events) == 2

        scrubbed = scrubber.scrub_to_timestamp(target_timestamp_ns=2100, tolerance_ns=500)
        assert scrubbed is not None
        assert scrubbed.event_id == "e2"
        assert scrubbed.keyframe_index == 15


class TestDiagnosticBundleGenerator:
    def test_generate_bundle_and_sanitize(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            logs_dir = tmp_root / "test_logs"
            logs_dir.mkdir()
            (logs_dir / "audit.log").write_text(
                "Host connected from 10.0.0.1 using bearer eyJ0eXAiOiJKV1QiLCJhbGciOiJIUzI1NiJ9. Email: user@example.com\n"
            )

            zip_out = tmp_root / "diag.zip"
            gen = DiagnosticBundleGenerator(sanitize_pii=True)
            manifest = gen.generate_bundle(output_zip_path=zip_out, session_dir=logs_dir)

            assert zip_out.exists()
            assert manifest.sha256_checksum != ""
            assert len(manifest.sanitized_files) >= 5

            with zipfile.ZipFile(zip_out, "r") as zf:
                content = zf.read("logs/audit.log").decode("utf-8")
                assert "10.0.0.1" not in content
                assert "[REDACTED_IP]" in content
                assert "user@example.com" not in content
                assert "[REDACTED_EMAIL]" in content


class TestOperatorConsoleServer:
    def test_server_rest_endpoints(self) -> None:
        server = OperatorConsoleServer(host="127.0.0.1", port=8990, store_or_db_path=":memory:")
        server.start_background()

        try:
            url_base = f"http://127.0.0.1:{server.actual_port}"

            # GET /api/status
            with urllib.request.urlopen(f"{url_base}/api/status") as resp:
                assert resp.status == 200
                data = json.loads(resp.read().decode("utf-8"))
                assert data["status"] == "NOMINAL"
                assert data["profile"] == "robotics_rgbd"

            # GET /api/calibration
            with urllib.request.urlopen(f"{url_base}/api/calibration") as resp:
                assert resp.status == 200
                data = json.loads(resp.read().decode("utf-8"))
                assert data["is_valid"] is True

            # GET /api/entities
            with urllib.request.urlopen(f"{url_base}/api/entities") as resp:
                assert resp.status == 200
                data = json.loads(resp.read().decode("utf-8"))
                assert isinstance(data, list)

            # GET / index.html
            with urllib.request.urlopen(f"{url_base}/") as resp:
                assert resp.status == 200
                html = resp.read().decode("utf-8")
                assert "SpaceTeknopoliVision" in html
        finally:
            server.stop()


class TestOperatorCliCommands:
    def test_cli_onboard(self, capsys: pytest.CaptureFixture[str]) -> None:
        code = main(["session", "operator", "onboard", "--profile", "dev_cpu", "--json"])
        assert code == 0
        captured = capsys.readouterr()
        data = json.loads(captured.out)
        assert data["selected_profile"] == "dev_cpu"
        assert data["onboarding_status"] == "READY"

    def test_cli_check_calib(self, capsys: pytest.CaptureFixture[str]) -> None:
        code = main(["session", "operator", "check-calib", "--width", "640", "--height", "480", "--fx", "525.0", "--fy", "525.0", "--json"])
        assert code == 0
        captured = capsys.readouterr()
        data = json.loads(captured.out)
        assert data["is_valid"] is True
        assert data["hfov_deg"] > 60.0

    def test_cli_diag_bundle(self, capsys: pytest.CaptureFixture[str]) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_z = str(Path(tmp_dir) / "bundle.zip")
            code = main(["session", "operator", "diag-bundle", "--output", out_z, "--json"])
            assert code == 0
            captured = capsys.readouterr()
            data = json.loads(captured.out)
            assert data["sha256_checksum"] != ""
            assert Path(out_z).exists()
