#!/usr/bin/env python3
"""Example 05: Scene Export and Airgapped PII-Sanitized Diagnostic Bundle.

Phase 23 Public API Example.
"""

from __future__ import annotations

import tempfile
import zipfile
from pathlib import Path

from spaceteknopolivision.spatial.operator import DiagnosticBundleGenerator
from spaceteknopolivision.spatial.viewer.snapshot import WorldStateSnapshot
from spaceteknopolivision.spatial.viewer.exporter import SceneExporter


def main() -> None:
    print("[STV Example 05] Running Scene Export & Diagnostic Bundle Generation...")

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_root = Path(tmp_dir)

        # 1. Export 3D Scene to ASCII PLY
        snapshot = WorldStateSnapshot(
            snapshot_id="demo_snap",
            map_id="map_office",
            current_revision=1,
            timestamp_ns=1_000_000_000,
        )
        ply_out = tmp_root / "scene.ply"
        SceneExporter.export_scene_ply(snapshot, ply_out, binary=False)
        print(f"Exported PLY point cloud : {ply_out} (size: {ply_out.stat().st_size} bytes)")
        assert ply_out.exists()

        # 2. Generate PII-Sanitized Diagnostic Bundle
        logs_dir = tmp_root / "session_logs"
        logs_dir.mkdir(parents=True, exist_ok=True)
        (logs_dir / "app.log").write_text(
            "User operator connected from 192.168.1.100 with token=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9. Contact: admin@spaceteknopoli.vision\n"
        )

        diag_zip = tmp_root / "stv_diag_demo.zip"
        generator = DiagnosticBundleGenerator(sanitize_pii=True)
        manifest = generator.generate_bundle(
            output_zip_path=diag_zip,
            session_dir=logs_dir,
            profile_config={"profile": "robotics_rgbd", "target_fps": 30},
            calibration_report={"status": "VALID", "hfov_deg": 62.7},
        )

        print(f"\nGenerated Diagnostic Bundle: {manifest.archive_filename}")
        print(f"Bundle ID    : {manifest.bundle_id}")
        print(f"SHA-256      : {manifest.sha256_checksum[:16]}...")
        print(f"Total Files  : {len(manifest.sanitized_files)}")
        assert diag_zip.exists()
        assert len(manifest.sanitized_files) >= 5

        # 3. Verify PII Redaction inside ZIP
        with zipfile.ZipFile(diag_zip, "r") as zf:
            redacted_log = zf.read("logs/app.log").decode("utf-8")
            print(f"\nSanitized Log Snippet:\n{redacted_log.strip()}")
            assert "192.168.1.100" not in redacted_log
            assert "[REDACTED_IP]" in redacted_log
            assert "admin@spaceteknopoli.vision" not in redacted_log
            assert "[REDACTED_EMAIL]" in redacted_log
            assert "[REDACTED_TOKEN]" in redacted_log

    print("\n[STV Example 05] Successfully completed!")


if __name__ == "__main__":
    main()
