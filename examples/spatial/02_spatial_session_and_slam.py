#!/usr/bin/env python3
"""Example 02: Spatial Session Recording, Replay, and Odometry Tracking.

Phase 23 Public API Example.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
import numpy as np

from spaceteknopolivision.spatial.io import LiveCameraFrameSource
from spaceteknopolivision.spatial.session import SpatialSession, SpatialSessionConfig
from spaceteknopolivision.spatial.slam import FeatureVisualOdometry, VisualOdometryConfig


def main() -> None:
    print("[STV Example 02] Running Spatial Session & Visual Odometry Tracking...")

    with tempfile.TemporaryDirectory() as tmp_dir:
        sess_dir = Path(tmp_dir) / "demo_session"
        source = LiveCameraFrameSource(
            session_id="ex02_session",
            width=160,
            height=120,
            fps=30,
            max_frames=10,
            uri="synthetic://quickstart_cam",
        )

        cfg = SpatialSessionConfig(
            session_id="ex02_session",
            recording_dir=sess_dir,
        )

        session = SpatialSession(source=source, config=cfg)
        session.start()

        tracker = FeatureVisualOdometry()

        for i in range(10):
            update = session.step()
            packet = update.packet
            if packet is None:
                break
            # Estimate metric camera pose
            pose_est = tracker.process_frame(packet)
            if i % 3 == 0:
                trans = pose_est.T_world_from_camera.translation
                print(f"Frame {i:02d} | Pose Translation: x={trans[0]:.3f}, "
                      f"y={trans[1]:.3f}, z={trans[2]:.3f} | "
                      f"Status: {pose_est.tracking_status.value}")

        session.finalize()
        print(f"\nSession saved to : {sess_dir}")
        assert sess_dir.exists()

    print("[STV Example 02] Successfully completed!")


if __name__ == "__main__":
    main()
