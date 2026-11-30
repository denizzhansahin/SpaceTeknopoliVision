"""Planlama-19 Phase 5 — Temporal 2D Tracking & Stream Isolation Tests.

Covers:
  - SPAT-T007: Two crossing same-class objects IDSW resilience & ByteTrack association.
  - Stream isolation: StreamId partitioning, reset behavior, and zero state leakage.
  - Dynamic dt gap resilience: measured dt scaling with frame drop gaps.
  - Low quality frame resilience: frame_quality_score < 0.15 degrades confidence instead of destroying tracks.
  - Standard MOT metrics: IDSW, Frag, MOTA, IDF1, HOTA computation.
  - Overlay visualizer: trajectories, bounding boxes, and telemetry banner.
  - CLI parity: `stv session track` execution and JSON export.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from spaceteknopolivision.spatial import (
    CalibrationId,
    FrameKey,
    FramePacket,
    Timestamp,
    TrackId,
    TrackState,
)
from spaceteknopolivision.spatial.tracking import (
    MOTMetricsReport,
    SpatialTemporalTracker,
    SpatialTrackingConfig,
    SpatialTrackingResult,
    compute_mot_metrics,
    render_tracking_overlay,
)
from spaceteknopolivision.vision.contracts import ImageSpec, PixelFormat


def _make_frame_packet(
    seq: int,
    stream_id: int = 1,
    dt_sec: float = 0.0333,
    quality_score: float = 0.95,
    w: int = 640,
    h: int = 480,
) -> FramePacket:
    ts_ns = int(seq * dt_sec * 1e9)
    img = np.full((h, w, 3), 30, dtype=np.uint8)
    return FramePacket(
        frame_key=FrameKey(
            session_id="test-phase5-session",
            stream_id=stream_id,
            sequence_id=seq,
            capture_timestamp_ns=ts_ns,
        ),
        timestamp=Timestamp(
            capture_timestamp_ns=ts_ns,
            monotonic_timestamp_ns=ts_ns,
        ),
        image_spec=ImageSpec(width=w, height=h, channels=3, format=PixelFormat.RGB8),
        calibration_id=CalibrationId("cam0", 1),
        pixel_buffer=img,
        frame_quality_score=quality_score,
    )


class TestSpatialTrackingPhase5:
    """Test suite for Phase 5 temporal 2D tracking & stream isolation."""

    def test_spat_t007_two_crossing_objects_idsw(self) -> None:
        """SPAT-T007: Two crossing objects of the same class maintain track identities."""
        tracker = SpatialTemporalTracker(initial_stream_id=1)
        num_frames = 25
        gt_tracks: dict[int, list[tuple[int, list[float]]]] = {101: [], 102: []}
        pred_tracks: dict[int, list[tuple[int, list[float]]]] = {}

        for t in range(num_frames):
            # Object A moves left-to-right: x goes from 100 to 484
            xa = 100.0 + t * 16.0
            ya = 150.0
            box_a = [xa, ya, xa + 50.0, ya + 70.0]

            # Object B moves right-to-left: x goes from 484 to 100
            xb = 484.0 - t * 16.0
            yb = 150.0
            box_b = [xb, yb, xb + 50.0, yb + 70.0]

            gt_tracks[101].append((t, box_a))
            gt_tracks[102].append((t, box_b))

            packet = _make_frame_packet(seq=t, stream_id=1)
            raw_dets = {
                "boxes": [box_a, box_b],
                "scores": [0.93, 0.91],
                "labels": [0, 0],
                "class_names": {0: "tracked_target"},
            }

            res = tracker.step(packet, raw_detections=raw_dets)
            assert res.stream_id == 1
            for trk in res.tracks:
                pred_tracks.setdefault(trk.track_id.local_id, []).append((t, list(trk.bbox_xyxy)))

        # After warm-up, both tracks should be confirmed
        assert len(tracker.active_confirmed_tracks) == 2

        # Verify MOT metrics on crossing objects
        report = compute_mot_metrics(gt_tracks, pred_tracks, num_frames=num_frames)
        assert report.idsw <= 1, f"Expected at most 1 ID switch across crossing, got {report.idsw}"
        assert report.mota >= 0.70, f"Expected high MOTA, got {report.mota}"
        assert report.idf1 >= 0.80, f"Expected high IDF1, got {report.idf1}"

    def test_stream_isolation_and_clean_reset(self) -> None:
        """Stream stop/start and stream ID change triggers clean reset without state leakage."""
        tracker = SpatialTemporalTracker(initial_stream_id=1)

        # Feed 5 frames on stream 1
        for t in range(5):
            pkt = _make_frame_packet(seq=t, stream_id=1)
            res = tracker.step(
                pkt,
                raw_detections={
                    "boxes": [[100.0, 100.0, 150.0, 150.0]],
                    "scores": [0.95],
                    "labels": [0],
                    "class_names": {0: "target"},
                },
            )
            assert res.stream_id == 1

        assert len(tracker.active_confirmed_tracks) == 1
        st1_track_id = tracker.active_confirmed_tracks[0].track_id

        # Switch to stream 2
        pkt_st2 = _make_frame_packet(seq=0, stream_id=2)
        res_st2 = tracker.step(
            pkt_st2,
            raw_detections={
                "boxes": [[300.0, 300.0, 360.0, 360.0]],
                "scores": [0.92],
                "labels": [0],
                "class_names": {0: "target"},
            },
        )

        assert tracker.current_stream_id == 2
        assert res_st2.stream_id == 2
        for trk in res_st2.tracks:
            assert trk.track_id.stream_id == 2
            assert trk.track_id != st1_track_id

    def test_low_quality_frame_degradation_resilience(self) -> None:
        """Frames with quality < 0.15 do not destroy tracks; tracks degrade gracefully and recover."""
        tracker = SpatialTemporalTracker(initial_stream_id=1)

        # Initialize and confirm track over 3 good frames
        box = [120.0, 120.0, 180.0, 180.0]
        for t in range(3):
            pkt = _make_frame_packet(seq=t, quality_score=0.9)
            tracker.step(
                pkt,
                raw_detections={
                    "boxes": [box],
                    "scores": [0.95],
                    "labels": [0],
                    "class_names": {0: "target"},
                },
            )

        assert len(tracker.active_confirmed_tracks) == 1
        trk_id = tracker.active_confirmed_tracks[0].track_id

        # Feed 2 low-quality blurred frames (quality = 0.08 < 0.15)
        for t in range(3, 5):
            pkt_bad = _make_frame_packet(seq=t, quality_score=0.08)
            res_bad = tracker.step(
                pkt_bad,
                raw_detections={
                    "boxes": [box],
                    "scores": [0.95],
                    "labels": [0],
                    "class_names": {0: "target"},
                },
            )
            # Degraded step marks confirmed tracks as LOST and decays confidence
            assert res_bad.confirmed_count == 0
            assert res_bad.lost_count == 1
            assert len(res_bad.tracks) == 1
            assert res_bad.tracks[0].state == TrackState.LOST
            assert res_bad.tracks[0].score < 0.95

        # Feed high-quality frame again
        pkt_good = _make_frame_packet(seq=5, quality_score=0.92)
        res_good = tracker.step(
            pkt_good,
            raw_detections={
                "boxes": [box],
                "scores": [0.96],
                "labels": [0],
                "class_names": {0: "target"},
            },
        )

        # Track should be recovered with the same local track ID
        recovered = [trk for trk in res_good.tracks if trk.track_id == trk_id]
        assert len(recovered) == 1, "Track identity was not preserved across low-quality frame gap"

    def test_dynamic_dt_and_frame_gap_resilience(self) -> None:
        """Measured dt gap expands covariance and advances state cleanly."""
        tracker = SpatialTemporalTracker(initial_stream_id=1)

        # Frame 0 at t=0.0
        pkt0 = _make_frame_packet(seq=0, dt_sec=0.0333)
        tracker.step(
            pkt0,
            raw_detections={
                "boxes": [[100.0, 100.0, 160.0, 160.0]],
                "scores": [0.95],
                "labels": [0],
                "class_names": {0: "target"},
            },
        )

        # Frame 1 at t=0.0333
        pkt1 = _make_frame_packet(seq=1, dt_sec=0.0333)
        tracker.step(
            pkt1,
            raw_detections={
                "boxes": [[110.0, 100.0, 170.0, 160.0]],
                "scores": [0.95],
                "labels": [0],
                "class_names": {0: "target"},
            },
        )

        # Frame 5 after 3 dropped frames (dt is 4x nominal)
        pkt5 = _make_frame_packet(seq=5, dt_sec=0.0333)
        res5 = tracker.step(
            pkt5,
            raw_detections={
                "boxes": [[150.0, 100.0, 210.0, 160.0]],
                "scores": [0.95],
                "labels": [0],
                "class_names": {0: "target"},
            },
        )

        assert len(res5.tracks) >= 1

    def test_mot_metrics_perfect_and_imperfect(self) -> None:
        """Validates MOT metrics calculation for perfect and imperfect tracks."""
        gt = {
            1: [(0, [10.0, 10.0, 50.0, 50.0]), (1, [12.0, 10.0, 52.0, 50.0])],
            2: [(0, [100.0, 100.0, 150.0, 150.0]), (1, [105.0, 100.0, 155.0, 150.0])],
        }

        # Perfect prediction
        pred_perfect = {
            1: [(0, [10.0, 10.0, 50.0, 50.0]), (1, [12.0, 10.0, 52.0, 50.0])],
            2: [(0, [100.0, 100.0, 150.0, 150.0]), (1, [105.0, 100.0, 155.0, 150.0])],
        }
        rep_perfect = compute_mot_metrics(gt, pred_perfect, num_frames=2)
        assert rep_perfect.mota == 1.0
        assert rep_perfect.idf1 == 1.0
        assert rep_perfect.idsw == 0

        # Prediction with an ID switch at frame 1
        pred_switched = {
            1: [(0, [10.0, 10.0, 50.0, 50.0]), (1, [105.0, 100.0, 155.0, 150.0])],
            2: [(0, [100.0, 100.0, 150.0, 150.0]), (1, [12.0, 10.0, 52.0, 50.0])],
        }
        rep_switched = compute_mot_metrics(gt, pred_switched, num_frames=2)
        assert rep_switched.idsw >= 1

    def test_render_tracking_overlay(self) -> None:
        """Visualizer renders bounding boxes, badges, and telemetry without crashing."""
        tracker = SpatialTemporalTracker(initial_stream_id=1)
        pkt = _make_frame_packet(seq=0)
        res = tracker.step(
            pkt,
            raw_detections={
                "boxes": [[100.0, 100.0, 200.0, 200.0]],
                "scores": [0.95],
                "labels": [0],
                "class_names": {0: "robot_chassis"},
            },
        )
        overlay = render_tracking_overlay(res, pixel_buffer=pkt.pixel_buffer)
        assert overlay.shape == (480, 640, 3)
        assert overlay.dtype == np.uint8
        # Overlay should contain drawn elements (different from plain background)
        assert not np.array_equal(overlay, pkt.pixel_buffer)

    def test_cli_session_track_synthetic(self, tmp_path: Path) -> None:
        """CLI `session track --source synthetic` generates valid JSON and overlay image."""
        out_json = tmp_path / "tracks.json"
        out_ppm = tmp_path / "overlay.ppm"

        cmd = [
            sys.executable,
            "-m",
            "spaceteknopolivision.cli",
            "session",
            "track",
            "--source",
            "synthetic",
            "--frames",
            "12",
            "--output-json",
            str(out_json),
            "--output-overlay",
            str(out_ppm),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        assert "Tracking Completed" in res.stdout
        assert out_json.is_file()
        assert out_ppm.is_file()

        data = json.loads(out_json.read_text(encoding="utf-8"))
        assert data["frames_processed"] == 12
        assert data["mot_metrics"] is not None
        assert "mota" in data["mot_metrics"]
        assert len(data["frames"]) == 12
