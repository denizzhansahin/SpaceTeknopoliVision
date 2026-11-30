# tests/python/test_temporal_tracker.py
"""
SpaceTeknopoliVision (STV) - Verification Suite for Temporal 8D Kalman Tracker,
LAPJV Occlusion Recovery, and Frame-Skipping Optical Flow Propagation.
"""

import numpy as np
import pytest
from stv_net.tracker.temporal_tracker import STVTemporalTracker, STVTrack


def test_kalman_kinematic_convergence():
    """
    Quality Gate: Verify that 8D Kalman filter converges onto the true physical velocity
    (vx=4.0, vy=2.0 px/frame) within 8 frames.
    """
    tracker = STVTemporalTracker(high_thresh=0.45, min_hits=2)

    true_vx = 4.0
    true_vy = 2.0
    x1, y1, x2, y2 = 100.0, 100.0, 150.0, 150.0

    for step in range(8):
        boxes = np.array([[x1, y1, x2, y2]], dtype=np.float32)
        scores = np.array([0.90], dtype=np.float32)
        classes = np.array([0], dtype=np.int64)

        active = tracker.update(boxes, scores, classes)
        x1 += true_vx
        y1 += true_vy
        x2 += true_vx
        y2 += true_vy

    assert len(active) == 1
    est_vx, est_vy = active[0].velocity
    assert abs(est_vx - true_vx) < 0.6, f"Estimated vx {est_vx} should match {true_vx}"
    assert abs(est_vy - true_vy) < 0.6, f"Estimated vy {est_vy} should match {true_vy}"


def test_twostage_occlusion_recovery_and_id_retention():
    """
    Quality Gate: Verify Stage-2 LAPJV association recovers an occluded object
    whose detection score plummets to 0.22, without switching or losing track_id.
    """
    tracker = STVTemporalTracker(high_thresh=0.45, low_thresh=0.15, min_hits=2)

    # Frame 1: High confidence detection
    tracker.update(np.array([[200, 200, 260, 260]]), np.array([0.88]), np.array([1]))
    # Frame 2: Confirmed track
    active2 = tracker.update(np.array([[203, 202, 263, 262]]), np.array([0.91]), np.array([1]))
    assert len(active2) == 1
    original_id = active2[0].track_id

    # Frame 3: Severe occlusion (Score plummets to 0.22, below high_thresh)
    active3 = tracker.update(np.array([[206, 204, 266, 264]]), np.array([0.22]), np.array([1]))

    assert len(active3) == 1
    assert active3[0].track_id == original_id, "Track ID must remain identical during occlusion"


def test_frame_skipping_inference_protocol():
    """
    Quality Gate: Verify frame-skipping logic (skip_interval=3).
    Intermediate frames bypass the detector and propagate tracks using optical flow & velocity.
    """
    tracker = STVTemporalTracker(skip_interval=3, min_hits=1)

    # Frame 0: Detector runs
    assert tracker.should_run_detector() is True
    boxes = np.array([[50, 50, 90, 90]], dtype=np.float32)
    tracker.update(boxes, np.array([0.95]), np.array([0]))

    # Frame 1: Intermediate frame -> Skip detector!
    assert tracker.should_run_detector() is False
    active1 = tracker.step_without_detector()
    assert len(active1) == 1

    # Frame 2: Intermediate frame -> Skip detector!
    assert tracker.should_run_detector() is False
    active2 = tracker.step_without_detector()
    assert len(active2) == 1

    # Frame 3: Keyframe -> Detector runs again!
    assert tracker.should_run_detector() is True
    boxes_next = np.array([[56, 56, 96, 96]], dtype=np.float32)
    active3 = tracker.update(boxes_next, np.array([0.90]), np.array([0]))
    assert len(active3) == 1


def test_sparse_lk_shift_estimation():
    """
    Quality Gate: Verify camera ego-motion vector estimation via Structure Tensor.
    """
    H, W = 64, 64
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)

    # 2D Gaussian feature (avoids 1D aperture degeneracy)
    shift_x, shift_y = 1.5, 1.0
    prev = np.exp(-((x - 32.0) ** 2 + (y - 32.0) ** 2) / 64.0).astype(np.float32)
    curr = np.exp(-((x - (32.0 + shift_x)) ** 2 + (y - (32.0 + shift_y)) ** 2) / 64.0).astype(np.float32)

    vx, vy = STVTemporalTracker.estimate_sparse_lk_shift(prev, curr)
    assert abs(vx - shift_x) < 0.25
    assert abs(vy - shift_y) < 0.25


def test_polygon_propagation_on_skipped_frames():
    """
    Quality Gate: Verify segmentation polygon vertices are propagated on skipped frames.
    """
    tracker = STVTemporalTracker(skip_interval=2, min_hits=1)

    poly = np.array([[10.0, 10.0], [20.0, 10.0], [20.0, 20.0], [10.0, 20.0]], dtype=np.float32)
    boxes = np.array([[10, 10, 20, 20]], dtype=np.float32)

    # Initial frame
    tracker.update(boxes, np.array([0.90]), np.array([0]), polygons=[poly])

    # Second frame (simulated motion)
    active = tracker.step_without_detector()
    assert len(active) == 1
    assert active[0].polygon is not None
    assert active[0].polygon.shape == (4, 2)
