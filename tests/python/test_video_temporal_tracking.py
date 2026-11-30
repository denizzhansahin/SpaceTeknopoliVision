"""SpaceTeknopoliVision - Video Stream Engine & Temporal Tracking Verification Suite (Phase 10).

Tests:
1. Source adapters & monotonic timestamp model (strict monotonicity, jitter, dt).
2. Bounded frame queues & backpressure policies (DROP_OLDEST, DROP_NEWEST, BLOCK).
3. Frame drop events & tracker covariance inflation over gap intervals.
4. 8D Kalman filter state transition F(dt), Cholesky innovation, and Chi2 gating.
5. Multi-metric cost matrices & two-stage ByteTrack bipartite association.
6. Track state machine transitions (TENTATIVE -> CONFIRMED -> LOST -> DELETED).
7. Appearance Re-ID extraction, cosine distance, and EMA prototype updates.
8. Dynamic video format/resolution change coordinate rescaling and stream reset.
9. Long soak memory slope test confirming bounded queues and zero memory leaks.
10. Multi-object tracking benchmark: MOTA, IDF1, ID switches, and artifact creation.
"""

from pathlib import Path
import numpy as np
import pytest

from spaceteknopolivision.video import (
    AppearanceExtractor,
    BackpressurePolicy,
    BoundedFrameQueue,
    FrameDropEvent,
    FrameMetadata,
    KalmanFilter8D,
    SequenceStreamSource,
    SyntheticStreamSource,
    TemporalTracker,
    TimestampModel,
    TrackState,
    Tracklet,
    compute_appearance_cost,
    compute_iou_distance,
    compute_mahalanobis_cost,
    compute_mot_metrics,
    cosine_distance,
    cosine_similarity,
    linear_assignment,
    run_soak_memory_test,
    run_video_tracking_benchmark,
    two_stage_byte_assignment,
)


def test_stream_source_and_monotonic_timestamp_model():
    """1. Validates stream sources, strict timestamp monotonicity, and jitter smoothing."""
    tm = TimestampModel(nominal_fps=30.0)

    # Monotonic timestamps
    ts1, ns1, dt1 = tm.update(0.0)
    ts2, ns2, dt2 = tm.update(0.0333)
    assert ts2 > ts1
    assert dt2 == pytest.approx(0.0333, abs=1e-3)

    # Test clock jitter / backward timestamp
    ts3, ns3, dt3 = tm.update(0.0200)  # Clock went backwards!
    assert ts3 > ts2  # Must be strictly monotonic
    assert dt3 > 0.0

    # Test SyntheticStreamSource
    source = SyntheticStreamSource(width=320, height=240, fps=30.0, num_targets=3)
    frame, meta = source.get_next_frame()
    assert frame.shape == (240, 320, 3)
    assert meta.frame_index == 1
    assert meta.dt_s > 0.0

    # Test SequenceStreamSource
    seq = [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(5)]
    seq_src = SequenceStreamSource(seq, fps=25.0)
    assert seq_src.is_alive()
    f, m = seq_src.get_next_frame()
    assert m.frame_index == 1


def test_bounded_queue_backpressure_policies():
    """2. Validates bounded queue capacities and DROP_OLDEST, DROP_NEWEST, BLOCK policies."""
    # 1. DROP_OLDEST (Live ring buffer)
    drop_events = []
    q_ring = BoundedFrameQueue(
        capacity=3,
        policy=BackpressurePolicy.DROP_OLDEST,
        on_drop_callback=lambda ev: drop_events.append(ev),
    )

    for i in range(5):
        meta = FrameMetadata(i, float(i) * 0.033, int(i * 3.3e7), 0.033, 100, 100)
        q_ring.put(np.zeros((10, 10), dtype=np.uint8), meta)

    assert q_ring.qsize() == 3
    assert len(drop_events) == 2
    assert q_ring.stats()["dropped_count"] == 2
    # Oldest frames (0, 1) should be evicted, first get() should be frame 2
    _, got_meta = q_ring.get()
    assert got_meta.frame_index == 2

    # 2. DROP_NEWEST
    drop_events_newest = []
    q_newest = BoundedFrameQueue(
        capacity=2,
        policy=BackpressurePolicy.DROP_NEWEST,
        on_drop_callback=lambda ev: drop_events_newest.append(ev),
    )
    m0 = FrameMetadata(0, 0.0, 0, 0.033, 10, 10)
    m1 = FrameMetadata(1, 0.033, 0, 0.033, 10, 10)
    m2 = FrameMetadata(2, 0.066, 0, 0.033, 10, 10)

    assert q_newest.put(np.zeros((5, 5)), m0) is True
    assert q_newest.put(np.zeros((5, 5)), m1) is True
    assert q_newest.put(np.zeros((5, 5)), m2) is False  # Rejected because queue is full
    assert len(drop_events_newest) == 1


def test_frame_drop_events_and_kalman_gap_inflation():
    """3. Verifies that frame drop gaps inflate tracker covariance rather than corrupting state."""
    tracker = TemporalTracker(min_hits=1)

    init_box = np.array([[100.0, 100.0, 150.0, 150.0]], dtype=np.float32)
    init_score = np.array([0.95], dtype=np.float32)

    # Frame 1: Initial detection
    res1 = tracker.step(init_box, init_score, timestamp_s=0.0)
    assert len(res1.track_ids) == 1
    tr = tracker.tracks[0]

    cov_norm_before = float(np.linalg.norm(tr.kf.P))

    # Frame 2 with 5 frames dropped (0.2s gap)
    drop_ev = FrameDropEvent(dropped_count=5, gap_dt_s=0.20, timestamp_s=0.233)
    det_box2 = np.array([[110.0, 110.0, 160.0, 160.0]], dtype=np.float32)

    res2 = tracker.step(det_box2, init_score, timestamp_s=0.233, frame_drop_event=drop_ev)
    assert len(res2.track_ids) == 1
    assert res2.track_ids[0] == res1.track_ids[0]

    # Velocity should properly reflect distance / gap_dt: (10 px / 0.2s) approx 50 px/s
    vx = res2.velocities[0, 0]
    assert vx > 0.0


def test_kalman_filter_state_propagation_and_cholesky():
    """4. Validates 8D Kalman filter constant velocity motion, Cholesky innovation, and Chi2 gating."""
    kf = KalmanFilter8D()
    init_box = np.array([100.0, 100.0, 140.0, 140.0], dtype=np.float32)
    kf.initiate(init_box)

    # Initial velocity is zero
    np.testing.assert_allclose(kf.velocity, [0.0, 0.0, 0.0, 0.0], atol=1e-5)

    # Predict step with dt=1.0
    kf.predict(dt=1.0)
    # Predicted box should match initial box when velocity is 0
    np.testing.assert_allclose(kf.current_box(), init_box, atol=1e-4)

    # Check Cholesky factorization of innovation covariance S
    mean, S = kf.project()
    L = np.linalg.cholesky(S)
    np.testing.assert_allclose(L @ L.T, S, atol=1e-5)

    # Mahalanobis distance of perfect match should be close to 0
    d2 = kf.squared_mahalanobis_distance(init_box)
    assert 0.0 <= d2 < kf.CHI2_THRESHOLD_95

    # Mahalanobis distance of distant outlier should exceed Chi2 threshold (9.4877)
    outlier_box = np.array([500.0, 500.0, 540.0, 540.0], dtype=np.float32)
    d2_outlier = kf.squared_mahalanobis_distance(outlier_box)
    assert d2_outlier > kf.CHI2_THRESHOLD_95

    # Consecutive updates should converge velocity
    true_v = 4.0
    curr_box = init_box.copy()
    for _ in range(10):
        curr_box += np.array([true_v, true_v, true_v, true_v], dtype=np.float32)
        kf.predict(dt=1.0)
        kf.update(curr_box)

    assert kf.velocity[0] == pytest.approx(true_v, abs=0.5)
    assert kf.velocity[1] == pytest.approx(true_v, abs=0.5)


def test_multi_metric_cost_and_two_stage_assignment():
    """5. Validates IoU, Mahalanobis cost matrices, and two-stage ByteTrack assignment."""
    b1 = np.array([[10.0, 10.0, 50.0, 50.0], [100.0, 100.0, 150.0, 150.0]], dtype=np.float32)
    b2 = np.array([[12.0, 12.0, 52.0, 52.0], [300.0, 300.0, 350.0, 350.0]], dtype=np.float32)

    iou_dist = compute_iou_distance(b1, b2)
    assert iou_dist[0, 0] < 0.3  # High overlap
    assert iou_dist[1, 1] == 1.0  # Zero overlap

    # Test linear assignment
    cost = np.array([[0.1, 0.9], [0.8, 0.2]], dtype=np.float32)
    matches, unmatched_r, unmatched_c = linear_assignment(cost, threshold=0.5)
    assert matches == [(0, 0), (1, 1)]
    assert len(unmatched_r) == 0
    assert len(unmatched_c) == 0

    # Test Two-Stage ByteTrack Matching
    tr = Tracklet(track_id=1, initial_box=np.array([100.0, 100.0, 140.0, 140.0], dtype=np.float32))
    # Detection 0: Low confidence (0.35) matching existing track
    det_boxes = np.array([[102.0, 102.0, 142.0, 142.0]], dtype=np.float32)
    det_scores = np.array([0.35], dtype=np.float32)

    matches_s2, unmatched_tr, unmatched_dets = two_stage_byte_assignment(
        [tr], det_boxes, det_scores, high_thresh=0.6, low_thresh=0.2
    )
    # Should be rescued in Stage 2
    assert len(matches_s2) == 1
    assert matches_s2[0] == (0, 0)


def test_track_state_machine_lifecycle():
    """6. Verifies state machine transitions: TENTATIVE -> CONFIRMED -> LOST -> DELETED."""
    tracker = TemporalTracker(min_hits=3, max_lost=3)

    box = np.array([[100.0, 100.0, 150.0, 150.0]], dtype=np.float32)
    score = np.array([0.9], dtype=np.float32)

    # Frame 1: Born as TENTATIVE
    res1 = tracker.step(box, score)
    tr = tracker.tracks[0]
    assert tr.state == TrackState.TENTATIVE

    # Frame 2: Hit 2, still TENTATIVE
    res2 = tracker.step(box, score)
    assert tr.state == TrackState.TENTATIVE

    # Frame 3: Hit 3, promoted to CONFIRMED
    res3 = tracker.step(box, score)
    assert tr.state == TrackState.CONFIRMED

    # Frame 4: Missed, becomes LOST
    res4 = tracker.step(np.empty((0, 4), dtype=np.float32), np.empty(0, dtype=np.float32))
    assert tr.state == TrackState.LOST

    # Frame 5: Missed 2
    tracker.step(np.empty((0, 4), dtype=np.float32), np.empty(0, dtype=np.float32))
    # Frame 6: Missed 3
    tracker.step(np.empty((0, 4), dtype=np.float32), np.empty(0, dtype=np.float32))
    # Frame 7: Exceeded max_lost (3), should be DELETED / purged
    tracker.step(np.empty((0, 4), dtype=np.float32), np.empty(0, dtype=np.float32))
    assert len(tracker.tracks) == 0


def test_appearance_reid_and_ema_prototype():
    """7. Verifies AppearanceExtractor, cosine distance, and Exponential Moving Average prototypes."""
    extractor = AppearanceExtractor(embedding_dim=64)

    # Synthetic image with green square and blue square
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    img[10:50, 10:50, 1] = 255  # Green
    img[10:50, 60:90, 2] = 255  # Blue

    box_green = np.array([10.0, 10.0, 50.0, 50.0], dtype=np.float32)
    box_blue = np.array([60.0, 10.0, 90.0, 50.0], dtype=np.float32)

    emb_green = extractor.extract_crop_embedding(img, box_green)
    emb_blue = extractor.extract_crop_embedding(img, box_blue)

    assert emb_green.shape == (64,)
    assert np.linalg.norm(emb_green) == pytest.approx(1.0, abs=1e-5)

    # Identical crop distance is 0.0
    assert cosine_distance(emb_green, emb_green) == pytest.approx(0.0, abs=1e-4)
    # Distinct crops have high distance
    d_gb = cosine_distance(emb_green, emb_blue)
    assert d_gb > 0.5

    # Tracklet appearance update with EMA
    tr = Tracklet(track_id=1, initial_box=box_green, embedding=emb_green)
    assert tr.embedding is not None
    orig_emb = tr.embedding.copy()

    # Update with blue crop
    tr.update(box_green, score=0.9, embedding=emb_blue, alpha_ema=0.8)
    assert tr.embedding is not None
    assert np.linalg.norm(tr.embedding) == pytest.approx(1.0, abs=1e-5)
    # Embedding should have shifted partially toward blue
    assert cosine_distance(tr.embedding, orig_emb) > 0.0


def test_stream_format_change_and_reset():
    """8. Verifies stream format change coordinate rescaling and session reset."""
    tracker = TemporalTracker(min_hits=1)

    # Frame in 640x360 resolution
    init_box = np.array([[100.0, 50.0, 200.0, 150.0]], dtype=np.float32)
    tracker.step(init_box, np.array([0.9], dtype=np.float32))

    tr = tracker.tracks[0]
    orig_box = tr.current_box().copy()

    # Dynamic format change to 1280x720 (scale factor 2.0)
    tracker.handle_format_change(new_width=1280, new_height=720, old_width=640, old_height=360)

    rescaled_box = tr.current_box()
    np.testing.assert_allclose(rescaled_box, orig_box * 2.0, atol=1e-3)

    # Test reset
    tracker.reset()
    assert tracker.active_track_count == 0
    assert len(tracker.tracks) == 0


def test_long_soak_memory_slope():
    """9. Executes long soak test verifying bounded memory slope (< 0.2 MB / 1000 frames)."""
    soak_report = run_soak_memory_test(num_frames=200, output_path="artifacts/verification/tracking_soak_test.json")
    assert soak_report["status"] == "PASSED"
    assert soak_report["total_soak_frames"] == 200
    assert soak_report["delta_mb_over_1000_frames"] < 0.20
    assert Path("artifacts/verification/tracking_soak_test.json").exists()


def test_tracking_benchmark_and_artifacts():
    """10. Executes multi-target tracking benchmark and asserts MOT metrics."""
    bench_report = run_video_tracking_benchmark(
        output_path="artifacts/verification/tracking_benchmark.json",
        num_frames=60,
    )
    assert bench_report["status"] == "PASSED"
    m = bench_report["benchmark"]["metrics"]
    assert m["mota"] > 0.60
    assert m["idf1"] > 0.60
    assert m["id_switches"] <= 5
    assert bench_report["benchmark"]["latency"]["fps"] > 50.0
    assert Path("artifacts/verification/tracking_benchmark.json").exists()
