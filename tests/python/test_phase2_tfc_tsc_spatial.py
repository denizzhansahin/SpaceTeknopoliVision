"""
Unit and integration tests for Planlama-21 Faz 2 (TFC, TSC, Spatial Entity Memory, Coordinator).
"""

import math
import os
import tempfile
import time
import pytest
import numpy as np

from spaceteknopolivision.contracts.temporal_memory import (
    Box2D,
    CacheStatus,
    EntityObservation,
    FeatureCacheKey,
    FrameContext,
    Point3D,
    TrackStatus,
    Transform3D,
)
from spaceteknopolivision.memory import (
    InMemoryPersistenceAdapter,
    JsonlPersistenceAdapter,
    MemoryConfig,
    MockTemporalReuseAdapter,
    SimpleFeaturePayload,
    SpatialEntityMemory,
    TemporalFeatureCache,
    TemporalMemoryCoordinator,
    TemporalStateCache,
)
from spaceteknopolivision.sdk import PipelineConfig, STVEngine, STVPipeline


def test_tfc_lru_and_capacity():
    tfc = TemporalFeatureCache(max_bytes=1000, max_entries=2, ttl_ms=1000)

    key1 = FeatureCacheKey("cam0", "s1", "m1", "p1", "r1", 640, 480, 1)
    key2 = FeatureCacheKey("cam0", "s1", "m1", "p1", "r1", 640, 480, 2)
    key3 = FeatureCacheKey("cam0", "s1", "m1", "p1", "r1", 640, 480, 3)

    p1 = SimpleFeaturePayload(b"A" * 300)
    p2 = SimpleFeaturePayload(b"B" * 300)
    p3 = SimpleFeaturePayload(b"C" * 300)

    assert tfc.insert(key1, p1) is True
    assert tfc.insert(key2, p2) is True
    assert tfc.entry_count == 2

    # Access key1 to make key2 LRU
    res1 = tfc.lookup(key1)
    assert res1.status == CacheStatus.Hit

    # Insert key3 -> key2 evicted
    assert tfc.insert(key3, p3) is True
    assert tfc.entry_count == 2

    res2 = tfc.lookup(key2)
    assert res2.status == CacheStatus.Miss

    res3 = tfc.lookup(key3)
    assert res3.status == CacheStatus.Hit

    tel = tfc.telemetry()
    assert tel.hit == 2
    assert tel.evictions == 1


def test_tfc_ttl_and_invalidation():
    tfc = TemporalFeatureCache(max_bytes=5000, max_entries=5, ttl_ms=30)
    key = FeatureCacheKey("cam_stream", "s1", "m1", "p1", "r1", 640, 480, 10)
    p = SimpleFeaturePayload(b"xyz" * 50)

    assert tfc.insert(key, p) is True
    time.sleep(0.05)  # 50 ms > 30 ms TTL

    res = tfc.lookup(key)
    assert res.status == CacheStatus.Invalidated
    assert tfc.entry_count == 0

    # Stream invalidation
    assert tfc.insert(key, p) is True
    tfc.invalidate_stream("cam_stream", "Reset")
    assert tfc.entry_count == 0


def test_mock_temporal_reuse_adapter():
    adapter = MockTemporalReuseAdapter("model_stv_v1", supports_reuse=True, max_dt_ns=100_000_000)
    assert adapter.supports_temporal_reuse() is True
    assert adapter.fingerprint == "model_stv_v1"

    f1 = FrameContext("cam0", "s1", 1, 1_000_000_000, 640, 480, "model_stv_v1", "p1")
    f2 = FrameContext("cam0", "s1", 2, 1_040_000_000, 640, 480, "model_stv_v1", "p1")  # 40 ms later
    f3 = FrameContext("cam0", "s1", 3, 1_200_000_000, 640, 480, "model_stv_v1", "p1")  # 200 ms later
    f4 = FrameContext("cam1", "s1", 4, 1_040_000_000, 640, 480, "model_stv_v1", "p1")  # diff stream

    assert adapter.can_reuse(f1, f2) is True
    assert adapter.can_reuse(f1, f3) is False
    assert adapter.can_reuse(f1, f4) is False

    adapter.set_supports_reuse(False)
    assert adapter.can_reuse(f1, f2) is False


def test_tsc_lifecycle_and_velocity():
    tsc = TemporalStateCache(min_hits_to_confirm=2, max_missed_frames=2, iou_match_threshold=0.3)

    f1 = FrameContext("cam0", "s1", 1, 1_000_000_000, 640, 480, "m1", "p1")
    dets1 = [Box2D(100.0, 100.0, 50.0, 50.0)]

    tsc.begin_frame(f1)
    tsc.update(f1, dets1)

    assert tsc.active_track_count == 1
    tracks1 = tsc.get_all_tracks()
    assert len(tracks1) == 1
    assert tracks1[0].status == TrackStatus.Tentative

    # Frame 2: 100 ms later, moved by 10 px
    f2 = FrameContext("cam0", "s1", 2, 1_100_000_000, 640, 480, "m1", "p1")
    dets2 = [Box2D(110.0, 100.0, 50.0, 50.0)]

    tsc.begin_frame(f2)
    tsc.update(f2, dets2)

    tracks2 = tsc.get_all_tracks()
    assert len(tracks2) == 1
    assert tracks2[0].status == TrackStatus.Confirmed
    assert tracks2[0].vx > 0.0

    # Frame 3: no detections -> Lost
    f3 = FrameContext("cam0", "s1", 3, 1_200_000_000, 640, 480, "m1", "p1")
    tsc.begin_frame(f3)
    tsc.update(f3, [])
    assert tsc.lost_track_count == 1

    # Frames 4 & 5 -> Removed
    f4 = FrameContext("cam0", "s1", 4, 1_300_000_000, 640, 480, "m1", "p1")
    f5 = FrameContext("cam0", "s1", 5, 1_400_000_000, 640, 480, "m1", "p1")
    tsc.begin_frame(f4)
    tsc.update(f4, [])
    tsc.begin_frame(f5)
    tsc.update(f5, [])

    assert tsc.active_track_count == 0
    assert tsc.lost_track_count == 0


def test_tsc_ambiguity_margin():
    tsc = TemporalStateCache(association_ambiguity_margin=0.25, iou_match_threshold=0.2)

    f1 = FrameContext("cam0", "s1", 1, 1_000_000_000, 640, 480, "m1", "p1")
    dets1 = [
        Box2D(100.0, 100.0, 50.0, 50.0),
        Box2D(104.0, 100.0, 50.0, 50.0),
    ]
    tsc.begin_frame(f1)
    tsc.update(f1, dets1)

    f2 = FrameContext("cam0", "s1", 2, 1_033_000_000, 640, 480, "m1", "p1")
    dets2 = [Box2D(102.0, 100.0, 50.0, 50.0)]
    tsc.begin_frame(f2)
    tsc.update(f2, dets2)

    assert tsc.ambiguous_match_count > 0


def test_spatial_entity_memory_transform_and_covariance():
    mem = SpatialEntityMemory(spatial_dist_threshold_m=0.8, min_association_score=0.5)

    # Pure translation tf: tx=1.0, ty=2.0, tz=3.0
    tf = Transform3D(
        target_frame="map",
        source_frame="camera_optical_frame",
        timestamp_ns=1000,
        matrix=[
            1.0, 0.0, 0.0, 1.0,
            0.0, 1.0, 0.0, 2.0,
            0.0, 0.0, 1.0, 3.0,
            0.0, 0.0, 0.0, 1.0,
        ],
    )

    obs = EntityObservation(
        observation_id="obs_01",
        stream_id="cam0",
        track_id="trk_1",
        class_label="lander",
        detector_score=0.92,
        position=Point3D(0.5, 0.2, 1.0, "camera_optical_frame", 1000),
    )

    result_obs = mem.observe(obs, transform=tf)
    assert mem.entity_count == 1
    assert result_obs.position is not None
    assert math.isclose(result_obs.position.x, 1.5, abs_tol=1e-4)
    assert math.isclose(result_obs.position.y, 2.2, abs_tol=1e-4)
    assert math.isclose(result_obs.position.z, 4.0, abs_tol=1e-4)


def test_spatial_entity_memory_ambiguity_gate():
    mem = SpatialEntityMemory(
        spatial_dist_threshold_m=0.5,
        ambiguity_margin=0.20,
        min_association_score=0.30,
    )

    obs1 = EntityObservation(
        observation_id="obs_1",
        stream_id="cam0",
        track_id="trk_1",
        class_label="box",
        detector_score=0.9,
        position=Point3D(0.0, 0.0, 2.0, "map", 1000),
    )
    mem.observe(obs1)

    # obs2 is 0.8m away (> 0.5m threshold) -> spawns entity 2
    obs2 = EntityObservation(
        observation_id="obs_2",
        stream_id="cam0",
        track_id="trk_2",
        class_label="box",
        detector_score=0.9,
        position=Point3D(0.8, 0.0, 2.0, "map", 1000),
    )
    mem.observe(obs2)
    assert mem.entity_count == 2

    # obs3 is at 0.4m from both -> ambiguity triggered
    obs3 = EntityObservation(
        observation_id="obs_3",
        stream_id="cam0",
        track_id="trk_3",
        class_label="box",
        detector_score=0.9,
        position=Point3D(0.4, 0.0, 2.0, "map", 1000),
    )
    res3 = mem.observe(obs3)
    assert mem.ambiguous_association_count > 0
    assert res3.association_ambiguous is True


def test_jsonl_persistence_adapter():
    with tempfile.TemporaryDirectory() as tmpdir:
        p_path = os.path.join(tmpdir, "test_persist.jsonl")
        adapter = JsonlPersistenceAdapter(p_path)

        obs = EntityObservation(
            observation_id="obs_test_1",
            stream_id="cam_stream",
            track_id="trk_99",
            entity_id="ent_99",
            class_label="habitat",
            detector_score=0.89,
            position=Point3D(1.0, 2.0, 3.0, "map", 987654321),
            association_ambiguous=False,
        )

        assert adapter.write_observation(obs) is True
        loaded = adapter.load_all()
        assert len(loaded) == 1
        assert loaded[0].observation_id == "obs_test_1"
        assert loaded[0].entity_id == "ent_99"
        assert loaded[0].position.x == 1.0


def test_temporal_memory_coordinator_process_frame_and_telemetry():
    cfg = MemoryConfig(max_memory_mb=10, ambiguity_margin=0.08)
    coord = TemporalMemoryCoordinator(cfg)

    ctx1 = FrameContext("stream_alpha", "sess", 1, 1_000_000_000, 640, 480, "m1", "p1")
    dets = [{"bbox_xyxy": [10.0, 10.0, 60.0, 60.0], "score": 0.85, "class_name": "rover", "class_id": 1}]

    class DummyResult:
        orig_img = np.zeros((480, 640, 3), dtype=np.uint8)
        detections = []
        map_revision = 1

    r = DummyResult()
    report = coord.process_frame(r, ctx1)
    assert report["stream_id"] == "stream_alpha"
    assert "telemetry" in report

    tel = coord.telemetry_report()
    assert "stv_tfc_hit_total" in tel
    assert "stv_tsc_active_tracks" in tel
    assert "stv_spatial_entities" in tel
    assert "stv_budget_evictions_total" in tel


def test_stvpipeline_with_memory_coordinator():
    engine = STVEngine()
    cfg = PipelineConfig(
        tasks=["detect"],
        robotic_ai=False,
        memory_config=MemoryConfig(
            temporal_feature_cache=False,
            temporal_state_cache=True,
            spatial_entity_memory=True,
            max_memory_mb=256,
        ),
    )

    img = np.zeros((640, 640, 3), dtype=np.uint8)
    with STVPipeline(engine, cfg) as pipeline:
        res = pipeline.infer(img)
        assert hasattr(res, "frame_context")
        assert res.frame_context is not None
        assert res.frame_context.sequence >= 1
        assert pipeline.memory_coordinator is not None
        tel = pipeline.memory_coordinator.telemetry_report()
        assert "stv_tsc_active_tracks" in tel
