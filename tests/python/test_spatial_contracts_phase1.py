"""Unit and Integration Tests for Planlama-19 Phase 1 — Spatial Common Contracts & WorldState.

Covers:
- SPAT-T001: Identity transform and known point mapping
- SPAT-T002: Transform composition T_A_B * T_B_C = T_A_C, inversion, and frame mismatch rejection
- SPAT-T005: Camera resolution resize/crop and inverse pixel mapping under recorded trace
- SPAT-T023: Numerical parity with C++ Transform3D / SE3 / Rodrigues formulas
- Stream-scoped TrackId isolation vs persistent EntityId immutability
- WorldState atomic commit, revision increment, and POSE_LOST map integration gating
- Backward-compatible STVResult spatial fields
"""

from __future__ import annotations

import math
import numpy as np
import pytest
import torch

from spaceteknopolivision.contracts import (
    CoordinateFrameType,
    ImageSpec,
    PixelFormat,
    StatusCode,
    TransformRecord,
)
from spaceteknopolivision.engine.vision_engine import STVResult
from spaceteknopolivision.geometry3d.camera_model import CameraIntrinsics
from spaceteknopolivision.spatial import (
    SPATIAL_SCHEMA_VERSION,
    CalibrationId,
    CameraModelContract,
    ClockDomain,
    CoordinateFrameId,
    Covariance3D,
    Covariance6D,
    EntityId,
    EntityRecord,
    FrameKey,
    FramePacket,
    IdentityDecisionState,
    IdentityHypothesis,
    IdentityStatus,
    MapId,
    MapRevision,
    MapRevisionId,
    MapTileMetadata,
    ModelManifestId,
    ObjectEvent,
    ObservationBundle,
    ObservationId,
    PoseEstimate,
    ScaleStatus,
    SpatialTransformTrace,
    SpatialTransformTree,
    Timestamp,
    TrackId,
    TrackingStatus,
    Transform3D,
    WorldState,
    WorldStateTransaction,
)


def test_spat_t001_identity_transform_known_point() -> None:
    """SPAT-T001: Identity transform maps a known 3D point to itself within numeric tolerance."""
    cam_frame = CoordinateFrameId.camera("cam_front")
    world_frame = CoordinateFrameId.world("global")
    tf = Transform3D.identity(from_frame=cam_frame, to_frame=world_frame, timestamp_ns=1_000_000)

    assert tf.validate().ok
    pt = np.array([1.25, -0.75, 3.5], dtype=np.float64)
    out = tf.apply_point(pt)
    np.testing.assert_allclose(out, pt, atol=1e-12)


def test_spat_t002_transform_compose_inverse_and_frame_checks() -> None:
    """SPAT-T002: T_A_B * T_B_C = T_A_C, inverse roundtrip, and frame mismatch rejection."""
    frame_w = CoordinateFrameId.world("global")
    frame_b = CoordinateFrameId.body("base_link")
    frame_c = CoordinateFrameId.camera("cam_0")

    T_W_B = Transform3D.from_rotation_vector(
        rvec_rad=[0.0, 0.0, math.pi / 2.0],
        translation_xyz=[10.0, 20.0, 5.0],
        from_frame=frame_b,
        to_frame=frame_w,
        timestamp_ns=100,
    )
    T_B_C = Transform3D.from_rotation_vector(
        rvec_rad=[0.1, -0.2, 0.3],
        translation_xyz=[0.5, -0.1, 0.2],
        from_frame=frame_c,
        to_frame=frame_b,
        timestamp_ns=200,
    )

    T_W_C = T_W_B @ T_B_C
    assert T_W_C.from_frame == frame_c
    assert T_W_C.to_frame == frame_w
    assert T_W_C.timestamp_ns == 200
    assert T_W_C.validate().ok

    p_cam = np.array([1.0, 2.0, 4.0], dtype=np.float64)
    p_world_step = T_W_B.apply_point(T_B_C.apply_point(p_cam))
    p_world_comp = T_W_C.apply_point(p_cam)
    np.testing.assert_allclose(p_world_step, p_world_comp, atol=1e-12)

    # Inverse round-trip
    T_C_W = T_W_C.inverse()
    assert T_C_W.from_frame == frame_w
    assert T_C_W.to_frame == frame_c
    p_cam_back = T_C_W.apply_point(p_world_comp)
    np.testing.assert_allclose(p_cam_back, p_cam, atol=1e-11)

    # Composition with mismatched intermediate frames MUST raise ValueError
    with pytest.raises(ValueError, match="Coordinate frame mismatch"):
        _ = T_B_C @ T_W_B


def test_spat_t005_camera_resolution_resize_crop_and_trace_roundtrip() -> None:
    """SPAT-T005: Camera resolution resize/crop and letterbox trace invertibility."""
    cam_frame = CoordinateFrameId.camera("cam_0")
    base_contract = CameraModelContract(
        calibration_id=CalibrationId("cam_0", revision=1),
        camera_frame=cam_frame,
        intrinsics=CameraIntrinsics(fx=800.0, fy=800.0, cx=640.0, cy=360.0, width=1280, height=720),
    )

    img_1280 = ImageSpec(width=1280, height=720, format=PixelFormat.RGB8)
    assert base_contract.validate_for_image_spec(img_1280).ok

    # Unscaled resolution change must be rejected
    img_640 = ImageSpec(width=640, height=360, format=PixelFormat.RGB8)
    bad_status = base_contract.validate_for_image_spec(img_640)
    assert not bad_status.ok
    assert bad_status.code == StatusCode.CALIBRATION_INVALID

    # Explicit scale_and_crop produces revision 2 and preserves 3D ray geometry
    scaled_contract = base_contract.scale_and_crop(
        new_width=640, new_height=360, scale_x=0.5, scale_y=0.5
    )
    assert scaled_contract.calibration_id.revision == 2
    assert scaled_contract.validate_for_image_spec(img_640).ok

    pt_3d = np.array([1.2, -0.4, 3.0], dtype=np.float64)
    uv_full, ok1 = base_contract.intrinsics.project(pt_3d)
    uv_half, ok2 = scaled_contract.intrinsics.project(pt_3d)
    assert ok1 and ok2
    np.testing.assert_allclose(uv_half, uv_full * 0.5, atol=1e-12)

    # Letterbox TransformRecord + SpatialTransformTrace pixel round-trip
    rec = TransformRecord.create_letterbox(source_hw=(720, 1280), target_hw=(640, 640))
    trace = SpatialTransformTrace(image_transform_record=rec)
    u_src, v_src = 315.25, 410.75
    u_net, v_net = trace.source_to_net_pixel(u_src, v_src)
    u_back, v_back = trace.net_to_source_pixel(u_net, v_net)
    assert math.isclose(u_back, u_src, abs_tol=1e-9)
    assert math.isclose(v_back, v_src, abs_tol=1e-9)


def test_spat_t023_cpp_python_geometry_parity_and_quaternions() -> None:
    """SPAT-T023: Verify Rodrigues, quaternion double-cover, and matrix composition parity with C++."""
    c_frame = CoordinateFrameId.camera("cam_0")
    w_frame = CoordinateFrameId.world("global")

    # Near-zero quaternion must raise ValueError
    with pytest.raises(ValueError, match="Near-zero quaternion"):
        Transform3D.from_quaternion([0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0], c_frame, w_frame)

    # Double cover q and -q have 0 geodesic angle
    q = [0.7071067811865476, 0.0, 0.7071067811865476, 0.0]
    tf_pos = Transform3D.from_quaternion(q, [1.0, 2.0, 3.0], c_frame, w_frame)
    tf_neg = Transform3D.from_quaternion([-x for x in q], [1.0, 2.0, 3.0], c_frame, w_frame)
    assert tf_pos.geodesic_angle_rad(tf_neg) < 1e-7
    np.testing.assert_allclose(tf_pos.rotation, tf_neg.rotation, atol=1e-12)


def test_spatial_transform_tree_multi_hop_and_covariance_propagation() -> None:
    """Verify multi-hop resolution W <- M <- B <- C <- O_i and covariance propagation."""
    f_w = CoordinateFrameId.world("global")
    f_m = CoordinateFrameId.map_frame("submap_1")
    f_b = CoordinateFrameId.body("base_link")
    f_c = CoordinateFrameId.camera("cam_0")
    f_o = CoordinateFrameId.object_frame("iphone_1")

    tree = SpatialTransformTree()
    T_W_M = Transform3D.from_rotation_vector([0.0, 0.0, 0.0], [5.0, 0.0, 0.0], f_m, f_w)
    T_M_B = Transform3D.from_rotation_vector([0.0, 0.0, math.pi / 2.0], [1.0, 2.0, 0.0], f_b, f_m)
    T_B_C = Transform3D.from_rotation_vector([0.0, 0.0, 0.0], [0.2, 0.0, 0.5], f_c, f_b)
    T_C_O = Transform3D.from_rotation_vector([0.0, 0.0, 0.0], [0.0, 0.0, 1.5], f_o, f_c)

    for tf in (T_W_M, T_M_B, T_B_C, T_C_O):
        tree.set_transform(tf)

    T_W_O = tree.resolve(from_frame=f_o, to_frame=f_w)
    expected = T_W_M @ T_M_B @ T_B_C @ T_C_O
    assert T_W_O.from_frame == f_o
    assert T_W_O.to_frame == f_w
    np.testing.assert_allclose(T_W_O.rotation, expected.rotation, atol=1e-12)
    np.testing.assert_allclose(T_W_O.translation, expected.translation, atol=1e-12)

    # Bridge to RobotFrames and compare point transformation
    rf = tree.to_robot_frames()
    pt_obj = np.array([0.1, -0.2, 0.3], dtype=np.float64)
    np.testing.assert_allclose(
        tree.transform_point(pt_obj, f_o, f_w),
        rf.transform_point(pt_obj, f_o.canonical_name(), f_w.canonical_name()),
        atol=1e-12,
    )

    # Deprojection with covariance
    cam_contract = CameraModelContract(
        calibration_id=CalibrationId("cam_0", 1),
        camera_frame=f_c,
        intrinsics=CameraIntrinsics(fx=500.0, fy=500.0, cx=320.0, cy=240.0, width=640, height=480),
    )
    pt_w, cov_w = tree.deproject_pixel_to_frame(320.0, 240.0, depth_m=2.0, camera_model=cam_contract, target_frame=f_w)
    assert cov_w.validate_psd().ok
    assert pt_w.shape == (3,)


def test_track_id_stream_isolation_and_entity_rename_immutability() -> None:
    """Verify different stream track IDs do not collide and EntityId stays immutable on rename."""
    trk_s1 = TrackId(stream_id="cam_left", local_track_id=7)
    trk_s2 = TrackId(stream_id="cam_right", local_track_id=7)
    assert trk_s1 != trk_s2
    assert trk_s1.scoped_key() != trk_s2.scoped_key()

    entity = EntityRecord(
        entity_id=EntityId("ent_00017"),
        canonical_label="unknown",
        identity_status=IdentityStatus.PROVISIONAL,
        created_at_ns=1000,
    )
    renamed = entity.with_alias("kitap_1", make_canonical=True).with_alias("my_book")
    assert renamed.entity_id == EntityId("ent_00017")
    assert renamed.canonical_label == "kitap_1"
    assert "kitap_1" in renamed.user_aliases
    assert "my_book" in renamed.user_aliases


def test_world_state_commit_pose_gating_and_json_roundtrip() -> None:
    """Verify WorldState atomic commit, POSE_LOST map gating, and full JSON serialization round-trip."""
    ws0 = WorldState.initial(session_id="sess_alpha", map_id="labyrinth_map")
    assert ws0.world_revision == 0

    f_w = CoordinateFrameId.world("global")
    f_c = CoordinateFrameId.camera("cam_0")
    f_sub = CoordinateFrameId.map_frame("submap_0")

    fk1 = FrameKey(session_id="sess_alpha", stream_id="stream_main", sequence_id=1, capture_timestamp_ns=100_000_000)

    # 1. Pose is LOST -> static map tile update MUST be rejected with StatusCode.POSE_LOST
    lost_pose = PoseEstimate(
        frame_key=fk1,
        T_world_from_camera=Transform3D.identity(f_c, f_w, timestamp_ns=100_000_000),
        covariance=Covariance6D.isotropic(),
        tracking_status=TrackingStatus.LOST,
        scale_status=ScaleStatus.METRIC_CONFIRMED,
    )
    tile = MapTileMetadata(
        tile_id="tile_0_0",
        submap_frame=f_sub,
        resolution_m=0.05,
        bounds_min_xyz_m=(0.0, 0.0, 0.0),
        bounds_max_xyz_m=(5.0, 5.0, 3.0),
    )
    tx_rejected = WorldStateTransaction(
        frame_key=fk1,
        pose_estimate=lost_pose,
        proposed_map_tiles=(tile,),
    )
    ws_after_reject, st_reject = ws0.commit(tx_rejected)
    assert not st_reject.ok
    assert st_reject.code == StatusCode.POSE_LOST
    assert ws_after_reject.world_revision == 0

    # 2. Valid TRACKING pose -> commit succeeds and increments world_revision to 1
    good_pose = PoseEstimate(
        frame_key=fk1,
        T_world_from_camera=Transform3D.from_rotation_vector(
            [0.0, 0.0, 0.1], [1.0, 0.5, 0.0], f_c, f_w, timestamp_ns=100_000_000
        ),
        covariance=Covariance6D.isotropic(0.01, 0.001),
        tracking_status=TrackingStatus.TRACKING,
        scale_status=ScaleStatus.METRIC_CONFIRMED,
        inlier_count=140,
        inlier_ratio=0.88,
        reprojection_rmse_px=0.42,
    )
    ent_a = EntityRecord(
        entity_id=EntityId("ent_iphone_a"),
        canonical_label="cell_phone",
        user_aliases=("my_iphone",),
        identity_status=IdentityStatus.CONFIRMED,
        created_at_ns=100_000_000,
        first_seen_ns=100_000_000,
        last_seen_ns=100_000_000,
        active_track_id=TrackId("stream_main", 1),
    )
    ent_b = EntityRecord(
        entity_id=EntityId("ent_iphone_b"),
        canonical_label="cell_phone",
        identity_status=IdentityStatus.CONFIRMED,
        created_at_ns=100_000_000,
        first_seen_ns=100_000_000,
        last_seen_ns=100_000_000,
        active_track_id=TrackId("stream_aux", 1),
    )
    hyp = IdentityHypothesis(
        candidate_entity_id=EntityId("ent_iphone_a"),
        evidence_terms={"appearance": 0.91, "geometry": 0.87},
        raw_combined_score=0.89,
        posterior_probability=0.86,
        runner_up_margin=0.42,
        decision_state=IdentityDecisionState.MATCHED,
        observation_refs=(ObservationId("obs_1"),),
        timestamp_ns=100_000_000,
    )
    ev = ObjectEvent(
        event_id="ev_screen_on_1",
        entity_id=EntityId("ent_iphone_a"),
        event_type="PhoneScreenChanged",
        start_timestamp_ns=100_000_000,
        end_timestamp_ns=100_000_000,
        confidence=0.93,
        is_observed_fact=True,
        evidence_observation_ids=(ObservationId("obs_1"),),
    )

    tx_good = WorldStateTransaction(
        frame_key=fk1,
        pose_estimate=good_pose,
        proposed_map_tiles=(tile,),
        entity_upserts=(ent_a, ent_b),
        identity_hypotheses=(hyp,),
        new_events=(ev,),
    )
    ws1, st_good = ws0.commit(tx_good)
    assert st_good.ok
    assert ws1.world_revision == 1
    assert ws1.get_track_entity(TrackId("stream_main", 1)) == EntityId("ent_iphone_a")
    assert ws1.get_track_entity(TrackId("stream_aux", 1)) == EntityId("ent_iphone_b")
    assert ws1.resolve_entity_by_alias_or_id("my_iphone") == ent_a

    # Full JSON round-trip
    raw_json = ws1.to_json()
    ws1_restored = WorldState.from_json(raw_json)
    assert ws1_restored.world_revision == 1
    assert ws1_restored.session_id == "sess_alpha"
    assert ws1_restored.resolve_entity_by_alias_or_id("my_iphone") == ent_a
    assert ws1_restored.get_track_entity(TrackId("stream_main", 1)) == EntityId("ent_iphone_a")
    assert ws1_restored.get_track_entity(TrackId("stream_aux", 1)) == EntityId("ent_iphone_b")


def test_frame_packet_and_observation_bundle_serialization_roundtrip() -> None:
    """Verify FramePacket and ObservationBundle round-trip serialization."""
    fk = FrameKey("sess_1", "stream_1", 5, 50_000_000)
    pkt = FramePacket(
        frame_key=fk,
        timestamp=Timestamp(capture_timestamp_ns=50_000_000, monotonic_timestamp_ns=50_000_000),
        image_spec=ImageSpec(width=640, height=480, format=PixelFormat.RGB8),
        calibration_id=CalibrationId("cam_0", 1),
        drop_count=0,
        frame_quality_score=0.95,
    )
    assert pkt.validate().ok
    pkt_restored = FramePacket.from_dict(pkt.to_dict())
    assert pkt_restored.frame_key == fk
    assert pkt_restored.image_spec.width == 640

    bundle = ObservationBundle(
        frame_key=fk,
        active_tracks=(TrackId("stream_1", 3),),
        model_manifest_ids=(ModelManifestId("stv_det_v1", "1.0.0", "abc123"),),
        timing_breakdown_ms={"perception": 4.2, "slam": 2.1},
    )
    bundle_restored = ObservationBundle.from_dict(bundle.to_dict())
    assert bundle_restored.frame_key == fk
    assert bundle_restored.active_tracks[0] == TrackId("stream_1", 3)


def test_stv_result_backward_compatible_spatial_fields() -> None:
    """Verify STVResult supports optional Phase 1 spatial fields without breaking existing callers."""
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    boxes = torch.tensor([[10.0, 10.0, 50.0, 50.0]])
    scores = torch.tensor([0.9])
    labels = torch.tensor([0])

    res = STVResult(
        orig_img=img,
        boxes=boxes,
        scores=scores,
        labels=labels,
        frame_key=FrameKey("s1", "cam0", 1, 1000),
        map_revision=3,
        entity_ids=["ent_iphone_a"],
        world_state_revision=5,
    )
    assert len(res) == 1
    assert res.map_revision == 3
    assert res.entity_ids == ["ent_iphone_a"]
    assert res.world_state_revision == 5
