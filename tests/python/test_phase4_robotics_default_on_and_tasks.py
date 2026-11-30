"""Unit and Integration Tests for Phase 4 Quality Gates (Section 4.1–4.7 & Section 8.2).

Quality Gates:
- Gate 1: Default-on & Opt-Out Gate (PipelineConfig, STVPipeline, CLI flags)
- Gate 2: Honest Robotics Status Gate (Strict Section 8.2 anti-hallucination)
- Gate 3: Track ID vs Entity ID & Re-Entry Gate (Persistent memory across occlusions)
- Gate 4: Spatial Event & State Memory Gate (Chronological event timeline & lifecycle)
- Gate 5: End-to-End Dataset, Negative Samples & GroupSplit Gate (10-25% negatives & group isolation)
"""

import os
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest
import torch

from spaceteknopolivision.dataset.manifest import (
    AnnotationRecord,
    AnnotationType,
    DatasetManifest,
    SampleRecord,
    SplitKind,
)
from spaceteknopolivision.dataset.splits import GroupSplitter
from spaceteknopolivision.engine.vision_engine import (
    DetectionItem,
    RoboticsPerceptionPayload,
    STVResult,
    VisionEngine,
)
from spaceteknopolivision.pipeline.multi_model_pipeline import (
    ModelTaskDescriptor,
    MultiModelConfig,
    MultiModelPipeline,
)
from spaceteknopolivision.sdk.engine import PipelineConfig, STVEngine, STVPipeline
from spaceteknopolivision.spatial.contracts import EntityId, IdentityStatus, TrackId
from spaceteknopolivision.spatial.events.schema import DisplayState, EventType
from spaceteknopolivision.spatial.session_coordinator import RoboticsSessionCoordinator


class TestPhase4QualityGates:
    """Verifies all 5 canonical Phase 4 Quality Gates."""

    def test_gate1_robotic_ai_default_on_and_opt_out(self):
        """Gate 1: robotic_ai is default-on across SDK and pipeline, and cleanly opt-out."""
        # 1. PipelineConfig defaults
        cfg_default = PipelineConfig()
        assert cfg_default.robotic_ai is True, "PipelineConfig.robotic_ai must be default-on"
        assert cfg_default.robotics_profile == "auto"

        # 2. MultiModelConfig defaults
        mm_cfg = MultiModelConfig()
        assert mm_cfg.robotic_ai is True, "MultiModelConfig.robotic_ai must be default-on"

        # 3. STVPipeline default-on execution
        engine = STVEngine.from_config()
        dummy_frame = np.ones((240, 320, 3), dtype=np.uint8) * 128

        with engine.open_pipeline(cfg_default) as pipeline:
            res = pipeline.infer(dummy_frame)
            # Robotics payload must be active (not disabled)
            assert res.robotics.status != "DISABLED"
            assert res.coordinate_frame == "camera_optical_frame"
            assert res.map_revision is not None
            assert hasattr(res, "spatial_events")

        # 4. Opt-out execution (robotic_ai = False)
        cfg_opt_out = PipelineConfig(robotic_ai=False)
        with engine.open_pipeline(cfg_opt_out) as pipeline:
            res_opt_out = pipeline.infer(dummy_frame)
            assert res_opt_out.robotics.status == "DISABLED"
            assert res_opt_out.robotics.metric_scale_status == "DISABLED"
            assert res_opt_out.robotics.navigation_status == "DISABLED"

    def test_gate2_honest_robotics_status_and_degraded_unscaled(self):
        """Gate 2: Section 8.2 honesty invariant — uncalibrated inputs report DEGRADED or UNAVAILABLE."""
        dummy_img = np.zeros((100, 100, 3), dtype=np.uint8)
        boxes = torch.empty((0, 4), dtype=torch.float32)
        scores = torch.empty((0,), dtype=torch.float32)
        labels = torch.empty((0,), dtype=torch.int64)

        # 1. No depth map, no pose estimate -> UNAVAILABLE, CALIBRATION_REQUIRED
        res_unavail = STVResult(
            orig_img=dummy_img,
            boxes=boxes,
            scores=scores,
            labels=labels,
            pose_estimate=None,
            depth_map=None,
        )
        payload = res_unavail.robotics
        assert payload.status == "UNAVAILABLE"
        assert payload.metric_scale_status == "CALIBRATION_REQUIRED"
        assert payload.capabilities_state["depth_metric"] == "CALIBRATION_REQUIRED"

        # 2. Monocular depth map present without metric calibration -> DEGRADED, UNSCALED_RELATIVE
        res_degraded = STVResult(
            orig_img=dummy_img,
            boxes=boxes,
            scores=scores,
            labels=labels,
            depth_map=np.ones((100, 100), dtype=np.float32),
        )
        res_degraded.is_metric_depth = False  # Explicit uncalibrated
        payload_deg = res_degraded.robotics
        assert payload_deg.status == "DEGRADED"
        assert payload_deg.metric_scale_status == "UNSCALED_RELATIVE"
        assert payload_deg.capabilities_state["depth_metric"] == "DEGRADED"

        # 3. Explicit opt-out flag -> DISABLED
        res_disabled = STVResult(orig_img=dummy_img, boxes=boxes, scores=scores, labels=labels)
        res_disabled.robotic_ai_enabled = False
        assert res_disabled.robotics.status == "DISABLED"

    def test_gate3_track_id_vs_entity_id_and_reentry(self):
        """Gate 3: Track ID is ephemeral stream identifier, Entity ID is persistent across occlusions."""
        coordinator = RoboticsSessionCoordinator(
            session_id="test_session_g3",
            stream_id="cam_front",
            motion_threshold_px=10.0,
            reentry_iou_threshold=0.20,
        )

        try:
            # Frame 1: Object A appears at (50, 50, 100, 100)
            det_f1 = [{"bbox_xyxy": (50.0, 50.0, 100.0, 100.0), "score": 0.9, "class_name": "laptop", "class_id": 1}]
            t_ids1, e_ids1, evts1 = coordinator.process_frame(det_f1, frame_id=1, timestamp_ns=1000)

            assert len(t_ids1) == 1
            assert len(e_ids1) == 1
            initial_track_id = t_ids1[0]
            initial_entity_id = e_ids1[0]
            assert initial_track_id >= 1000
            assert "entity_" in initial_entity_id
            assert any(e["event_type"] == "object_seen" for e in evts1)

            # Frame 2: Object A remains visible with minor movement
            det_f2 = [{"bbox_xyxy": (52.0, 52.0, 102.0, 102.0), "score": 0.9, "class_name": "laptop", "class_id": 1}]
            t_ids2, e_ids2, _ = coordinator.process_frame(det_f2, frame_id=2, timestamp_ns=2000)

            assert t_ids2[0] == initial_track_id, "Continuous detection must preserve track ID"
            assert e_ids2[0] == initial_entity_id, "Continuous detection must preserve entity ID"

            # Frame 3: Object A is occluded / leaves FOV
            t_ids3, e_ids3, evts3 = coordinator.process_frame([], frame_id=3, timestamp_ns=3000)
            assert len(t_ids3) == 0
            assert any(e["event_type"] == "left_fov" and e["entity_id"] == initial_entity_id for e in evts3)

            # Frame 4: Object A remains occluded
            coordinator.process_frame([], frame_id=4, timestamp_ns=4000)

            # Frame 5: Object A REAPPEARS at (55, 55, 105, 105)
            det_f5 = [{"bbox_xyxy": (55.0, 55.0, 105.0, 105.0), "score": 0.88, "class_name": "laptop", "class_id": 1}]
            t_ids5, e_ids5, evts5 = coordinator.process_frame(det_f5, frame_id=5, timestamp_ns=5000)

            # Verify Section 4.2 Invariant:
            # Track ID is ephemeral (new track allocated), but Entity ID is preserved across occlusion!
            assert t_ids5[0] != initial_track_id, "Re-entering track receives new local track ID"
            assert e_ids5[0] == initial_entity_id, "Persistent Entity ID must be preserved across re-entry!"
            assert any(e["event_type"] == "reappeared" and e["entity_id"] == initial_entity_id for e in evts5)

        finally:
            coordinator.close()

    def test_gate4_spatial_events_and_state_memory(self):
        """Gate 4: Chronological events (object_seen, entity_moved, reappeared, screen_state_changed, rename_entity)."""
        coordinator = RoboticsSessionCoordinator(
            session_id="test_session_g4",
            stream_id="cam_front",
            motion_threshold_px=15.0,
        )

        try:
            # 1. New object seen
            dets_f1 = [
                {"bbox_xyxy": (10.0, 10.0, 40.0, 40.0), "score": 0.95, "class_name": "phone", "class_id": 2, "ui_state": "SCREEN_OFF"}
            ]
            _, e_ids1, evts1 = coordinator.process_frame(dets_f1, frame_id=1, timestamp_ns=1000)
            phone_eid = e_ids1[0]
            assert any(e["event_type"] == "object_seen" for e in evts1)

            # 2. Movement event
            dets_f2 = [
                {"bbox_xyxy": (50.0, 50.0, 80.0, 80.0), "score": 0.95, "class_name": "phone", "class_id": 2, "ui_state": "SCREEN_OFF"}
            ]
            _, _, evts2 = coordinator.process_frame(dets_f2, frame_id=2, timestamp_ns=2000)
            assert any(e["event_type"] == "entity_moved" for e in evts2)

            # 3. Screen state change on phone (e.g. notification arrives)
            dets_f3 = [
                {"bbox_xyxy": (51.0, 51.0, 81.0, 81.0), "score": 0.95, "class_name": "phone", "class_id": 2, "ui_state": "NOTIFICATION_ACTIVE"}
            ]
            _, _, evts3 = coordinator.process_frame(dets_f3, frame_id=3, timestamp_ns=3000)
            screen_evts = [e for e in evts3 if e["event_type"] == "screen_state_changed"]
            assert len(screen_evts) == 1
            assert screen_evts[0]["entity_id"] == phone_eid
            assert screen_evts[0]["new_state"] == "NOTIFICATION_ACTIVE"

            # 4. Rename entity in persistent store without altering entity_id (Section 4.3)
            rec = coordinator.rename_entity(phone_eid, "user_smartphone", make_canonical=True)
            assert rec.entity_id.value == phone_eid
            assert rec.canonical_label == "user_smartphone"

            # Verify SQLite persistence
            persisted = coordinator.get_entity(phone_eid)
            assert persisted is not None
            assert persisted.canonical_label == "user_smartphone"

        finally:
            coordinator.close()

    def test_gate5_dataset_recipe_empty_negative_and_groupsplit(self):
        """Gate 5: Dataset contract with 10-25% negatives, empty annotation semantics, and GroupSplitter."""
        # 1. Verify detection recipe document exists
        recipe_path = Path("docs/training/recipes/detection_training_recipe.md")
        assert recipe_path.is_file(), f"Recipe document missing at {recipe_path}"
        recipe_content = recipe_path.read_text(encoding="utf-8")
        assert "GroupSplitter" in recipe_content
        assert "empty instances" in recipe_content or "empty annotation" in recipe_content

        # 2. Build mock dataset with 20% negative background samples
        manifest = DatasetManifest(dataset_name="phase4_verification_dataset")
        total_samples = 20
        num_negatives = 4  # Exactly 20%

        for i in range(total_samples):
            is_neg = i < num_negatives
            sid = f"sample_{i:03d}"
            group = f"session_{(i % 4) + 1}"  # 4 distinct capture sessions

            manifest.add_sample(
                SampleRecord(
                    sample_id=sid,
                    file_path=f"data/images/{sid}.jpg",
                    image_hash=f"hash_{sid}",
                    width=640,
                    height=480,
                    source_group=group,
                    split=SplitKind.TRAIN,
                    annotations=[] if is_neg else [
                        AnnotationRecord(class_id=1, coords=[10.0, 10.0, 50.0, 50.0])
                    ],
                )
            )

        # Empty annotation invariant: negative samples have 0 annotations (never default to class 0)
        neg_samples = [s for s in manifest.samples.values() if len(s.annotations) == 0]
        assert len(neg_samples) == num_negatives
        for neg in neg_samples:
            assert len(neg.annotations) == 0

        # 3. Run GroupSplitter to guarantee zero data leakage across sessions
        split_manifest = GroupSplitter.split(
            manifest=manifest,
            group_key="session_id",
            ratios={"train": 0.50, "val": 0.25, "test": 0.25},
            seed=42,
        )

        train_groups = {s.source_group for s in split_manifest.samples.values() if s.split == SplitKind.TRAIN}
        val_groups = {s.source_group for s in split_manifest.samples.values() if s.split == SplitKind.VAL}
        test_groups = {s.source_group for s in split_manifest.samples.values() if s.split == SplitKind.TEST}

        # Strict leakage check: No group should appear in more than one split
        assert len(train_groups.intersection(val_groups)) == 0, "Train and Val splits share groups!"
        assert len(train_groups.intersection(test_groups)) == 0, "Train and Test splits share groups!"
        assert len(val_groups.intersection(test_groups)) == 0, "Val and Test splits share groups!"
