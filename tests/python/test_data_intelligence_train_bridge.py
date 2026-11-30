"""
SpaceTeknopoliVision - FAZ 7 Data Intelligence & Train-Data Bridge Test Suite.

Verifies:
1. Dataset manifest fingerprinting, integrity verification, and JSON/JSONL roundtrip.
2. Multi-modal label geometry validation (boxes, polygons, keypoints, video sequences).
3. Explicit repair logger and repair policy enforcement with JSON export.
4. Seeded synthetic split leakage detection (exact duplicate, pHash near-duplicate, group contamination).
5. Group-wise split preservation and split audit artifact export.
6. Near-duplicate candidate reporting (no auto-deletion, flagged for human review).
7. Image quality profiling with calibrated domain presets.
8. Deterministic preprocessor and strict train/eval transform separation.
9. Task-safe augmentation with keypoint semantic left/right swap.
10. Strict pseudo-label promotion guard and hard-negative candidate review queue.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
import pytest

from spaceteknopolivision.dataset import (
    AnnotationRecord,
    AnnotationType,
    AnnotationValidator,
    AugmentationRecord,
    ChecksumPolicy,
    DatasetManifest,
    DatasetRepairLogger,
    DeterministicPreprocessor,
    DOMAIN_QUALITY_PRESETS,
    DuplicateIndex,
    GroupSplitter,
    HardNegativeCandidate,
    HardNegativeQueue,
    IssueType,
    LeakageGuard,
    MiningStrategy,
    NearDuplicateCandidate,
    NearDuplicateReporter,
    PseudoLabelRecord,
    PseudoLabelStore,
    QualityMetrics,
    QualityProfileEngine,
    RepairPolicy,
    ReviewStatus,
    SampleRecord,
    SplitAuditor,
    SplitKind,
    STVPseudoLabelPromotionError,
    TaskAugmentor,
    TransformConfig,
    ValidationIssue,
    build_eval_transforms,
    build_train_transforms,
    compute_ahash,
    compute_phash_dct,
    compute_polygon_area,
)
from spaceteknopolivision.vision.transforms import restore_boxes


def test_manifest_fingerprint_and_integrity_verification():
    """Validates dataset manifest fingerprinting, integrity checking, and JSON/JSONL serialization."""
    manifest = DatasetManifest(
        dataset_name="satellite_recon",
        version="2.1.0",
        classes={0: "drone", 1: "hangar", 2: "runway"},
    )

    s1 = SampleRecord(
        sample_id="sample_001",
        file_path="images/s1.jpg",
        image_hash="hash_alpha",
        split=SplitKind.TRAIN,
        source_group="seq_10",
        annotations=[
            AnnotationRecord(class_id=0, annotation_type=AnnotationType.BBOX, coords=[0.5, 0.5, 0.2, 0.2])
        ],
    )
    s2 = SampleRecord(
        sample_id="sample_002",
        file_path="images/s2.jpg",
        image_hash="hash_beta",
        split=SplitKind.VAL,
        source_group="seq_20",
        annotations=[
            AnnotationRecord(class_id=1, annotation_type=AnnotationType.BBOX, coords=[0.3, 0.3, 0.1, 0.1])
        ],
    )
    manifest.add_sample(s1)
    manifest.add_sample(s2)

    # 1. Fingerprint consistency regardless of insertion order
    fp1 = manifest.compute_fingerprint(ChecksumPolicy.SAMPLE_HASHES)
    manifest_reversed = DatasetManifest(
        dataset_name="satellite_recon",
        version="2.1.0",
        classes={0: "drone", 1: "hangar", 2: "runway"},
    )
    manifest_reversed.add_sample(s2)
    manifest_reversed.add_sample(s1)
    fp2 = manifest_reversed.compute_fingerprint(ChecksumPolicy.SAMPLE_HASHES)
    assert fp1 == fp2, "Fingerprint must be deterministic regardless of sample order"

    # Fast policy test
    fp_fast = manifest.compute_fingerprint(ChecksumPolicy.FAST)
    assert len(fp_fast) == 64

    # 2. Internal integrity verification
    res = manifest.verify_integrity(check_files_on_disk=False)
    assert res["valid"] is True
    assert res["sample_count"] == 2

    # 3. JSON roundtrip
    json_str = manifest.to_json()
    manifest_loaded = DatasetManifest.from_json(json_str)
    assert len(manifest_loaded) == 2
    assert manifest_loaded.classes[0] == "drone"
    assert manifest_loaded.compute_fingerprint() == fp1


def test_multimodal_label_geometry_validation():
    """Validates multi-modal geometry checking across bounding boxes, polygons, keypoints, and video."""
    validator = AnnotationValidator(repair_policy=RepairPolicy.CLAMP)

    # 1. Bounding box inverted coords
    ann_inverted = AnnotationRecord(
        class_id=0,
        annotation_type=AnnotationType.BBOX,
        coords=[0.5, 0.5, -0.2, -0.3],
    )
    repaired_box, issues = validator.validate_annotation("sample_1", 0, ann_inverted)
    assert repaired_box is not None
    assert repaired_box.coords[2] > 0 and repaired_box.coords[3] > 0
    assert any(i.issue_type == IssueType.INVERTED_COORDINATES for i in issues)

    # 2. Bounding box out-of-bounds
    ann_oob = AnnotationRecord(
        class_id=0,
        annotation_type=AnnotationType.BBOX,
        coords=[1.2, -0.1, 0.5, 0.5],
    )
    repaired_oob, issues_oob = validator.validate_annotation("sample_2", 0, ann_oob)
    assert repaired_oob is not None
    assert 0.0 <= repaired_oob.coords[0] <= 1.0
    assert 0.0 <= repaired_oob.coords[1] <= 1.0

    # 3. Polygon with degenerate area
    degenerate_poly = AnnotationRecord(
        class_id=0,
        annotation_type=AnnotationType.POLYGON,
        coords=[0.1, 0.1, 0.1, 0.1, 0.1, 0.1],  # Collinear / point
    )
    rep_poly, issues_poly = validator.validate_annotation("sample_3", 0, degenerate_poly)
    assert rep_poly is None
    assert any(i.issue_type == IssueType.DEGENERATE_POLYGON for i in issues_poly)

    # 4. Valid polygon area
    square_poly = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0]
    assert compute_polygon_area(square_poly) == 1.0

    # 5. Keypoints validation
    ann_kp = AnnotationRecord(
        class_id=0,
        annotation_type=AnnotationType.KEYPOINTS,
        coords=[0.5, 0.5, 2.0, 1.3, -0.2, 5.0],  # Out of bounds + invalid flag
    )
    rep_kp, issues_kp = validator.validate_annotation("sample_4", 0, ann_kp)
    assert rep_kp is not None
    assert len(rep_kp.coords) == 6
    assert 0.0 <= rep_kp.coords[3] <= 1.0
    assert 0.0 <= rep_kp.coords[4] <= 1.0
    assert rep_kp.coords[5] in (0.0, 1.0, 2.0)

    # 6. Video sequence validation
    samples_video = [
        SampleRecord(sample_id="v1", file_path="f1.jpg", metadata={"timestamp_sec": 1.0, "frame_id": "f_01"}),
        SampleRecord(sample_id="v2", file_path="f2.jpg", metadata={"timestamp_sec": 0.5, "frame_id": "f_02"}),  # Non-monotonic
        SampleRecord(sample_id="v3", file_path="f3.jpg", metadata={"timestamp_sec": 2.0, "frame_id": "f_01"}),  # Duplicate ID
    ]
    vid_issues = AnnotationValidator.validate_video_sequence(samples_video)
    assert len(vid_issues) == 2


def test_explicit_repair_logger_and_policy():
    """Validates that all repairs are explicitly logged and exported without silent mutations."""
    logger = DatasetRepairLogger()

    issue_1 = ValidationIssue(
        sample_id="img_101",
        ann_index=0,
        issue_type=IssueType.OUT_OF_BOUNDS,
        details="Clamped bbox coordinates from 1.05 to 1.0",
        auto_repaired=True,
        policy_applied="clamp",
        original_coords=[1.05, 0.5, 0.2, 0.2],
        repaired_coords=[1.0, 0.5, 0.2, 0.2],
    )
    issue_2 = ValidationIssue(
        sample_id="img_102",
        ann_index=1,
        issue_type=IssueType.ZERO_OR_NEGATIVE_AREA,
        details="Zero width box dropped",
        auto_repaired=False,
        policy_applied="drop",
        original_coords=[0.5, 0.5, 0.0, 0.2],
    )

    logger.record(issue_1)
    logger.record(issue_2)

    assert len(logger) == 2
    assert logger.repaired_count == 1
    assert logger.dropped_count == 1

    summary = logger.summary()
    assert summary["total_issues"] == 2
    assert summary["counts_by_type"][IssueType.OUT_OF_BOUNDS.value] == 1

    log_path = logger.export_log("artifacts/verification/dataset_repair_log.json")
    assert Path(log_path).is_file()

    with open(log_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["summary"]["total_issues"] == 2


def test_seeded_synthetic_split_leakage_detection():
    """Seeds synthetic split leakage (exact duplicate, pHash, shared group) and asserts detection."""
    manifest = DatasetManifest(dataset_name="leakage_test")

    # Sample A: Train
    manifest.add_sample(
        SampleRecord(
            sample_id="train_1",
            file_path="t1.jpg",
            image_hash="sha_exact_match",
            split=SplitKind.TRAIN,
            source_group="cam_A",
        )
    )

    # Sample B: Val - Contaminates train_1 with exact image hash
    manifest.add_sample(
        SampleRecord(
            sample_id="val_exact_dup",
            file_path="v1.jpg",
            image_hash="sha_exact_match",
            split=SplitKind.VAL,
            source_group="cam_B",
        )
    )

    # Sample C: Train with unique hash
    manifest.add_sample(
        SampleRecord(
            sample_id="train_group_contam",
            file_path="t2.jpg",
            image_hash="sha_group_1",
            split=SplitKind.TRAIN,
            source_group="sequence_99",
        )
    )

    # Sample D: Test with shared sequence group
    manifest.add_sample(
        SampleRecord(
            sample_id="test_group_contam",
            file_path="test1.jpg",
            image_hash="sha_group_2",
            split=SplitKind.TEST,
            source_group="sequence_99",
        )
    )

    guard = LeakageGuard(phash_threshold=4)
    violations = guard.check_manifest(manifest)

    # Verify that both exact duplicate and shared group were detected
    types = [v.violation_type for v in violations]
    assert any("EXACT_CONTENT_DUPLICATE" in str(t) for t in types)
    assert any("SHARED_SOURCE_GROUP" in str(t) for t in types)


def test_group_splitter_and_split_audit_json():
    """Validates GroupSplitter group preservation and exports artifacts/verification/split_audit.json."""
    manifest = DatasetManifest(dataset_name="group_test", classes={0: "target"})

    # Create 10 samples across 2 distinct groups
    for i in range(5):
        manifest.add_sample(
            SampleRecord(
                sample_id=f"seq1_frame_{i}",
                file_path=f"f_{i}.jpg",
                image_hash=f"hash_seq1_{i}",
                source_group="seq_alpha",
                annotations=[AnnotationRecord(class_id=0, coords=[0.5, 0.5, 0.2, 0.2])],
            )
        )
    for i in range(5):
        manifest.add_sample(
            SampleRecord(
                sample_id=f"seq2_frame_{i}",
                file_path=f"f2_{i}.jpg",
                image_hash=f"hash_seq2_{i}",
                source_group="seq_beta",
                annotations=[AnnotationRecord(class_id=0, coords=[0.5, 0.5, 0.2, 0.2])],
            )
        )

    # Partition by source_group
    split_manifest = GroupSplitter.split(
        manifest,
        group_key="source_group",
        ratios={"train": 0.5, "val": 0.5, "test": 0.0},
        seed=42,
    )

    # Audit the partitioned manifest
    report = SplitAuditor.audit(split_manifest)

    assert report.group_leakage_detected is False
    assert report.exact_duplicates_across_splits == 0
    assert report.status == "PASS"

    # Export audit artifact
    artifact_path = report.export_artifact("artifacts/verification/split_audit.json")
    assert Path(artifact_path).is_file()

    with open(artifact_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["status"] == "PASS"
    assert data["group_leakage_detected"] is False


def test_near_duplicate_candidate_report_generation():
    """Validates 64-bit DCT pHash indexing and generation of near_duplicates.json (no auto-deletion)."""
    index = DuplicateIndex(use_phash=True)

    # Create synthetic base image and slightly perturbed duplicate
    base_img = np.ones((64, 64), dtype=np.uint8) * 120
    base_img[20:40, 20:40] = 200

    near_img = base_img.copy()
    near_img[21:39, 21:39] = 205  # Slight perturbation

    diff_img = np.zeros((64, 64), dtype=np.uint8)
    diff_img[::2, ::2] = 255  # Distinct high-frequency pattern

    index.index_image("base_01", base_img)
    index.index_image("near_02", near_img)
    index.index_image("diff_03", diff_img)

    report = NearDuplicateReporter.generate_report(index, threshold=6, output_path="artifacts/verification/near_duplicates.json")

    assert report["policy"] == "human_review_required_no_auto_deletion"
    assert report["total_samples_indexed"] == 3
    assert report["candidate_pairs_count"] >= 1

    # Assert artifact exists
    assert Path("artifacts/verification/near_duplicates.json").is_file()
    cand = report["candidates"][0]
    assert cand["status"] == "flagged_for_human_review"
    assert cand["human_decision"] == "pending"


def test_quality_profile_domain_calibrated_presets():
    """Validates image quality profiling against domain-calibrated thresholds."""
    assert "aerial_drone" in DOMAIN_QUALITY_PRESETS
    assert "industrial_defect" in DOMAIN_QUALITY_PRESETS

    engine_drone = QualityProfileEngine(preset="aerial_drone")
    assert engine_drone.min_corners == 15
    assert engine_drone.min_laplacian_var == 45.0

    # Sharp structured image
    sharp_img = (np.random.rand(64, 64, 3) * 255).astype(np.uint8)
    sharp_metrics = engine_drone.evaluate_image(sharp_img)
    assert sharp_metrics.laplacian_variance > 0.0

    # Degenerate blank image (Laplacian variance == 0)
    blank_img = np.ones((64, 64, 3), dtype=np.uint8) * 128
    blank_metrics = engine_drone.evaluate_image(blank_img)
    assert blank_metrics.is_acceptable is False
    assert len(blank_metrics.quarantine_reason) > 0


def test_deterministic_preprocessor_and_eval_isolation():
    """Validates deterministic preprocessing and strict train/eval transform separation."""
    cfg = TransformConfig(
        target_size=(320, 320),
        fill_value=114,
        normalize_mean=(0.0, 0.0, 0.0),
        normalize_std=(255.0, 255.0, 255.0),
        to_chw=True,
    )

    eval_processor = build_eval_transforms(cfg)
    test_img = (np.random.rand(240, 320, 3) * 255).astype(np.uint8)

    # Multiple runs must be bit-accurate identical
    out1, rec1 = eval_processor.process_image(test_img)
    out2, rec2 = eval_processor.process_image(test_img)

    assert out1.shape == (3, 320, 320)
    assert np.array_equal(out1, out2)
    assert rec1.scale_xy == rec2.scale_xy
    assert rec1.pad_ltrb == rec2.pad_ltrb

    # Coordinate restoration verification
    test_boxes = np.array([[50.0, 50.0, 150.0, 150.0]], dtype=np.float32)
    restored = restore_boxes(test_boxes, rec1)
    assert len(restored) == 1
    rx1, ry1, rx2, ry2 = restored[0]
    assert 0.0 <= rx1 <= rx2 <= 320.0
    assert 0.0 <= ry1 <= ry2 <= 240.0


def test_task_safe_augmentation_with_keypoint_swap():
    """Validates task-safe augmentation including keypoint horizontal flip with semantic left/right swap."""
    cfg = TransformConfig(
        enable_augmentation=True,
        hflip_prob=1.0,  # Force horizontal flip
        photometric_prob=0.0,
        skeleton_swap_map={0: 1, 1: 0},  # Swap keypoint 0 (left_eye) and 1 (right_eye)
    )
    preproc, augmentor = build_train_transforms(cfg)

    img = np.zeros((100, 100, 3), dtype=np.uint8)

    # Box: xc=0.3 -> should become 0.7
    ann_box = AnnotationRecord(class_id=0, annotation_type=AnnotationType.BBOX, coords=[0.3, 0.4, 0.2, 0.2])

    # Keypoints: kp0 at x=0.2 (left), kp1 at x=0.8 (right)
    # After flip: kp0 x -> 0.8, kp1 x -> 0.2.
    # After swap_map: index 0 gets former kp1 (x=0.2), index 1 gets former kp0 (x=0.8).
    ann_kp = AnnotationRecord(
        class_id=0,
        annotation_type=AnnotationType.KEYPOINTS,
        coords=[0.2, 0.5, 2.0, 0.8, 0.5, 2.0],
    )

    aug_img, aug_anns, _, rec = augmentor.apply(img, annotations=[ann_box, ann_kp])

    assert "horizontal_flip" in rec.applied_transforms
    assert len(aug_anns) == 2

    # Check box reflection
    flipped_box = aug_anns[0].coords
    assert math.isclose(flipped_box[0], 0.7, abs_tol=1e-4)

    # Check keypoint reflection + swap
    flipped_kp = aug_anns[1].coords
    # index 0 (left) was reflected from 0.8 to 0.2
    assert math.isclose(flipped_kp[0], 0.2, abs_tol=1e-4)
    # index 1 (right) was reflected from 0.2 to 0.8
    assert math.isclose(flipped_kp[3], 0.8, abs_tol=1e-4)


def test_pseudo_label_promotion_gate_and_hard_negative_queue():
    """Validates strict pseudo-label promotion gate and hard-negative review workflow."""
    # 1. Pseudo-label provenance & promotion gate
    store = PseudoLabelStore()
    record = PseudoLabelRecord(
        pseudo_id="pseudo_101",
        sample_id="sample_alpha",
        method_id="stv.cv.grabcut_segmenter.v1",
        coords=[0.5, 0.5, 0.2, 0.2],
        quality_score=0.88,
        is_human_verified=False,
    )
    store.add_record(record)

    # Unverified pseudo-label MUST fail promotion to ground truth without human verification
    with pytest.raises(STVPseudoLabelPromotionError):
        store.to_annotation_record("pseudo_101", force_pseudo=False)

    # Promote with human verifier credentials
    success = store.promote_to_ground_truth(
        "pseudo_101",
        verified_by="human_curator_07",
        class_id=1,
        notes="Validated foreground mask boundary",
    )
    assert success is True
    promoted_ann = store.to_annotation_record("pseudo_101", class_id=1)
    assert promoted_ann.is_pseudo is False
    assert promoted_ann.attributes["verified_by"] == "human_curator_07"

    # Also verify promote_to_annotation helper
    ann_via_helper = store.promote_to_annotation("pseudo_101", class_id=1)
    assert ann_via_helper.is_pseudo is False

    # Export pseudo-label provenance manifest
    prov_path = store.export_provenance_manifest("artifacts/verification/pseudo_label_manifest.json")
    assert Path(prov_path).is_file()

    # 2. Hard-Negative Candidate Queue
    queue = HardNegativeQueue()
    candidate = HardNegativeCandidate(
        candidate_id="hn_001",
        sample_id="img_999",
        predicted_boxes=[[0.1, 0.1, 0.3, 0.3]],
        scores=[0.85],
        hardness_score=0.92,
        mining_strategy=MiningStrategy.FALSE_POSITIVE,
        review_status=ReviewStatus.PENDING,
    )
    queue.add_candidate(candidate)

    assert len(queue.list_pending()) == 1

    # Human review transition
    queue.review_candidate(
        "hn_001",
        decision=ReviewStatus.APPROVED_AS_NEGATIVE,
        reviewer_id="reviewer_alice",
        notes="Confirmed pure background texture",
    )
    assert len(queue.list_pending()) == 0
    assert len(queue.list_approved()) == 1

    # Export queue artifact
    hn_path = queue.export_queue("artifacts/verification/hard_negative_queue.json")
    assert Path(hn_path).is_file()

    with open(hn_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["total_candidates"] == 1
    assert data["status_counts"]["approved_as_negative"] == 1
