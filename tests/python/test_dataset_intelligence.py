"""SpaceTeknopoliVision - Unit & Integration Tests for Dataset Intelligence (Phase X3).

Tests:
1. Universal Dataset Manifest & Identity (SHA-256 fingerprint, JSONL roundtrip)
2. Multi-format loaders (STV-Txt, COCO, VOC, STV Dual Dataset)
3. Quality Profile Engine (Laplacian variance, Shannon entropy, FAST, Scharr, clipping)
4. Perceptual Hashing & Duplicate Indexing (DCT pHash, aHash, Hamming distance, clusters)
5. Split Leakage Guard (Exact duplicates, near-duplicates, shared source groups)
6. Pseudo-Label Store & Provenance (q_mask quality score, human verification gating)
7. Annotation Geometry Validator & Repair Log (Inverted coords, out-of-bounds, NaNs)
8. Sampling Policy Engine (Hard negative ranking, class rarity, dataloader weights)
9. Dataset Audit Report & Markdown Generation
"""

import json
import math
import shutil
import tempfile
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import pytest

from spaceteknopolivision.dataset import (
    AnnotationRecord,
    AnnotationType,
    AnnotationValidator,
    DatasetAuditReport,
    DatasetBuilder,
    DatasetManifest,
    DuplicateIndex,
    IssueType,
    LeakageGuard,
    PseudoLabelRecord,
    PseudoLabelStore,
    QualityProfileEngine,
    SampleRecord,
    SamplingPolicyEngine,
    SplitKind,
    ViolationType,
    compute_ahash,
    compute_phash_dct,
    hamming_distance,
)
import spaceteknopolivision.cv as scv


# -----------------------------------------------------------------------------
# 1. Manifest & Content Fingerprint Tests
# -----------------------------------------------------------------------------

def test_manifest_creation_and_fingerprint():
    manifest = DatasetManifest(dataset_name="test_dataset", version="1.0.0", classes={0: "drone", 1: "satellite"})

    s1 = SampleRecord(
        sample_id="sample_001",
        file_path="/data/images/img1.jpg",
        image_hash="a1b2c3d4",
        split=SplitKind.TRAIN,
        annotations=[AnnotationRecord(class_id=0, annotation_type=AnnotationType.BBOX, coords=[0.5, 0.5, 0.2, 0.2])],
    )
    s2 = SampleRecord(
        sample_id="sample_002",
        file_path="/data/images/img2.jpg",
        image_hash="e5f6g7h8",
        split=SplitKind.VAL,
        annotations=[AnnotationRecord(class_id=1, annotation_type=AnnotationType.BBOX, coords=[0.3, 0.3, 0.1, 0.1])],
    )

    manifest.add_sample(s1)
    manifest.add_sample(s2)

    assert len(manifest) == 2
    assert len(manifest.filter_by_split(SplitKind.TRAIN)) == 1
    assert len(manifest.filter_by_split(SplitKind.VAL)) == 1

    fp1 = manifest.compute_fingerprint()
    fp2 = manifest.compute_fingerprint()
    assert fp1 == fp2  # Deterministic repeatability
    assert len(fp1) == 64  # SHA-256


def test_manifest_jsonl_roundtrip(tmp_path):
    manifest = DatasetManifest(dataset_name="roundtrip_ds", version="2.0.0", classes={0: "robot"})
    manifest.add_sample(
        SampleRecord(
            sample_id="s_100",
            file_path="img100.png",
            split=SplitKind.TRAIN,
            annotations=[AnnotationRecord(class_id=0, coords=[0.1, 0.1, 0.4, 0.4])],
        )
    )

    jsonl_file = tmp_path / "manifest.jsonl"
    manifest.to_jsonl(jsonl_file)
    assert jsonl_file.is_file()

    loaded = DatasetManifest.from_jsonl(jsonl_file)
    assert loaded.dataset_name == "roundtrip_ds"
    assert len(loaded) == 1
    assert loaded.get_sample("s_100") is not None
    assert loaded.compute_fingerprint() == manifest.compute_fingerprint()


# -----------------------------------------------------------------------------
# 2. Multi-Format Loaders (STV-Txt, COCO, VOC, Dual Dataset)
# -----------------------------------------------------------------------------

def test_manifest_from_normalized_txt_synthetic(tmp_path):
    # Use DatasetBuilder to generate a clean synthetic normalized-box dataset
    yaml_path = DatasetBuilder.create_synthetic_dataset(tmp_path / "stv_data", num_train=3, num_val=2)
    manifest = DatasetManifest.from_stv_txt(yaml_path)

    assert len(manifest) == 5
    assert len(manifest.filter_by_split(SplitKind.TRAIN)) == 3
    assert len(manifest.filter_by_split(SplitKind.VAL)) == 2
    assert len(manifest.classes) == 3

    # Every sample has 2 annotations: 1 bbox and 1 polygon
    sample = manifest.filter_by_split(SplitKind.TRAIN)[0]
    assert len(sample.annotations) == 2
    types = {a.annotation_type for a in sample.annotations}
    assert AnnotationType.BBOX in types
    assert AnnotationType.POLYGON in types


def test_manifest_from_coco_synthetic(tmp_path):
    coco_data = {
        "categories": [{"id": 1, "name": "plane"}, {"id": 2, "name": "car"}],
        "images": [
            {"id": 101, "file_name": "plane1.jpg", "width": 640, "height": 480},
            {"id": 102, "file_name": "car1.jpg", "width": 800, "height": 600},
        ],
        "annotations": [
            {"id": 1, "image_id": 101, "category_id": 1, "bbox": [50.0, 60.0, 100.0, 120.0], "area": 12000.0},
            {"id": 2, "image_id": 102, "category_id": 2, "bbox": [10.0, 20.0, 80.0, 40.0], "area": 3200.0},
        ],
    }

    json_file = tmp_path / "annotations.json"
    with open(json_file, "w", encoding="utf-8") as f:
        json.dump(coco_data, f)

    manifest = DatasetManifest.from_coco(json_file, tmp_path / "images", split=SplitKind.TRAIN)
    assert len(manifest) == 2
    assert manifest.classes[1] == "plane"
    assert manifest.classes[2] == "car"

    s101 = manifest.get_sample("coco_101")
    assert s101 is not None
    assert len(s101.annotations) == 1
    assert s101.annotations[0].coords == [50.0, 60.0, 100.0, 120.0]


def test_manifest_from_voc_synthetic(tmp_path):
    xml_dir = tmp_path / "Annotations"
    img_dir = tmp_path / "JPEGImages"
    xml_dir.mkdir()
    img_dir.mkdir()

    # Create dummy XML
    root = ET.Element("annotation")
    ET.SubElement(root, "filename").text = "0001.jpg"
    size = ET.SubElement(root, "size")
    ET.SubElement(size, "width").text = "300"
    ET.SubElement(size, "height").text = "200"
    obj = ET.SubElement(root, "object")
    ET.SubElement(obj, "name").text = "drone"
    bndbox = ET.SubElement(obj, "bndbox")
    ET.SubElement(bndbox, "xmin").text = "20"
    ET.SubElement(bndbox, "ymin").text = "30"
    ET.SubElement(bndbox, "xmax").text = "150"
    ET.SubElement(bndbox, "ymax").text = "180"

    tree = ET.ElementTree(root)
    tree.write(xml_dir / "0001.xml")

    manifest = DatasetManifest.from_voc(xml_dir, img_dir, split=SplitKind.VAL)
    assert len(manifest) == 1
    sample = manifest.get_sample("voc_0001")
    assert sample is not None
    assert sample.width == 300
    assert sample.height == 200
    assert sample.split == SplitKind.VAL
    assert len(sample.annotations) == 1
    assert sample.annotations[0].coords == [20.0, 30.0, 150.0, 180.0]


# -----------------------------------------------------------------------------
# 3. Quality Profile Engine Tests
# -----------------------------------------------------------------------------

def test_quality_profile_clean_structured_image():
    engine = QualityProfileEngine(min_laplacian_var=20.0, min_shannon_entropy=3.0)

    # Crisp image with texture, gradients and sharp edges
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    y, x = np.ogrid[:100, :100]
    img[:, :, 0] = (80 + 40 * np.sin(x / 10.0)).astype(np.uint8)
    img[:, :, 1] = (90 + 35 * np.cos(y / 10.0)).astype(np.uint8)
    img[:, :, 2] = (100 + 30 * np.sin((x + y) / 15.0)).astype(np.uint8)

    # Add sharp structured geometric shapes
    img[20:80, 20:80] = 200
    img[40:60, 40:60] = 40

    metrics = engine.evaluate_image(img)
    assert metrics.width == 100
    assert metrics.height == 100
    assert metrics.is_acceptable is True
    assert metrics.corner_count > 0
    assert metrics.edge_density > 0.0
    assert metrics.shannon_entropy > 3.0
    assert metrics.laplacian_variance > 20.0


def test_quality_profile_blank_and_corrupt():
    engine = QualityProfileEngine()

    # 1. Pure uniform blank image (zero dynamic range and zero entropy)
    blank_img = np.full((64, 64, 3), 128, dtype=np.uint8)
    m_blank = engine.evaluate_image(blank_img)
    assert m_blank.is_acceptable is False
    assert "Low dynamic range" in m_blank.quarantine_reason

    # 2. Overexposed image (severe clipping)
    clipped_img = np.full((64, 64, 3), 255, dtype=np.uint8)
    m_clip = engine.evaluate_image(clipped_img)
    assert m_clip.is_acceptable is False
    assert m_clip.clipping_ratio == 1.0


# -----------------------------------------------------------------------------
# 4. Perceptual Hashing & Duplicate Index Tests
# -----------------------------------------------------------------------------

def test_phash_dct_identical_and_near_duplicate():
    rng = np.random.RandomState(42)
    base_img = rng.randint(40, 210, (64, 64), dtype=np.uint8)

    # Identical image
    h_base = compute_phash_dct(base_img)
    h_identical = compute_phash_dct(base_img.copy())
    assert h_base == h_identical
    assert hamming_distance(h_base, h_identical) == 0

    # Slightly perturbed image (1 pixel difference)
    perturbed = base_img.copy()
    perturbed[10, 10] = (perturbed[10, 10] + 5) % 255
    h_pert = compute_phash_dct(perturbed)
    assert hamming_distance(h_base, h_pert) <= 2

    # Completely different image
    different_img = np.zeros((64, 64), dtype=np.uint8)
    different_img[::2, ::2] = 255
    h_diff = compute_phash_dct(different_img)
    assert hamming_distance(h_base, h_diff) > 10


def test_duplicate_index_clustering():
    idx = DuplicateIndex(use_phash=True)

    img_a = np.zeros((32, 32), dtype=np.uint8)
    img_a[10:20, 10:20] = 200

    img_b = img_a.copy() # Duplicate of A
    img_c = np.full((32, 32), 255, dtype=np.uint8) # Completely different

    idx.add_sample("sample_a", img_a)
    idx.add_sample("sample_b", img_b)
    idx.add_sample("sample_c", img_c)

    dups = idx.find_duplicates(threshold=2)
    assert len(dups) == 1
    assert set([dups[0][0], dups[0][1]]) == {"sample_a", "sample_b"}

    clusters = idx.cluster_duplicates(threshold=2)
    assert len(clusters) == 1
    assert set(clusters[0]) == {"sample_a", "sample_b"}


# -----------------------------------------------------------------------------
# 5. Split Leakage Guard Tests
# -----------------------------------------------------------------------------

def test_leakage_guard_exact_and_near_duplicates():
    guard = LeakageGuard(phash_threshold=4)
    manifest = DatasetManifest(dataset_name="leak_test")

    # Sample A in TRAIN
    manifest.add_sample(
        SampleRecord(sample_id="train_1", file_path="t1.jpg", split=SplitKind.TRAIN, image_hash="hash_same_123")
    )
    # Sample B in VAL with identical image_hash (leakage!)
    manifest.add_sample(
        SampleRecord(sample_id="val_1", file_path="v1.jpg", split=SplitKind.VAL, image_hash="hash_same_123")
    )

    violations = guard.check_manifest(manifest)
    assert len(violations) >= 1
    v_exact = [v for v in violations if v.violation_type == ViolationType.EXACT_CONTENT_DUPLICATE]
    assert len(v_exact) == 1
    assert v_exact[0].sample_id_a == "train_1"
    assert v_exact[0].sample_id_b == "val_1"

    # Test Near-Duplicate pHash leakage
    sample_hashes = {
        "train_1": 0b1010101010101010,
        "val_1": 0b1010101010101011, # Hamming dist = 1
    }
    violations_phash = guard.check_manifest(manifest, sample_hashes=sample_hashes)
    v_phash = [v for v in violations_phash if v.violation_type == ViolationType.NEAR_DUPLICATE_PHASH]
    assert len(v_phash) == 1
    assert v_phash[0].metric_value == 1.0


def test_leakage_guard_shared_source_group():
    guard = LeakageGuard()
    manifest = DatasetManifest(dataset_name="group_leak_test")

    # Two frames from the same video sequence "field_video_42" placed in both Train and Val
    manifest.add_sample(
        SampleRecord(sample_id="t_seq", file_path="t.jpg", split=SplitKind.TRAIN, source_group="field_video_42")
    )
    manifest.add_sample(
        SampleRecord(sample_id="v_seq", file_path="v.jpg", split=SplitKind.VAL, source_group="field_video_42")
    )

    violations = guard.check_manifest(manifest)
    v_group = [v for v in violations if v.violation_type == ViolationType.SHARED_SOURCE_GROUP]
    assert len(v_group) == 1
    assert "field_video_42" in v_group[0].details

    # Resolutions
    res = guard.suggest_resolutions(violations, prefer_split=SplitKind.TRAIN)
    assert "v_seq" in res


# -----------------------------------------------------------------------------
# 6. Pseudo-Label Store & Provenance Tests
# -----------------------------------------------------------------------------

def test_pseudo_label_store_provenance_and_quality():
    store = PseudoLabelStore()

    # Generate synthetic mask inside bounding box
    img_h, img_w = 64, 64
    mask = np.zeros((img_h, img_w), dtype=np.float32)
    mask[20:44, 20:44] = 1.0 # 24x24 box

    bbox_norm = (0.5, 0.5, 0.375, 0.375) # matches 24x24 in 64x64
    q_score = store.compute_mask_quality(mask, bbox_norm, img_h, img_w)
    assert q_score > 0.70 # High containment and realistic area ratio

    rec = PseudoLabelRecord(
        pseudo_id="pl_001",
        sample_id="sample_abc",
        method_id="stv.cv.grabcut_segmenter.v1",
        method_version=1,
        quality_score=q_score,
        is_human_verified=False,
    )
    store.add_record(rec)

    assert len(store) == 1
    assert len(store.list_by_sample("sample_abc")) == 1
    assert store.compute_effective_weight_sum([rec]) == q_score

    # Gating: unverified pseudo-label cannot be promoted to GT without verification
    filtered_unverified = store.filter_for_training(min_quality=0.5, allow_unverified=False)
    assert len(filtered_unverified) == 0

    # Curator verification
    success = store.promote_to_ground_truth("pl_001", verified_by="lead_vision_engineer")
    assert success is True
    assert rec.is_human_verified is True
    filtered_verified = store.filter_for_training(min_quality=0.5, allow_unverified=False)
    assert len(filtered_verified) == 1


# -----------------------------------------------------------------------------
# 7. Annotation Geometry Validator & Repair Log Tests
# -----------------------------------------------------------------------------

def test_annotation_validator_inverted_and_clamped_boxes():
    validator = AnnotationValidator()
    manifest = DatasetManifest(dataset_name="val_test", classes={0: "target"})

    # 1. Inverted coordinates [0.8, 0.8, 0.2, 0.2] (x1, y1, x2, y2 inverted)
    # 2. Out of bounds coordinates [-0.02, 1.03]
    # 3. NaN coordinates
    sample = SampleRecord(
        sample_id="bad_ann_sample",
        file_path="dummy.jpg",
        split=SplitKind.TRAIN,
        annotations=[
            AnnotationRecord(class_id=0, annotation_type=AnnotationType.BBOX, coords=[0.5, 0.5, -0.2, 0.2]),
            AnnotationRecord(class_id=0, annotation_type=AnnotationType.BBOX, coords=[1.05, 0.5, 0.2, 0.2]),
            AnnotationRecord(class_id=0, annotation_type=AnnotationType.BBOX, coords=[float("nan"), 0.5, 0.2, 0.2]),
        ],
    )
    manifest.add_sample(sample)

    clean_manifest, issues = validator.validate_manifest(manifest, auto_repair=True)

    assert len(issues) == 3
    repaired_sample = clean_manifest.get_sample("bad_ann_sample")
    # NaN is rejected; 2 annotations remain
    assert len(repaired_sample.annotations) == 2

    issue_types = {i.issue_type for i in issues}
    assert IssueType.INVERTED_COORDINATES in issue_types
    assert IssueType.OUT_OF_BOUNDS in issue_types
    assert IssueType.NAN_INF_COORDINATE in issue_types


# -----------------------------------------------------------------------------
# 8. Sampling Policy Engine Tests
# -----------------------------------------------------------------------------

def test_sampling_policy_rarity_and_bounds():
    engine = SamplingPolicyEngine(alpha_hard=1.0, beta_rare=1.0, gamma_label=1.0, w_min=0.2, w_max=4.0)
    manifest = DatasetManifest(classes={0: "frequent", 1: "rare"})

    # 10 samples of class 0, 1 sample of class 1, 1 negative scene
    for i in range(10):
        manifest.add_sample(
            SampleRecord(sample_id=f"freq_{i}", file_path=f"f_{i}.jpg", annotations=[AnnotationRecord(class_id=0)])
        )
    manifest.add_sample(
        SampleRecord(sample_id="rare_0", file_path="r_0.jpg", annotations=[AnnotationRecord(class_id=1)])
    )
    manifest.add_sample(
        SampleRecord(sample_id="neg_0", file_path="n_0.jpg", annotations=[])
    )

    weights = engine.compute_sample_weights(manifest)
    assert len(weights) == 12

    # Rare sample weight must exceed frequent sample weight
    w_rare = weights["rare_0"].weight
    w_freq = weights["freq_0"].weight
    assert w_rare > w_freq

    # All weights respect [w_min, w_max]
    for sw in weights.values():
        assert engine.w_min <= sw.weight <= engine.w_max


# -----------------------------------------------------------------------------
# 9. Dataset Audit Report & Markdown Tests
# -----------------------------------------------------------------------------

def test_dataset_audit_report_generation():
    manifest = DatasetManifest(dataset_name="mission_survey", version="1.1.0", classes={0: "drone", 1: "car"})
    manifest.add_sample(
        SampleRecord(sample_id="s1", file_path="1.jpg", split=SplitKind.TRAIN, annotations=[AnnotationRecord(class_id=0)])
    )
    manifest.add_sample(
        SampleRecord(sample_id="s2", file_path="2.jpg", split=SplitKind.VAL, annotations=[AnnotationRecord(class_id=1, is_pseudo=True)])
    )

    summary = DatasetAuditReport.run_audit(manifest)
    assert summary.total_samples == 2
    assert summary.split_counts["train"] == 1
    assert summary.split_counts["val"] == 1
    assert summary.pseudo_label_count == 1
    assert summary.ground_truth_count == 1
    assert summary.leakage_violation_count == 0

    md = DatasetAuditReport.format_markdown_report(summary)
    assert "# 📊 SpaceTeknopoliVision Dataset Intelligence Audit" in md
    assert "mission_survey" in md
    assert "Zero cross-split leakage detected" in md


# -----------------------------------------------------------------------------
# 10. DatasetBuilder to_manifest Interoperability
# -----------------------------------------------------------------------------

def test_dataset_builder_to_manifest_interop(tmp_path):
    yaml_path = DatasetBuilder.create_synthetic_dataset(tmp_path / "builder_interop", num_train=2, num_val=1)
    manifest = DatasetBuilder.to_manifest(yaml_path)

    assert isinstance(manifest, DatasetManifest)
    assert len(manifest) == 3
    assert len(manifest.filter_by_split(SplitKind.TRAIN)) == 2
    assert len(manifest.filter_by_split(SplitKind.VAL)) == 1
