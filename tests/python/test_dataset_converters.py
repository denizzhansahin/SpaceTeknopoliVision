"""Tests for Dataset Schema Converters (Phase Y3)."""

import json
from pathlib import Path
import pytest

from spaceteknopolivision.dataset import (
    AnnotationType,
    DatasetManifest,
    DatasetSchemaConverter,
    SplitKind,
)


class TestDatasetSchemaConverters:
    """Tests for DatasetSchemaConverter methods across extended task formats."""

    def test_from_semantic_masks(self, tmp_path: Path):
        img_dir = tmp_path / "images"
        mask_dir = tmp_path / "masks"
        img_dir.mkdir()
        mask_dir.mkdir()

        # Create dummy image and mask files
        (img_dir / "img1.png").write_bytes(b"dummy_image_data_1")
        (img_dir / "img2.png").write_bytes(b"dummy_image_data_2")
        (mask_dir / "img1_mask.png").write_bytes(b"dummy_mask_data_1")
        (mask_dir / "img2_mask.png").write_bytes(b"dummy_mask_data_2")

        manifest = DatasetSchemaConverter.from_semantic_masks(
            image_dir=img_dir,
            mask_dir=mask_dir,
            mask_suffix="_mask",
            class_names={0: "road", 1: "sidewalk"},
            split=SplitKind.VAL,
        )

        assert isinstance(manifest, DatasetManifest)
        assert len(manifest.samples) == 2
        for sample in manifest.samples.values():
            assert sample.split == SplitKind.VAL
            assert len(sample.annotations) == 1
            ann = sample.annotations[0]
            assert ann.annotation_type == AnnotationType.SEMANTIC_MASK
            assert "mask_path" in ann.attributes


    def test_from_coco_panoptic(self, tmp_path: Path):
        coco_data = {
            "categories": [
                {"id": 1, "name": "person", "isthing": 1},
                {"id": 2, "name": "sky", "isthing": 0},
            ],
            "images": [
                {"id": 42, "file_name": "000042.jpg", "height": 480, "width": 640},
            ],
            "annotations": [
                {
                    "image_id": 42,
                    "file_name": "000042.png",
                    "segments_info": [
                        {"id": 101, "category_id": 1, "isthing": 1, "area": 1200, "bbox": [10, 20, 50, 100]},
                        {"id": 201, "category_id": 2, "isthing": 0, "area": 5000, "bbox": [0, 0, 640, 200]},
                    ],
                }
            ],
        }

        manifest = DatasetSchemaConverter.from_coco_panoptic(
            panoptic_json_path=coco_data,
            panoptic_dir=str(tmp_path / "panoptic_maps"),
            image_dir=str(tmp_path / "images"),
            split=SplitKind.TRAIN,
        )

        assert len(manifest.samples) == 1
        sample = list(manifest.samples.values())[0]
        assert sample.height == 480
        assert sample.width == 640
        assert len(sample.annotations) == 2

        thing_ann = next(a for a in sample.annotations if a.class_id == 1)
        assert thing_ann.annotation_type == AnnotationType.PANOPTIC_SEGMENT
        assert thing_ann.attributes["is_thing"] is True
        assert thing_ann.attributes["segment_id"] == 101

        stuff_ann = next(a for a in sample.annotations if a.class_id == 2)
        assert stuff_ann.attributes["is_thing"] is False
        assert stuff_ann.attributes["segment_id"] == 201

    def test_from_coco_keypoints(self, tmp_path: Path):
        coco_kpts = {
            "categories": [
                {"id": 1, "name": "person", "keypoints": ["nose", "eye_l", "eye_r"]},
            ],
            "images": [
                {"id": 100, "file_name": "person100.jpg", "height": 300, "width": 400},
            ],
            "annotations": [
                {
                    "image_id": 100,
                    "category_id": 1,
                    "keypoints": [150.0, 100.0, 2, 145.0, 95.0, 2, 155.0, 95.0, 2],
                    "bbox": [130.0, 80.0, 40.0, 60.0],
                    "num_keypoints": 3,
                    "area": 2400.0,
                }
            ],
        }

        manifest = DatasetSchemaConverter.from_coco_keypoints(
            keypoints_json_path=coco_kpts,
            image_dir=str(tmp_path),
            split=SplitKind.TEST,
        )

        assert len(manifest.samples) == 1
        sample = list(manifest.samples.values())[0]
        assert sample.split == SplitKind.TEST
        assert len(sample.annotations) == 1
        ann = sample.annotations[0]
        assert ann.annotation_type == AnnotationType.KEYPOINTS
        assert len(ann.coords) == 9
        assert ann.attributes["num_keypoints"] == 3

    def test_from_retrieval_pairs(self):
        records = [
            {"image_path": "query_01.jpg", "entity_id": "shoe_nike_42", "is_query": True},
            {"image_path": "gallery_01.jpg", "entity_id": "shoe_nike_42", "is_query": False},
            {"image_path": "gallery_02.jpg", "entity_id": "shoe_adidas_10", "is_query": False},
        ]

        manifest = DatasetSchemaConverter.from_retrieval_pairs(records, split=SplitKind.VAL)
        assert len(manifest.samples) == 3
        for s in manifest.samples.values():
            assert s.split == SplitKind.VAL
            assert len(s.annotations) == 1
            ann = s.annotations[0]
            assert ann.annotation_type == AnnotationType.EMBEDDING
            assert "is_query" in ann.attributes
            assert "entity_name" in ann.attributes

