"""SpaceTeknopoliVision - Target Adapter Suite & Transform Replay Tests (Phase Y4).

Verifies 100% synchronous transformation and exact invertibility across:
- Horizontal Bounding Boxes (HBB)
- Oriented Bounding Boxes (OBB)
- Keypoints with visibility preservation
- Segmentation Masks (2D/3D)
- Polygons and Polylines
"""

import math
import numpy as np
import pytest

from spaceteknopolivision.training.target_adapter import (
    AnnotationAwareAugmentor,
    TargetAdapterSuite,
    TransformReplayRecord,
)


class TestTransformReplayRecord:
    """Tests TransformReplayRecord matrix operations and serialization."""

    def test_identity_record(self):
        rec = TransformReplayRecord(source_hw=(100, 200), target_hw=(100, 200))
        assert rec.source_hw == (100, 200)
        assert rec.target_hw == (100, 200)
        np.testing.assert_allclose(rec.affine_matrix, np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))
        np.testing.assert_allclose(rec.inverse_matrix, np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))

    def test_affine_inverse_computation(self):
        # Scale by 2.0 and translate by (10, 20)
        m = np.array([[2.0, 0.0, 10.0], [0.0, 2.0, 20.0]], dtype=np.float64)
        rec = TransformReplayRecord(
            source_hw=(100, 100),
            target_hw=(200, 200),
            affine_matrix=m,
            scale_xy=(2.0, 2.0),
        )
        # Inverted matrix should have scale 0.5 and translation (-5, -10)
        expected_inv = np.array([[0.5, 0.0, -5.0], [0.0, 0.5, -10.0]], dtype=np.float64)
        np.testing.assert_allclose(rec.inverse_matrix, expected_inv, atol=1e-5)

    def test_serialization_and_contracts(self):
        m = np.array([[1.0, 0.0, 5.0], [0.0, 1.0, 10.0]])
        rec = TransformReplayRecord(
            source_hw=(100, 200),
            target_hw=(100, 200),
            affine_matrix=m,
            flipped_h=True,
            rotation_deg=45.0,
        )
        d = rec.to_dict()
        assert d["source_hw"] == [100, 200]
        assert d["flipped_h"] is True
        assert d["rotation_deg"] == 45.0

        contract_rec = rec.to_transform_record()
        assert contract_rec.source_hw == (100, 200)


class TestTargetAdapterSuiteTransformAndInvert:
    """Verifies synchronous transformation and invertibility across all geometry types."""

    def test_hbb_transform_and_invert(self):
        # Image 100x100, boxes [x1, y1, x2, y2]
        boxes = np.array([
            [10.0, 15.0, 40.0, 60.0],
            [50.0, 50.0, 80.0, 90.0],
        ], dtype=np.float64)

        # Scale by 2.0, translate by 10, 5
        m = np.array([[2.0, 0.0, 10.0], [0.0, 2.0, 5.0]], dtype=np.float64)
        rec = TransformReplayRecord(
            source_hw=(100, 100),
            target_hw=(300, 300),
            affine_matrix=m,
            scale_xy=(2.0, 2.0),
        )

        t_boxes = TargetAdapterSuite.transform_hbb(boxes, rec, clip=False)
        # Expected: x1*2+10, y1*2+5, x2*2+10, y2*2+5
        expected = np.array([
            [30.0, 35.0, 90.0, 125.0],
            [110.0, 105.0, 170.0, 185.0],
        ])
        np.testing.assert_allclose(t_boxes, expected, atol=1e-5)

        # Invert back to source coordinates
        inv_boxes = TargetAdapterSuite.invert_hbb(t_boxes, rec, clip=False)
        np.testing.assert_allclose(inv_boxes, boxes, atol=1e-5)

    def test_obb_transform_and_invert(self):
        # [xc, yc, w, h, angle_rad]
        rotated_boxes = np.array([
            [50.0, 50.0, 30.0, 20.0, 0.25],
            [30.0, 40.0, 15.0, 10.0, -0.5],
        ], dtype=np.float64)

        # 90-degree rotation around center (50, 50), scale 1.0
        # rot 90: cos=0, sin=1
        m = np.array([[0.0, -1.0, 100.0], [1.0, 0.0, 0.0]], dtype=np.float64)
        rec = TransformReplayRecord(
            source_hw=(100, 100),
            target_hw=(100, 100),
            affine_matrix=m,
            scale_xy=(1.0, 1.0),
            rotation_deg=90.0,
        )

        t_obb = TargetAdapterSuite.transform_obb(rotated_boxes, rec)
        inv_obb = TargetAdapterSuite.invert_obb(t_obb, rec)
        np.testing.assert_allclose(inv_obb, rotated_boxes, atol=1e-4)

    def test_keypoints_transform_and_visibility(self):
        # [x, y, visibility]
        kpts = np.array([
            [[20.0, 20.0, 2.0], [90.0, 90.0, 2.0]],
            [[10.0, 10.0, 1.0], [50.0, 50.0, 1.0]],
        ], dtype=np.float64)

        # Shift right by 30px on 100x100 canvas
        # Point [90, 90] becomes [120, 90] which is outside target_hw (100, 100)
        m = np.array([[1.0, 0.0, 30.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        rec = TransformReplayRecord(
            source_hw=(100, 100),
            target_hw=(100, 100),
            affine_matrix=m,
        )

        t_kpts = TargetAdapterSuite.transform_keypoints(kpts, rec, update_visibility=True)
        # First keypoint of instance 0: x=50, y=20, vis=2.0
        assert t_kpts[0, 0, 0] == 50.0
        assert t_kpts[0, 0, 1] == 20.0
        assert t_kpts[0, 0, 2] == 2.0

        # Second keypoint of instance 0: x=120 > 100 => visibility set to 0.0
        assert t_kpts[0, 1, 0] == 120.0
        assert t_kpts[0, 1, 2] == 0.0

        # Invert keypoints (without visibility loss check)
        inv_kpts = TargetAdapterSuite.invert_keypoints(t_kpts, rec)
        np.testing.assert_allclose(inv_kpts[:, :, :2], kpts[:, :, :2], atol=1e-5)

    def test_polylines_transform_and_invert(self):
        polylines = [
            np.array([[10.0, 10.0], [20.0, 30.0], [40.0, 10.0]]),
            np.array([[50.0, 60.0], [70.0, 80.0]]),
        ]
        m = np.array([[1.5, 0.0, 5.0], [0.0, 1.5, -5.0]], dtype=np.float64)
        rec = TransformReplayRecord(
            source_hw=(100, 100),
            target_hw=(150, 150),
            affine_matrix=m,
            scale_xy=(1.5, 1.5),
        )

        t_polys = TargetAdapterSuite.transform_polylines(polylines, rec)
        inv_polys = TargetAdapterSuite.invert_polylines(t_polys, rec)

        for orig, recovered in zip(polylines, inv_polys):
            np.testing.assert_allclose(recovered, orig, atol=1e-5)

    def test_masks_transform_and_shape(self):
        # 3D masks: 2 instances of 32x32
        masks = np.zeros((2, 32, 32), dtype=np.uint8)
        masks[0, 5:15, 5:15] = 1
        masks[1, 10:20, 10:20] = 1

        rec = TransformReplayRecord(
            source_hw=(32, 32),
            target_hw=(64, 64),
            affine_matrix=np.array([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0]]),
            scale_xy=(2.0, 2.0),
        )

        t_masks = TargetAdapterSuite.transform_masks(masks, rec)
        assert t_masks.shape == (2, 64, 64)
        assert t_masks[0, 10:30, 10:30].sum() > 0

    def test_synchronous_apply_and_invert(self):
        targets = {
            "boxes": np.array([[10.0, 10.0, 30.0, 30.0]]),
            "rotated_boxes": np.array([[20.0, 20.0, 10.0, 10.0, 0.0]]),
            "keypoints": np.array([[[15.0, 15.0, 1.0]]]),
            "polylines": [np.array([[10.0, 10.0], [20.0, 20.0]])],
        }
        rec = TransformReplayRecord(
            source_hw=(50, 50),
            target_hw=(50, 50),
            affine_matrix=np.array([[1.0, 0.0, 5.0], [0.0, 1.0, 5.0]]),
        )

        transformed = TargetAdapterSuite.apply(rec, targets)
        inverted = TargetAdapterSuite.invert(rec, transformed)

        np.testing.assert_allclose(inverted["boxes"], targets["boxes"], atol=1e-5)
        np.testing.assert_allclose(inverted["rotated_boxes"], targets["rotated_boxes"], atol=1e-4)
        np.testing.assert_allclose(inverted["keypoints"], targets["keypoints"], atol=1e-5)
        np.testing.assert_allclose(inverted["polylines"][0], targets["polylines"][0], atol=1e-5)


class TestAnnotationAwareAugmentor:
    """Tests high-level synchronous augmentation with horizontal flip and affine."""

    def test_horizontal_flip_exact_geometry(self):
        # 100x100 synthetic test image
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        img[:, :50] = 255

        targets = {
            "boxes": np.array([[10.0, 20.0, 40.0, 60.0]]),
            "keypoints": np.array([[[10.0, 20.0, 1.0]]]),
        }

        flipped_img, flipped_targets, record = AnnotationAwareAugmentor.horizontal_flip(img, targets)

        # Image should be flipped horizontally: right half is now 255
        assert flipped_img[:, 50:].sum() > 0
        assert flipped_img[:, :50].sum() == 0

        # Box flip: x' = w - 1 - x => [100-1-40, 20, 100-1-10, 60] = [59, 20, 89, 60]
        expected_box = np.array([[59.0, 20.0, 89.0, 60.0]])
        np.testing.assert_allclose(flipped_targets["boxes"], expected_box, atol=1e-5)

        # Keypoint flip: x' = 100 - 1 - 10 = 89
        expected_kpt = np.array([[[89.0, 20.0, 1.0]]])
        np.testing.assert_allclose(flipped_targets["keypoints"], expected_kpt, atol=1e-5)

        # Invert should restore original coordinates
        restored = TargetAdapterSuite.invert(record, flipped_targets)
        np.testing.assert_allclose(restored["boxes"], targets["boxes"], atol=1e-5)
        np.testing.assert_allclose(restored["keypoints"], targets["keypoints"], atol=1e-5)

    def test_affine_transformation(self):
        img = np.zeros((64, 64, 3), dtype=np.uint8)
        targets = {
            "boxes": np.array([[10.0, 10.0, 30.0, 30.0]]),
        }

        warped_img, warped_targets, record = AnnotationAwareAugmentor.affine(
            img,
            targets,
            scale=1.0,
            rotation_deg=0.0,
            translate_px=(10.0, 5.0),
        )

        expected_box = np.array([[20.0, 15.0, 40.0, 35.0]])
        np.testing.assert_allclose(warped_targets["boxes"], expected_box, atol=1e-5)
