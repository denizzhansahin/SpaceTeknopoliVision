import unittest
import numpy as np

from spaceteknopolivision.cv import (
    compute_intensity_centroid,
    orb_feature_engine,
    sift_feature_engine,
    surf_feature_engine,
    approx_nn_index,
    bf_matcher,
)


class TestSTVCVPhase173B(unittest.TestCase):
    """
    Unit tests for Phase 17.3.B: ORB, SIFT, SURF, and FLANN-style ApproxNNIndex.
    Strictly zero external vision dependencies, pure Python/NumPy tests.
    """

    def test_intensity_centroid_cardinal_directions(self):
        patch_size = 31
        center = patch_size // 2

        # 1. Bright mass strictly to the right of center (x > center) -> theta ~ 0 deg
        patch_right = np.full((patch_size, patch_size), 10, dtype=np.uint8)
        patch_right[:, center + 1:] = 220
        angle_right = compute_intensity_centroid(patch_right)
        self.assertAlmostEqual(angle_right, 0.0, delta=1.0)

        # 2. Bright mass strictly to the bottom of center (y > center) -> theta ~ 90 deg
        patch_bottom = np.full((patch_size, patch_size), 10, dtype=np.uint8)
        patch_bottom[center + 1:, :] = 220
        angle_bottom = compute_intensity_centroid(patch_bottom)
        self.assertAlmostEqual(angle_bottom, 90.0, delta=1.0)

        # 3. Bright mass strictly to the top of center (y < center) -> theta ~ -90 deg
        patch_top = np.full((patch_size, patch_size), 10, dtype=np.uint8)
        patch_top[:center, :] = 220
        angle_top = compute_intensity_centroid(patch_top)
        self.assertAlmostEqual(angle_top, -90.0, delta=1.0)

    def test_orb_multiscale_pyramid_and_descriptor(self):
        width, height = 160, 160
        img = np.full((height, width), 25, dtype=np.uint8)
        # Small feature (10x10) and larger feature (40x40)
        img[25:36, 25:36] = 200
        img[70:111, 70:111] = 220

        kps, descriptors = orb_feature_engine(
            img,
            nfeatures=100,
            scale_factor=1.25,
            nlevels=4,
            fast_threshold=20
        )

        self.assertGreaterEqual(len(kps), 4)
        self.assertEqual(descriptors.shape[0], len(kps))
        self.assertEqual(descriptors.shape[1], 32)
        self.assertEqual(descriptors.dtype, np.uint8)

        # Check that we detect features at base level and higher octave levels
        octaves = [kp["octave"] for kp in kps]
        self.assertIn(0, octaves)
        self.assertTrue(any(oct > 0 for oct in octaves))

        # Check keypoint properties
        for kp in kps:
            self.assertTrue(0.0 <= kp["x"] <= width)
            self.assertTrue(0.0 <= kp["y"] <= height)
            self.assertTrue(-180.0 <= kp["angle"] <= 180.0)

    def test_sift_dog_extrema_and_descriptor_128(self):
        width, height = 120, 120
        # Synthetic Gaussian blob centered at (60, 60)
        cx, cy = 60.0, 60.0
        y_grid, x_grid = np.ogrid[:height, :width]
        d2 = (x_grid - cx) ** 2 + (y_grid - cy) ** 2
        blob = 30.0 + 190.0 * np.exp(-d2 / (2.0 * 4.0 * 4.0))
        img = np.clip(blob, 0.0, 255.0).astype(np.uint8)

        kps, descriptors = sift_feature_engine(
            img,
            n_octaves=3,
            n_scales=3,
            sigma=1.6,
            contrast_threshold=0.02,
            edge_ratio=10.0
        )

        self.assertGreater(len(kps), 0)
        self.assertEqual(descriptors.shape[0], len(kps))
        self.assertEqual(descriptors.shape[1], 128)
        self.assertEqual(descriptors.dtype, np.float32)

        # Verify center blob localization
        found_center = any(abs(kp["x"] - cx) <= 5.0 and abs(kp["y"] - cy) <= 5.0 for kp in kps)
        self.assertTrue(found_center)

        # Verify unit L2 normalization and bounds
        for i in range(descriptors.shape[0]):
            d = descriptors[i]
            self.assertFalse(np.any(np.isnan(d)))
            self.assertFalse(np.any(np.isinf(d)))
            self.assertTrue(np.all(d >= 0.0))
            self.assertTrue(np.all(d <= 1.0))
            l2_norm = float(np.linalg.norm(d))
            self.assertAlmostEqual(l2_norm, 1.0, delta=0.05)

    def test_surf_box_hessian_and_descriptor_64(self):
        width, height = 120, 120
        img = np.full((height, width), 30, dtype=np.uint8)
        # Synthetic checkerboard block
        for y in range(40, 81):
            for x in range(40, 81):
                if ((x // 6) + (y // 6)) % 2 == 0:
                    img[y, x] = 220

        kps, descriptors = surf_feature_engine(
            img,
            hessian_threshold=80.0,
            n_octaves=3,
            upright=False
        )

        self.assertGreater(len(kps), 0)
        self.assertEqual(descriptors.shape[0], len(kps))
        self.assertEqual(descriptors.shape[1], 64)
        self.assertEqual(descriptors.dtype, np.float32)

        # Verify L2 unit normalization
        for i in range(descriptors.shape[0]):
            d = descriptors[i]
            self.assertFalse(np.any(np.isnan(d)))
            self.assertFalse(np.any(np.isinf(d)))
            l2_norm = float(np.linalg.norm(d))
            self.assertAlmostEqual(l2_norm, 1.0, delta=0.05)

    def test_approx_nn_index_exact_retrieval(self):
        num_items = 150
        dims = 64
        rng = np.random.RandomState(12345)
        dataset = rng.uniform(-1.0, 1.0, size=(num_items, dims)).astype(np.float32)
        dataset /= np.linalg.norm(dataset, axis=1, keepdims=True)

        index = approx_nn_index(num_trees=4, checks=32, seed=42)
        index.build(dataset)

        # Query 5 exact elements from dataset
        target_indices = [0, 15, 42, 88, 140]
        queries = dataset[target_indices].copy()

        knn_results = index.knn_search(queries, k=1)
        self.assertEqual(len(knn_results), 5)

        for q_idx in range(5):
            top1 = knn_results[q_idx][0]
            self.assertEqual(top1["train_idx"], target_indices[q_idx])
            self.assertAlmostEqual(top1["distance"], 0.0, delta=0.001)

    def test_approx_nn_index_recall_against_exact(self):
        num_items = 200
        dims = 64
        num_queries = 25

        rng = np.random.RandomState(9999)
        dataset = rng.uniform(-1.0, 1.0, size=(num_items, dims)).astype(np.float32)
        queries = rng.uniform(-1.0, 1.0, size=(num_queries, dims)).astype(np.float32)

        index = approx_nn_index(num_trees=4, checks=48, seed=42)
        index.build(dataset)

        recall = index.compute_recall_against_exact(queries, k=1)
        self.assertGreaterEqual(recall, 0.80)

    def test_orb_and_bf_matcher_integration(self):
        # Create a synthetic image with two distinct corner features
        width, height = 120, 120
        img1 = np.full((height, width), 30, dtype=np.uint8)
        img1[30:50, 30:50] = 220
        img1[70:90, 70:90] = 200

        kps1, desc1 = orb_feature_engine(img1, fast_threshold=20)
        self.assertGreaterEqual(len(kps1), 4)

        # Query image is identical -> matches should have 0 distance
        matches = bf_matcher(desc1, desc1, k=1, metric="hamming", cross_check=True)
        self.assertGreaterEqual(len(matches), 4)
        for m in matches:
            self.assertEqual(m["distance"], 0.0)


if __name__ == "__main__":
    unittest.main()
