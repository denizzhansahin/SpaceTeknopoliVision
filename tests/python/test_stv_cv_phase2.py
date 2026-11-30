"""
STV-CV Phase 2 Unit Tests:
Verifies Scharr-Canny, BBDT Connected Components, Hu Moments,
Exact Euclidean Distance Transform (EDT), Hough Primitives,
and DetectionResult mask refinement without any external vision dependencies.
"""

import unittest
import numpy as np
import torch

import spaceteknopolivision.cv as stv_cv
from spaceteknopolivision.engine.vision_engine import DetectionResult


class TestSTVCVPhase2(unittest.TestCase):

    def test_canny_scharr(self):
        # 32x32 image with bright rectangle in center
        img = np.full((32, 32), 20, dtype=np.uint8)
        img[10:22, 10:22] = 220

        edges = stv_cv.canny_scharr(img, low_thresh=100.0, high_thresh=300.0, use_scharr=True)

        self.assertEqual(edges.shape, (32, 32))
        self.assertEqual(edges.dtype, np.uint8)

        # Center should be flat (0 edges)
        self.assertEqual(edges[16, 16], 0)

        # Perimeter must have detected edges
        edge_count = np.count_nonzero(edges == 255)
        self.assertGreater(edge_count, 20)

    def test_connected_components_bbdt_and_moments(self):
        mask = np.zeros((32, 32), dtype=np.uint8)

        # Component 1: 4x4 square at (4, 4) -> area 16
        mask[4:8, 4:8] = 255

        # Component 2: 8x2 horizontal bar at (20, 16) -> area 16
        mask[20:22, 16:24] = 255

        labels, stats = stv_cv.connected_components_with_moments(mask, min_area=5)

        self.assertEqual(len(stats), 2)
        self.assertEqual(stats[0]["area"], 16)
        self.assertEqual(stats[1]["area"], 16)

        # Centroids
        self.assertAlmostEqual(stats[0]["centroid_x"], 5.5, delta=0.5)
        self.assertAlmostEqual(stats[0]["centroid_y"], 5.5, delta=0.5)

        # Square should have low eccentricity (< 0.2)
        self.assertLess(stats[0]["eccentricity"], 0.2)
        # Bar should have high eccentricity (> 0.8)
        self.assertGreater(stats[1]["eccentricity"], 0.8)

        # Hu moments
        self.assertEqual(len(stats[0]["hu_moments"]), 7)
        self.assertGreater(stats[0]["hu_moments"][0], 0.0)

    def test_distance_transform_edt_and_seeds(self):
        mask = np.zeros((16, 16), dtype=np.uint8)
        # 8x8 block in the center: (4:12, 4:12)
        mask[4:12, 4:12] = 255

        dist = stv_cv.distance_transform_edt(mask)

        self.assertEqual(dist.shape, (16, 16))
        # Background pixels have 0 distance
        self.assertAlmostEqual(dist[0, 0], 0.0, places=4)
        self.assertAlmostEqual(dist[2, 2], 0.0, places=4)

        # Immediate outer edge has distance 1.0
        self.assertAlmostEqual(dist[4, 4], 1.0, places=4)

        # Center has distance ~ 4.0
        self.assertGreaterEqual(dist[7, 7], 3.5)

        # Watershed seeds should extract center
        seeds = stv_cv.extract_watershed_seeds(dist, min_dist=2.0, min_peak_val=3.0)
        self.assertGreaterEqual(len(seeds), 1)
        sx, sy = seeds[0]
        self.assertTrue(6 <= sx <= 9 and 6 <= sy <= 9)

    def test_hough_lines_and_circles(self):
        # Line test: Horizontal line at y=15
        edges = np.zeros((40, 40), dtype=np.uint8)
        gy = np.zeros((40, 40), dtype=np.int16)
        gx = np.zeros((40, 40), dtype=np.int16)

        edges[15, 5:35] = 255
        gy[15, 5:35] = 1000

        lines = stv_cv.detect_hough_lines(edges, gx, gy, threshold=15, min_line_len=10.0)
        self.assertGreaterEqual(len(lines), 1)
        self.assertAlmostEqual(lines[0]["y1"], 15.0, delta=2.0)
        self.assertAlmostEqual(lines[0]["y2"], 15.0, delta=2.0)

        # Circle test: Circle at (20, 20) with radius 10
        c_edges = np.zeros((40, 40), dtype=np.uint8)
        c_gx = np.zeros((40, 40), dtype=np.int16)
        c_gy = np.zeros((40, 40), dtype=np.int16)

        for deg in range(0, 360, 5):
            rad = deg * 3.14159 / 180.0
            x = int(round(20.0 + 10.0 * np.cos(rad)))
            y = int(round(20.0 + 10.0 * np.sin(rad)))
            if 0 <= x < 40 and 0 <= y < 40:
                c_edges[y, x] = 255
                c_gx[y, x] = int(100.0 * np.cos(rad))
                c_gy[y, x] = int(100.0 * np.sin(rad))

        circles = stv_cv.detect_hough_circles(c_edges, c_gx, c_gy, min_radius=5.0, max_radius=15.0, threshold=10)
        self.assertGreaterEqual(len(circles), 1)
        self.assertAlmostEqual(circles[0]["cx"], 20.0, delta=2.0)
        self.assertAlmostEqual(circles[0]["cy"], 20.0, delta=2.0)
        self.assertAlmostEqual(circles[0]["radius"], 10.0, delta=2.0)

    def test_detection_result_refine_masks(self):
        # Create dummy detection result with a mask that has a small isolated noise speck
        orig_img = np.zeros((32, 32, 3), dtype=np.uint8)
        boxes = torch.tensor([[4.0, 4.0, 12.0, 12.0]])
        scores = torch.tensor([0.95])
        labels = torch.tensor([0])

        mask = np.zeros((32, 32), dtype=np.float32)
        # Main object mask (8x8 = 64 pixels)
        mask[4:12, 4:12] = 1.0
        # Noisy speckle (1 pixel at (28, 28))
        mask[28, 28] = 1.0

        masks_tensor = torch.from_numpy(mask).unsqueeze(0)

        res = DetectionResult(
            orig_img=orig_img,
            boxes=boxes,
            scores=scores,
            labels=labels,
            masks=masks_tensor
        )

        # Refine with min_area = 10
        refined = res.refine_masks(min_area=10, smooth_with_edt=False)
        self.assertIsNotNone(refined.masks)

        ref_mask_np = refined.masks[0].cpu().numpy()
        # Main object preserved
        self.assertTrue(ref_mask_np[8, 8] > 0)
        # Noisy speckle eliminated!
        self.assertEqual(ref_mask_np[28, 28], 0)


if __name__ == "__main__":
    unittest.main()
