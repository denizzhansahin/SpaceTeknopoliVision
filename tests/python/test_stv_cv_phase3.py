"""
Unit tests for STV-CV Phase 3 (Faz 17.2.C):
Geometric Transforms, Brown-Conrady Lens Undistortion, Pyramidal LK Optical Flow,
ZNCC Template Matching, and Poisson Seamless Cloning.
"""

import unittest
import numpy as np

import spaceteknopolivision.cv as stv_cv
from spaceteknopolivision.engine.vision_engine import VisionEngine


class TestSTVCVPhase3(unittest.TestCase):

    def test_detect_subpixel_corners(self):
        """Test Shi-Tomasi corner detection with 2D Taylor-Hessian subpixel refinement."""
        img = np.zeros((60, 60), dtype=np.uint8)
        # Create a bright square
        img[20:45, 20:45] = 255

        corners = stv_cv.detect_subpixel_corners(img, max_corners=20, quality_level=0.05, min_distance=5.0)
        self.assertGreaterEqual(len(corners), 4)

        # Corners should be near (20, 20), (44, 20), (20, 44), (44, 44)
        found_tl = any(abs(c[0] - 20) <= 2.5 and abs(c[1] - 20) <= 2.5 for c in corners)
        found_br = any(abs(c[0] - 44) <= 2.5 and abs(c[1] - 44) <= 2.5 for c in corners)
        self.assertTrue(found_tl, "Top-left corner not found")
        self.assertTrue(found_br, "Bottom-right corner not found")

    def test_calc_optical_flow_pyr_lk(self):
        """Test Pyramidal Lucas-Kanade optical flow tracking with forward-backward validation."""
        h, w = 64, 64
        prev_img = np.full((h, w), 50, dtype=np.uint8)
        # 24x24 textured patch
        for y in range(18, 42):
            for x in range(18, 42):
                prev_img[y, x] = (100 + (x * 13 + y * 7) % 150)

        # Shift patch by dx=+2, dy=+1
        next_img = np.full((h, w), 50, dtype=np.uint8)
        next_img[19:43, 20:44] = prev_img[18:42, 18:42]

        pts = np.array([[30.0, 30.0]], dtype=np.float32)
        next_pts, status = stv_cv.calc_optical_flow_pyr_lk(prev_img, next_img, pts, win_size=15, max_level=2)

        self.assertEqual(len(status), 1)
        self.assertEqual(status[0], 1)
        self.assertAlmostEqual(float(next_pts[0, 0]), 32.0, delta=0.75)
        self.assertAlmostEqual(float(next_pts[0, 1]), 31.0, delta=0.75)

    def test_estimate_homography_and_warp(self):
        """Test Hartley SVD DLT homography estimation and bilinear warp."""
        src_pts = np.array([
            [10.0, 10.0],
            [50.0, 10.0],
            [50.0, 50.0],
            [10.0, 50.0]
        ], dtype=np.float32)

        # Scaled (2x) and shifted (+10, +20)
        dst_pts = np.array([
            [30.0, 40.0],
            [110.0, 40.0],
            [110.0, 120.0],
            [30.0, 120.0]
        ], dtype=np.float32)

        H, inliers = stv_cv.estimate_homography(src_pts, dst_pts, ransac_thresh=2.0)
        self.assertIsNotNone(H)
        self.assertEqual(np.sum(inliers), 4)

        # Test warping
        src_img = np.full((60, 60), 200, dtype=np.uint8)
        warped = stv_cv.warp_perspective(src_img, H, (140, 140), border_val=0)

        # Center of destination rectangle (70, 80) should be near 200
        self.assertAlmostEqual(float(warped[80, 70]), 200.0, delta=5.0)

    def test_lens_undistort_brown_conrady(self):
        """Test camera matrix Brown-Conrady LUT generation and image undistortion."""
        K = np.array([
            [30.0, 0.0, 16.0],
            [0.0, 30.0, 16.0],
            [0.0, 0.0, 1.0]
        ], dtype=np.float32)
        dist = [0.05, 0.01, 0.0, 0.0, 0.0]

        map_x, map_y = stv_cv.build_undistort_lut(32, 32, K, dist)
        self.assertEqual(map_x.shape, (32, 32))
        self.assertEqual(map_y.shape, (32, 32))

        img = np.full((32, 32, 3), 128, dtype=np.uint8)
        undistorted = stv_cv.undistort_image(img, K, dist)
        self.assertEqual(undistorted.shape, (32, 32, 3))
        self.assertAlmostEqual(float(undistorted[16, 16, 0]), 128.0, delta=5.0)

    def test_match_template_zncc(self):
        """Test integral-accelerated zero-normalized cross correlation."""
        img = np.full((50, 50), 40, dtype=np.uint8)
        # Distinct 6x6 template
        tmpl = np.array([
            [240, 20, 20, 20, 20, 20],
            [20, 240, 20, 20, 20, 20],
            [20, 20, 240, 20, 20, 20],
            [20, 20, 20, 240, 20, 20],
            [20, 20, 20, 20, 240, 20],
            [20, 20, 20, 20, 20, 240]
        ], dtype=np.uint8)

        # Embed template at (x=16, y=22)
        img[22:28, 16:22] = tmpl

        score_map, info = stv_cv.match_template_zncc(img, tmpl)
        self.assertEqual(score_map.shape, (45, 45))
        self.assertAlmostEqual(info["max_val"], 1.0, delta=0.01)
        self.assertEqual(info["max_loc"], (16, 22))

    def test_blend_poisson_seamless(self):
        """Test Poisson PDE seamless cloning with Dirichlet boundary conditions."""
        dst = np.full((40, 40, 3), 60, dtype=np.uint8)
        src = np.full((12, 12, 3), 220, dtype=np.uint8)
        mask = np.zeros((12, 12), dtype=np.uint8)
        mask[2:10, 2:10] = 255

        out = stv_cv.blend_poisson_seamless(src, dst, mask, offset=(10, 10), mode="normal", max_iters=35)
        self.assertEqual(out.shape, (40, 40, 3))

        # Boundary outside mask should strictly match destination (60)
        self.assertEqual(int(out[9, 15, 0]), 60)
        self.assertEqual(int(out[10, 10, 0]), 60)

        # Interior blended area should be smoothly integrated between 60 and 220
        self.assertGreater(int(out[15, 15, 0]), 50)
        self.assertLess(int(out[15, 15, 0]), 230)

    def test_vision_engine_integration(self):
        """Test VisionEngine helper integrations for Phase 3."""
        engine = VisionEngine()
        img = np.zeros((40, 40, 3), dtype=np.uint8)
        img[10:30, 10:30] = 255

        corners = engine.detect_corners(img, max_corners=10)
        self.assertIsInstance(corners, np.ndarray)

        K = np.eye(3, dtype=np.float32) * 20.0
        K[0, 2] = 20.0
        K[1, 2] = 20.0
        K[2, 2] = 1.0
        undist = engine.undistort_camera(img, K, [0.01, 0.0, 0.0, 0.0, 0.0])
        self.assertEqual(undist.shape, (40, 40, 3))


if __name__ == "__main__":
    unittest.main()
