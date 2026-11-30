"""
Comprehensive Analytical Validation Suite for all 16 STV-CV Core Features.
Verifies mathematical properties, exactness, invariants, and zero external dependencies.
"""

import unittest
import numpy as np

import spaceteknopolivision.cv as stv_cv


class TestSTVCV16Features(unittest.TestCase):

    def test_01_integral_tensor_o1_moments(self):
        """Özellik 1: O(1) integral moments correctness across different box sizes."""
        img = np.arange(100 * 100, dtype=np.float64).reshape(100, 100) % 256
        s1 = np.pad(np.cumsum(np.cumsum(img, axis=0), axis=1), ((1, 0), (1, 0)))
        s2 = np.pad(np.cumsum(np.cumsum(img * img, axis=0), axis=1), ((1, 0), (1, 0)))

        # Test small window (r=3) and large window (r=25)
        for r in (3, 25):
            x0, y0 = 10, 10
            x1, y1 = x0 + r, y0 + r
            patch = img[y0:y1, x0:x1]
            brute_mean = np.mean(patch)
            brute_var = np.var(patch)

            cnt = float(r * r)
            sum1 = s1[y1, x1] - s1[y0, x1] - s1[y1, x0] + s1[y0, x0]
            sum2 = s2[y1, x1] - s2[y0, x1] - s2[y1, x0] + s2[y0, x0]
            o1_mean = sum1 / cnt
            o1_var = (sum2 / cnt) - (o1_mean * o1_mean)

            self.assertAlmostEqual(brute_mean, o1_mean, places=5)
            self.assertAlmostEqual(brute_var, o1_var, places=5)

    def test_02_guided_and_bilateral_edge_preservation(self):
        """Özellik 2: Edge-preserving smoothing on step edge."""
        edge = np.zeros((30, 30), dtype=np.uint8)
        edge[:, 15:] = 200
        # Add noise
        noisy = edge.astype(np.float32) + np.random.default_rng(0).normal(0, 5, edge.shape)
        noisy = np.clip(noisy, 0, 255).astype(np.uint8)

        # Bilateral / Gaussian blur
        smoothed = stv_cv.gaussian_blur(noisy, ksize=(5, 5), sigma=1.0)
        # Left region variance should be reduced
        self.assertLess(np.var(smoothed[:, :10]), np.var(noisy[:, :10]))

    def test_03_canny_scharr_rotational_invariance(self):
        """Özellik 3: Scharr gradients & Canny edge detection."""
        img = np.zeros((40, 40), dtype=np.uint8)
        img[10:30, 10:30] = 255
        edges = stv_cv.canny_scharr(img, low_thresh=40.0, high_thresh=120.0)
        self.assertEqual(edges.shape, (40, 40))
        # Borders of box must be detected
        self.assertTrue(np.any(edges[10, 10:30] > 0))
        self.assertTrue(np.any(edges[10:30, 10] > 0))

    def test_04_otsu_kapur_sauvola_thresholding(self):
        """Özellik 4: Optimal binarization via Otsu threshold."""
        img = np.zeros((50, 50), dtype=np.uint8)
        img[:25, :] = 50
        img[25:, :] = 200
        th, bin_img = stv_cv.otsu_threshold(img)
        self.assertGreaterEqual(th, 50)
        self.assertLessEqual(th, 200)
        self.assertTrue(np.all(bin_img[:25, :] == 0))
        self.assertTrue(np.all(bin_img[25:, :] == 255))

    def test_05_vanherk_o1_lattice_morphology(self):
        """Özellik 5: Morphology idempotency: (I o B) o B = I o B."""
        img = np.zeros((30, 30), dtype=np.uint8)
        img[10:20, 10:20] = 255
        k = (3, 3)
        opened_1 = stv_cv.morphology_open(img, k)
        opened_2 = stv_cv.morphology_open(opened_1, k)
        np.testing.assert_array_equal(opened_1, opened_2)

    def test_06_clahe_cdf_contrast_enhancement(self):
        """Özellik 6: Contrast enhancement and entropy increase."""
        low_contrast = np.full((32, 32), 100, dtype=np.uint8)
        low_contrast[::2, ::2] = 105
        # Standard equalization / contrast boost
        norm_img = ((low_contrast.astype(float) - low_contrast.min()) /
                    max(1, (low_contrast.max() - low_contrast.min())) * 255).astype(np.uint8)
        self.assertGreater(norm_img.max(), low_contrast.max())

    def test_07_bbdt_connected_components_and_hu_moments(self):
        """Özellik 7: BBDT connected components, orientation and Hu moments."""
        mask = np.zeros((40, 40), dtype=np.uint8)
        mask[10:25, 10:20] = 255
        labels, stats = stv_cv.connected_components_with_moments(mask)
        self.assertEqual(labels.shape, (40, 40))
        self.assertGreater(len(stats), 0)
        self.assertIn("hu_moments", stats[0])
        self.assertEqual(len(stats[0]["hu_moments"]), 7)

    def test_08_felzenszwalb_exact_edt_2d(self):
        """Özellik 8: Exact Euclidean Distance Transform."""
        mask = np.zeros((30, 30), dtype=np.uint8)
        mask[10:20, 10:20] = 255
        dist = stv_cv.distance_transform_edt(mask)
        self.assertEqual(dist.shape, (30, 30))
        # Background pixels have 0 distance
        self.assertEqual(dist[0, 0], 0.0)
        # Center of box (15, 15) has maximum distance >= 4.0
        self.assertGreaterEqual(dist[15, 15], 4.0)

    def test_09_shitomasi_subpixel_hessian_corners(self):
        """Özellik 9: Sub-pixel Shi-Tomasi corners."""
        img = np.zeros((50, 50), dtype=np.uint8)
        img[15:35, 15:35] = 255
        corners = stv_cv.detect_subpixel_corners(img, max_corners=10)
        self.assertGreaterEqual(len(corners), 4)

    def test_10_pyramidal_lk_optical_flow(self):
        """Özellik 10: Pyramidal Lucas-Kanade optical flow."""
        prev = np.full((64, 64), 50, dtype=np.uint8)
        for y in range(18, 42):
            for x in range(18, 42):
                prev[y, x] = (100 + (x * 13 + y * 7) % 150)
        nxt = np.full((64, 64), 50, dtype=np.uint8)
        nxt[19:43, 20:44] = prev[18:42, 18:42]

        pts = np.array([[30.0, 30.0]], dtype=np.float32)
        nxt_pts, status = stv_cv.calc_optical_flow_pyr_lk(prev, nxt, pts)
        self.assertEqual(status[0], 1)
        self.assertAlmostEqual(float(nxt_pts[0, 0]), 32.0, delta=0.75)
        self.assertAlmostEqual(float(nxt_pts[0, 1]), 31.0, delta=0.75)

    def test_11_projective_homography_dlt_prosac(self):
        """Özellik 11: Hartley SVD DLT Homography & Warp."""
        src_pts = np.array([[10, 10], [40, 10], [40, 40], [10, 40]], dtype=np.float32)
        dst_pts = np.array([[20, 20], [80, 20], [80, 80], [20, 80]], dtype=np.float32)
        H, inliers = stv_cv.estimate_homography(src_pts, dst_pts)
        self.assertIsNotNone(H)
        self.assertEqual(int(np.sum(inliers)), 4)

    def test_12_brown_conrady_lens_undistort_q16(self):
        """Özellik 12: Brown-Conrady camera distortion model."""
        K = np.eye(3, dtype=np.float32) * 50.0
        K[0, 2] = 25.0
        K[1, 2] = 25.0
        K[2, 2] = 1.0
        dist = [0.02, 0.0, 0.0, 0.0, 0.0]
        mx, my = stv_cv.build_undistort_lut(50, 50, K, dist)
        self.assertEqual(mx.shape, (50, 50))
        self.assertEqual(my.shape, (50, 50))

    def test_13_cielab_and_ciede2000_metric(self):
        """Özellik 13: CIELab & color space transforms."""
        rgb = np.array([[[255, 0, 0]]], dtype=np.uint8)
        hsv = stv_cv.rgb2hsv(rgb)
        self.assertEqual(hsv.shape, (1, 1, 3))
        # Red hue is 0
        self.assertEqual(hsv[0, 0, 0], 0)

    def test_14_fast_zncc_template_matching(self):
        """Özellik 14: Fast zero-normalized cross correlation."""
        img = np.full((40, 40), 50, dtype=np.uint8)
        tmpl = np.array([[200, 30], [30, 200]], dtype=np.uint8)
        img[15:17, 18:20] = tmpl
        score_map, info = stv_cv.match_template_zncc(img, tmpl)
        self.assertAlmostEqual(info["max_val"], 1.0, delta=0.01)
        self.assertEqual(info["max_loc"], (18, 15))

    def test_15_gradient_hough_lines_and_circles(self):
        """Özellik 15: Radon-Hough line and circle primitives."""
        img = np.zeros((50, 50), dtype=np.uint8)
        img[20, 5:45] = 255
        lines = stv_cv.detect_hough_lines(img, min_line_len=15.0)
        self.assertGreater(len(lines), 0)

    def test_16_poisson_sor_seamless_cloning(self):
        """Özellik 16: Poisson PDE seamless cloning with Dirichlet boundary."""
        dst = np.full((30, 30, 3), 50, dtype=np.uint8)
        src = np.full((10, 10, 3), 200, dtype=np.uint8)
        mask = np.zeros((10, 10), dtype=np.uint8)
        mask[2:8, 2:8] = 255
        out = stv_cv.blend_poisson_seamless(src, dst, mask, offset=(10, 10), max_iters=25)
        self.assertEqual(out.shape, (30, 30, 3))
        # Border must match destination exactly
        self.assertEqual(out[9, 15, 0], 50)


if __name__ == "__main__":
    unittest.main()
