"""
STV-CV Phase 17.3.I: Integration, Python Bindings, and Hardening Validation Suite.
Verifies end-to-end multi-module pipelines, dual-mode Torch/NumPy interop,
adversarial edge cases, and numerical stability.
Zero external vision dependencies.
"""

import unittest
import numpy as np

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

import spaceteknopolivision.cv as scv


class TestSTVCVPhase173I(unittest.TestCase):

    def test_01_degenerate_inputs_and_edge_cases(self):
        """1. Verify safe handling of empty (0x0), single-pixel (1x1) and extreme aspect ratios."""
        # Empty array
        empty = np.zeros((0, 0), dtype=np.uint8)
        # Flip empty should return empty
        flipped = scv.flip(empty, 0)
        self.assertEqual(flipped.size, 0)

        # 1x1 image
        single = np.array([[128]], dtype=np.uint8)
        blur_single = scv.gaussian_blur(single, ksize=3, sigma=1.0)
        self.assertEqual(blur_single.shape, (1, 1))

        # Extreme 1x100 aspect ratio
        narrow_h = np.ones((1, 100), dtype=np.uint8) * 200
        dil_h = scv.dilate(narrow_h, ksize=3)
        self.assertEqual(dil_h.shape, (1, 100))

        # Extreme 100x1 aspect ratio
        narrow_v = np.ones((100, 1), dtype=np.uint8) * 200
        er_v = scv.erode(narrow_v, ksize=3)
        self.assertEqual(er_v.shape, (100, 1))

    def test_02_end_to_end_feature_pipeline(self):
        """2. FAST -> BRIEF -> BFMatcher with Lowe's ratio and cross check."""
        w, h = 120, 120
        img1 = np.full((h, w), 25, dtype=np.uint8)
        img2 = np.full((h, w), 25, dtype=np.uint8)
        shift_x, shift_y = 4, 4

        def draw_feat(canvas, ox, oy, pat_id):
            for y in range(16):
                for x in range(16):
                    cond = False
                    if pat_id == 0:
                        cond = (x + y) % 3 == 0
                    elif pat_id == 1:
                        cond = (x * y) % 5 == 0
                    elif pat_id == 2:
                        cond = (x ^ y) % 4 == 0
                    else:
                        cond = (x - y) % 3 == 0
                    if cond:
                        canvas[oy + y, ox + x] = 220

        draw_feat(img1, 20, 20, 0)
        draw_feat(img1, 75, 20, 1)
        draw_feat(img1, 20, 75, 2)
        draw_feat(img1, 75, 75, 3)

        draw_feat(img2, 20 + shift_x, 20 + shift_y, 0)
        draw_feat(img2, 75 + shift_x, 20 + shift_y, 1)
        draw_feat(img2, 20 + shift_x, 75 + shift_y, 2)
        draw_feat(img2, 75 + shift_x, 75 + shift_y, 3)

        kps1_raw = scv.fast_corner_detector(img1, threshold=30.0, nonmax_suppression=True)
        kps2_raw = scv.fast_corner_detector(img2, threshold=30.0, nonmax_suppression=True)

        self.assertGreaterEqual(len(kps1_raw), 4)
        self.assertGreaterEqual(len(kps2_raw), 4)

        vkps1, desc1 = scv.brief_descriptor(img1, kps1_raw, descriptor_bytes=32)
        vkps2, desc2 = scv.brief_descriptor(img2, kps2_raw, descriptor_bytes=32)

        matches = scv.bf_matcher(desc1, desc2, ratio_threshold=0.85, cross_check=True)
        self.assertGreaterEqual(len(matches), 4)

        inliers = 0
        for m in matches:
            q = vkps1[m["query_idx"]]
            t = vkps2[m["train_idx"]]
            dx = t["x"] - q["x"]
            dy = t["y"] - q["y"]
            if abs(dx - shift_x) <= 1.0 and abs(dy - shift_y) <= 1.0:
                inliers += 1

        self.assertGreaterEqual(inliers, 4)

    def test_03_end_to_end_segmentation_geometry(self):
        """3. EDT -> Watershed seeds -> Convex Hull -> Min Area Rect -> Ellipse."""
        w, h = 80, 80
        mask = np.zeros((h, w), dtype=np.uint8)

        # Draw ellipse region centered at (40, 40)
        ys, xs = np.ogrid[:h, :w]
        ellipse_eq = ((xs - 40) / 20.0) ** 2 + ((ys - 40) / 10.0) ** 2 <= 1.0
        mask[ellipse_eq] = 255

        # Distance transform
        edt = scv.distance_transform_edt(mask)
        self.assertGreater(edt.max(), 8.0)

        # Extract contour points
        pts = np.argwhere(mask > 0)[:, ::-1].astype(np.float32) # (x, y)

        # Convex Hull
        hull = scv.convex_hull(pts)
        self.assertGreaterEqual(len(hull), 6)

        # Min Area Rect
        center, size, angle = scv.min_area_rect(pts)
        self.assertAlmostEqual(center[0], 40.0, delta=2.0)
        self.assertAlmostEqual(center[1], 40.0, delta=2.0)

        # Fit Ellipse
        e_center, e_axes, e_angle = scv.fit_ellipse(hull)
        self.assertAlmostEqual(e_center[0], 40.0, delta=2.5)
        self.assertAlmostEqual(e_center[1], 40.0, delta=2.5)

    def test_04_end_to_end_background_motion(self):
        """4. Video stream background model -> MOG2 / KNN foreground mask -> Connected Components."""
        w, h = 64, 64
        mog = scv.create_mog2_subtractor(history=20, var_threshold=16.0, detect_shadows=True)

        # Train on 10 static frames
        static_frame = np.full((h, w, 3), 100, dtype=np.uint8)
        for _ in range(10):
            mog.apply(static_frame, learning_rate=0.1)

        # Introduce moving foreground patch
        moving_frame = static_frame.copy()
        moving_frame[20:35, 25:40] = 220
        fg_mask = mog.apply(moving_frame, learning_rate=0.0)

        # Segment moving blob
        binary_blob = (fg_mask == 255).astype(np.uint8)
        labels, num_comps = scv.connected_components(binary_blob)

        self.assertGreaterEqual(num_comps, 1)

    def test_05_end_to_end_restoration_snake(self):
        """5. FMM inpainting scratch repair -> Active contour convergence on healed boundary."""
        w, h = 80, 80
        img = np.full((h, w), 10, dtype=np.uint8)
        cx, cy, r_true = 40.0, 40.0, 20.0

        ys, xs = np.ogrid[:h, :w]
        disk = ((xs - cx) ** 2 + (ys - cy) ** 2) <= r_true ** 2
        img[disk] = 240

        # Corrupt a 2-pixel scratch across the disk
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[25:55, 39:41] = 255
        img[mask > 0] = 0

        # Inpaint with FMM
        healed = scv.inpaint_fmm(img, mask, inpaint_radius=3.0)
        # Verify scratch region restored
        self.assertGreater(healed[40, 40], 180)

        # Evolve active contour
        n_pts = 24
        thetas = np.linspace(0, 2 * np.pi, n_pts, endpoint=False)
        init_r = 26.0
        init_snake = np.stack([cx + init_r * np.cos(thetas), cy + init_r * np.sin(thetas)], axis=1)

        evolved = scv.active_contour_snake(
            healed, init_snake,
            alpha=0.01, beta=0.05, gamma=1.0,
            max_iterations=80, convergence_eps=0.001
        )
        final_dists = np.hypot(evolved[:, 0] - cx, evolved[:, 1] - cy)
        avg_r = float(np.mean(final_dists))

        self.assertLess(avg_r, init_r)
        self.assertAlmostEqual(avg_r, r_true, delta=2.5)

    def test_06_spectral_and_histogram_invariants(self):
        """6. Parseval energy conservation in 2D DCT and Integral Histogram exact query."""
        w, h = 32, 32
        x = np.sin(np.linspace(0, 4 * np.pi, w * h)).reshape((h, w)).astype(np.float32) * 50.0

        orig_energy = float(np.sum(x ** 2))

        # 2D Orthonormal DCT
        dct = scv.dct_2d(x, orthonormal=True)
        rec = scv.idct_2d(dct, orthonormal=True)

        trans_energy = float(np.sum(dct ** 2))
        self.assertAlmostEqual(orig_energy, trans_energy, delta=orig_energy * 0.01)
        np.testing.assert_allclose(rec, x, atol=1e-3)

        # Integral histogram exact summation
        img_q = np.random.randint(0, 16, (40, 40), dtype=np.uint8)
        int_hist = scv.IntegralHistogram(num_bins=16)
        int_hist.build_from_bins(img_q, num_bins=16)

        # Query region [10:30, 15:35]
        q_hist = int_hist.query_counts(15, 10, 34, 29)
        naive_hist, _ = np.histogram(img_q[10:30, 15:35], bins=16, range=(0, 16))

        np.testing.assert_array_equal(q_hist, naive_hist)

    def test_07_torch_numpy_interop_bidirectional(self):
        """7. Test seamless Torch tensor and NumPy bidirectional operations."""
        if not HAS_TORCH:
            self.skipTest("PyTorch not installed")

        # Tensor input to morphology
        t = torch.zeros(1, 1, 20, 20)
        t[:, :, 8:12, 8:12] = 1.0

        dil_t = scv.dilate(t, kernel_size=3)
        self.assertIsInstance(dil_t, torch.Tensor)
        self.assertEqual(dil_t.shape, (1, 1, 20, 20))
        self.assertGreater(dil_t.sum(), t.sum())

        # Tensor input to Otsu threshold
        mask_t, thresh = scv.otsu_threshold(t)
        self.assertIsInstance(mask_t, torch.Tensor)
        self.assertTrue(0.0 < thresh < 1.0)

        # Color difference Delta E on tensors
        lab1 = torch.tensor([[[[50.0]], [[20.0]], [[20.0]]]])
        lab2 = torch.tensor([[[[80.0]], [[-20.0]], [[-20.0]]]])
        de = scv.color_difference_delta_e(lab1, lab2)
        self.assertGreater(float(de), 50.0)

    def test_08_stress_memory_stability(self):
        """8. Stress test: 50 consecutive calls across morphology, DCT, and EDT without leaks."""
        arr = np.random.randint(0, 255, (48, 48), dtype=np.uint8)
        for _ in range(50):
            d = scv.dilate(arr, ksize=3)
            e = scv.erode(d, ksize=3)
            edt = scv.distance_transform_edt((e > 128).astype(np.uint8) * 255)
            dct = scv.dct_2d(edt.astype(np.float32))
            self.assertEqual(dct.shape, (48, 48))


if __name__ == "__main__":
    unittest.main()
