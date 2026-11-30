"""
Unit tests for STV-CV Phase 17.3.F: Farneback Dense Optical Flow, MeanShift and CamShift.
"""

import unittest
import numpy as np

from spaceteknopolivision.cv.motion import (
    calc_optical_flow_farneback,
    calc_histogram_backprojection,
    mean_shift,
    cam_shift,
    ColorHistogramTracker,
)


class TestSTVCVPhase17_3_F(unittest.TestCase):
    def test_farneback_static_frame_zero_flow(self):
        """Identical textured frames must yield near-zero flow field without NaNs."""
        h, w = 64, 64
        y, x = np.indices((h, w), dtype=np.float32)
        img = np.clip(128.0 + 60.0 * np.sin(0.4 * x) * np.cos(0.4 * y), 0, 255).astype(np.uint8)

        flow, conf = calc_optical_flow_farneback(img, img, levels=2, iterations=3, winsize=13)

        self.assertEqual(flow.shape, (h, w, 2))
        self.assertEqual(conf.shape, (h, w))
        self.assertFalse(np.isnan(flow).any())
        self.assertFalse(np.isnan(conf).any())

        max_mag = np.max(np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2))
        self.assertLess(max_mag, 0.15)

    def test_farneback_synthetic_translation(self):
        """Synthetic translation must be recovered with low End-Point Error (EPE)."""
        h, w = 64, 64
        true_u = 2.0
        true_v = 1.0

        def synth(x, y):
            return np.clip(128.0 + 80.0 * np.sin(0.25 * x) * np.cos(0.25 * y), 0, 255).astype(np.uint8)

        y, x = np.indices((h, w), dtype=np.float32)
        img1 = synth(x, y)
        img2 = synth(x - true_u, y - true_v)

        flow, conf = calc_optical_flow_farneback(img1, img2, levels=2, iterations=5, winsize=15)

        # Interior region away from borders
        interior_flow = flow[16:48, 16:48]
        du = interior_flow[..., 0] - true_u
        dv = interior_flow[..., 1] - true_v
        epe = np.mean(np.sqrt(du ** 2 + dv ** 2))

        self.assertLess(epe, 1.0)

    def test_farneback_multiscale_large_motion(self):
        """Pyramidal coarse-to-fine flow must capture large displacements."""
        h, w = 80, 80
        true_u = 4.0

        y, x = np.indices((h, w), dtype=np.float32)
        img1 = np.clip(128.0 + 70.0 * np.sin(0.15 * x) * np.cos(0.15 * y), 0, 255).astype(np.uint8)
        img2 = np.clip(128.0 + 70.0 * np.sin(0.15 * (x - true_u)) * np.cos(0.15 * y), 0, 255).astype(np.uint8)

        flow, conf = calc_optical_flow_farneback(img1, img2, levels=3, iterations=4, winsize=15)

        avg_u = float(np.mean(flow[20:60, 20:60, 0]))
        self.assertGreater(avg_u, 2.0)

    def test_farneback_degenerate_flat_field(self):
        """Uniform flat images must produce zero flow and zero confidence without NaNs."""
        flat1 = np.full((32, 32), 200, dtype=np.uint8)
        flat2 = np.full((32, 32), 200, dtype=np.uint8)

        flow, conf = calc_optical_flow_farneback(flat1, flat2)

        self.assertFalse(np.isnan(flow).any())
        self.assertFalse(np.isnan(conf).any())
        self.assertAlmostEqual(float(np.max(np.abs(flow))), 0.0, places=4)
        self.assertAlmostEqual(float(np.max(conf)), 0.0, places=4)

    def test_calc_histogram_backprojection(self):
        """Backprojection must map target color bins to high probability and background to zero."""
        img = np.zeros((40, 40, 3), dtype=np.uint8)
        # Red patch in center
        img[10:25, 10:25, 0] = 255

        tracker = ColorHistogramTracker(num_bins=16)
        ok = tracker.init(img, (10, 10, 15, 15))
        self.assertTrue(ok)

        prob = calc_histogram_backprojection(img, tracker.model_hist, 16)
        self.assertEqual(prob.shape, (40, 40))
        # High inside red patch, low outside
        self.assertGreater(float(np.mean(prob[12:22, 12:22])), 0.8)
        self.assertLess(float(np.mean(prob[:5, :5])), 0.1)

    def test_mean_shift_convergence(self):
        """MeanShift must converge search window to probability mass center."""
        prob = np.zeros((64, 64), dtype=np.float32)
        y, x = np.indices((64, 64), dtype=np.float32)
        # Blob at (42, 42)
        prob = np.exp(-((x - 42.0) ** 2 + (y - 42.0) ** 2) / 32.0)

        win, iters = mean_shift(prob, (22, 22, 20, 20), max_iter=20, eps=0.5)
        self.assertGreater(iters, 0)

        cx = win[0] + win[2] * 0.5
        cy = win[1] + win[3] * 0.5
        self.assertAlmostEqual(cx, 42.0, delta=1.5)
        self.assertAlmostEqual(cy, 42.0, delta=1.5)

    def test_cam_shift_adaptation(self):
        """CamShift must adapt window dimensions and extract major/minor axes."""
        prob = np.zeros((80, 80), dtype=np.float32)
        y, x = np.indices((80, 80), dtype=np.float32)
        # Vertically elongated blob at (40, 40)
        prob = np.exp(-((x - 40.0) ** 2 / 25.0 + (y - 40.0) ** 2 / 144.0))

        box, next_win = cam_shift(prob, (30, 30, 20, 20), max_iter=25, eps=0.5)
        (cx, cy), (minor_w, major_h), angle = box

        self.assertAlmostEqual(cx, 40.0, delta=1.5)
        self.assertAlmostEqual(cy, 40.0, delta=1.5)
        self.assertGreater(major_h, minor_w)
        self.assertGreater(major_h, 10.0)

    def test_color_histogram_tracker_multiframe(self):
        """ColorHistogramTracker must track translated target across frames and handle occlusion."""
        width, height = 60, 60
        # Frame 1: Red object at (15, 15)
        f1 = np.zeros((height, width, 3), dtype=np.uint8)
        f1[15:27, 15:27, 0] = 255

        tracker = ColorHistogramTracker(num_bins=16)
        ok = tracker.init(f1, (15, 15, 12, 12))
        self.assertTrue(ok)

        # Frame 2: Object translated to (25, 20)
        f2 = np.zeros((height, width, 3), dtype=np.uint8)
        f2[20:32, 25:37, 0] = 255

        res = tracker.update(f2)
        self.assertTrue(res["tracked"])
        self.assertGreater(res["confidence"], 0.6)

        cx, cy = res["box"][0]
        self.assertAlmostEqual(cx, 31.0, delta=3.0)
        self.assertAlmostEqual(cy, 26.0, delta=3.0)

        # Frame 3: Target completely occluded (all black)
        f3 = np.zeros((height, width, 3), dtype=np.uint8)
        res3 = tracker.update(f3)
        self.assertFalse(res3["tracked"])
        self.assertLess(res3["confidence"], 0.2)


if __name__ == "__main__":
    unittest.main()
