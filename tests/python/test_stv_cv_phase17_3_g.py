"""
Unit tests for STV-CV Phase 17.3.G:
2D Convex Hull, Minimum Area Bounding Box, Minimum Enclosing Circle,
Logarithmic Hu Moments Shape Similarity, and Robust Geometric Model Fitting (Line & Ellipse).
"""

import unittest
import numpy as np

from spaceteknopolivision.cv.geometry import (
    convex_hull,
    min_area_rect,
    box_points,
    min_enclosing_circle,
    compute_hu_moments,
    match_shapes,
    fit_line,
    fit_ellipse,
)


class TestSTVCVPhase17_3_G(unittest.TestCase):
    def test_convex_hull_containment(self):
        """Convex hull must enclose all interior points and support CCW/CW/indices."""
        # Square corners + interior points
        pts = np.array([
            [0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0],
            [5.0, 5.0], [2.0, 3.0], [8.0, 7.0], [1.0, 9.0], [9.0, 1.0]
        ], dtype=np.float32)

        # Counter-Clockwise hull
        hull_ccw = convex_hull(pts, clockwise=False, return_points=True)
        self.assertEqual(len(hull_ccw), 4)

        # Clockwise hull
        hull_cw = convex_hull(pts, clockwise=True, return_points=True)
        self.assertEqual(len(hull_cw), 4)

        # Indices return
        hull_idx = convex_hull(pts, return_points=False)
        self.assertEqual(len(hull_idx), 4)
        for idx in hull_idx:
            self.assertTrue(idx in [0, 1, 2, 3])

    def test_convex_hull_collinear_degenerate(self):
        """Convex hull must handle single-point, two-point, and collinear points safely."""
        single = np.array([[5.0, 5.0]], dtype=np.float32)
        h_single = convex_hull(single, return_points=True)
        self.assertEqual(len(h_single), 1)

        two_pts = np.array([[1.0, 1.0], [5.0, 5.0]], dtype=np.float32)
        h_two = convex_hull(two_pts, return_points=True)
        self.assertGreaterEqual(len(h_two), 1)

        collinear = np.array([[i * 2.0, i * 3.0] for i in range(10)], dtype=np.float32)
        h_col = convex_hull(collinear, return_points=True)
        self.assertLessEqual(len(h_col), 3)

    def test_min_area_rect_synthetic(self):
        """Minimum area rotated rectangle must recover center, dimensions and corners."""
        # 30x15 rectangle rotated by 30 degrees centered at (60, 40)
        true_cx, true_cy = 60.0, 40.0
        true_w, true_h = 30.0, 15.0
        theta = np.deg2rad(30.0)
        cos_t, sin_t = np.cos(theta), np.sin(theta)

        hw, hh = true_w * 0.5, true_h * 0.5
        local_corners = np.array([
            [-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]
        ], dtype=np.float32)
        R = np.array([[cos_t, -sin_t], [sin_t, cos_t]], dtype=np.float32)
        corners = (local_corners @ R.T) + np.array([true_cx, true_cy], dtype=np.float32)

        # Add jittered interior points
        rng = np.random.default_rng(123)
        interior = []
        for _ in range(30):
            rx = rng.uniform(-hw * 0.9, hw * 0.9)
            ry = rng.uniform(-hh * 0.9, hh * 0.9)
            pt = (np.array([rx, ry]) @ R.T) + np.array([true_cx, true_cy])
            interior.append(pt)

        all_pts = np.vstack([corners, np.array(interior, dtype=np.float32)])

        rect = min_area_rect(all_pts)
        (cx, cy), (w, h), angle = rect

        self.assertAlmostEqual(cx, true_cx, delta=0.5)
        self.assertAlmostEqual(cy, true_cy, delta=0.5)

        dim_min = min(w, h)
        dim_max = max(w, h)
        self.assertAlmostEqual(dim_min, true_h, delta=0.8)
        self.assertAlmostEqual(dim_max, true_w, delta=0.8)

        # Box points
        box = box_points(rect)
        self.assertEqual(box.shape, (4, 2))

    def test_min_enclosing_circle_containment(self):
        """Minimum enclosing circle must strictly contain all points with minimal radius."""
        # Right triangle
        tri = np.array([[0.0, 0.0], [6.0, 0.0], [0.0, 8.0]], dtype=np.float32)
        (cx, cy), r = min_enclosing_circle(tri)
        self.assertAlmostEqual(cx, 3.0, delta=1e-3)
        self.assertAlmostEqual(cy, 4.0, delta=1e-3)
        self.assertAlmostEqual(r, 5.0, delta=1e-3)

        # Random point cloud
        rng = np.random.default_rng(42)
        cloud = rng.uniform(10.0, 90.0, size=(50, 2))
        (ccx, ccy), cr = min_enclosing_circle(cloud)
        self.assertGreater(cr, 0.0)

        dists = np.hypot(cloud[:, 0] - ccx, cloud[:, 1] - ccy)
        self.assertTrue((dists <= cr + 1e-4).all())

    def test_hu_moments_invariance(self):
        """Hu moments must be scale, rotation, and translation invariant."""
        sq_a = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]], dtype=np.float32)

        cos45 = np.sqrt(0.5)
        sin45 = cos45
        sq_b = np.zeros_like(sq_a)
        for i in range(4):
            x = (sq_a[i, 0] - 5.0) * 2.0
            y = (sq_a[i, 1] - 5.0) * 2.0
            sq_b[i, 0] = 100.0 + x * cos45 - y * sin45
            sq_b[i, 1] = 100.0 + x * sin45 + y * cos45

        # Self match is 0
        d_self = match_shapes(sq_a, sq_a, method=1)
        self.assertAlmostEqual(d_self, 0.0, delta=1e-5)

        # Transformed shape is near 0
        d_trans = match_shapes(sq_a, sq_b, method=1)
        self.assertLess(d_trans, 0.05)

        # Different shape (triangle)
        tri = np.array([[0.0, 0.0], [20.0, 0.0], [0.0, 10.0]], dtype=np.float32)
        d_diff = match_shapes(sq_a, tri, method=1)
        self.assertGreater(d_diff, d_trans * 5.0)

    def test_fit_line_robust_outliers(self):
        """Robust line fitting (Huber) must recover true line parameters despite 30% gross outliers."""
        true_slope = 2.0
        true_intercept = 5.0

        pts = []
        for i in range(40):
            x = float(i)
            y = true_slope * x + true_intercept + 0.1 * np.sin(x)
            pts.append((x, y))

        for i in range(15):
            x = float(i * 2)
            y = -50.0 - float(i * 5)
            pts.append((x, y))

        pts = np.array(pts, dtype=np.float32)

        vx, vy, x0, y0 = fit_line(pts, dist_type="huber", param=2.0)
        self.assertGreater(abs(vx), 1e-4)
        est_slope = vy / vx
        self.assertAlmostEqual(est_slope, true_slope, delta=0.15)

        est_intercept = y0 - est_slope * x0
        self.assertAlmostEqual(est_intercept, true_intercept, delta=1.5)

    def test_fit_ellipse_direct_least_squares(self):
        """Direct least squares ellipse fitting must recover center and diameters."""
        cx, cy = 40.0, 50.0
        sa, sb = 20.0, 10.0

        pts = []
        for i in range(36):
            theta = np.deg2rad(i * 10.0)
            x = cx + sb * np.cos(theta)
            y = cy + sa * np.sin(theta)
            pts.append((x, y))
        pts = np.array(pts, dtype=np.float32)

        (ecx, ecy), (w, h), angle = fit_ellipse(pts)

        self.assertAlmostEqual(ecx, cx, delta=0.5)
        self.assertAlmostEqual(ecy, cy, delta=0.5)

        dim_min = min(w, h)
        dim_max = max(w, h)
        self.assertAlmostEqual(dim_min, 2.0 * sb, delta=1.0)
        self.assertAlmostEqual(dim_max, 2.0 * sa, delta=1.0)

    def test_degenerate_safeties(self):
        """Degenerate inputs must not cause crashes or NaN outputs."""
        collinear = np.array([[i, i] for i in range(5)], dtype=np.float32)
        (ecx, ecy), dims, angle = fit_ellipse(collinear)
        self.assertFalse(np.isnan(ecx))
        self.assertFalse(np.isnan(ecy))

        empty_pts = np.empty((0, 2), dtype=np.float32)
        (mcx, mcy), mr = min_enclosing_circle(empty_pts)
        self.assertEqual(mr, 0.0)

        single = np.array([[3.0, 4.0]], dtype=np.float32)
        rect = min_area_rect(single)
        self.assertEqual(rect[1], (0.0, 0.0))

        line = fit_line(single)
        self.assertFalse(any(np.isnan(x) for x in line))


if __name__ == "__main__":
    unittest.main()
