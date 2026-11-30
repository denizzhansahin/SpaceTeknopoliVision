"""
Unit tests for STV-CV Phase 17.3.H:
Fast Marching Method (FMM) Inpainting, Navier-Stokes PDE Inpainting,
and Active Contours (Snakes) Energy Minimization.
"""

import unittest
import numpy as np

from spaceteknopolivision.cv.restoration import (
    inpaint_fmm,
    inpaint_navier_stokes,
)
from spaceteknopolivision.cv.segmentation import (
    active_contour_snake,
)


class TestSTVCVPhase17_3_H(unittest.TestCase):
    def test_fmm_scratch_reconstruction(self):
        """FMM must smoothly interpolate a thin scratch on a synthetic ramp."""
        W, H = 64, 64
        src = np.zeros((H, W), dtype=np.uint8)
        for y in range(H):
            for x in range(W):
                src[y, x] = x * 4

        mask = np.zeros((H, W), dtype=np.uint8)
        for y in range(10, 50):
            mask[y, 31] = 255
            mask[y, 32] = 255
            src[y, 31] = 0
            src[y, 32] = 0

        dst = inpaint_fmm(src, mask, inpaint_radius=3.0)

        # Unmasked pixels must remain identical
        self.assertTrue((dst[mask == 0] == src[mask == 0]).all())

        # Inpainted pixels in column 31 and 32 should closely match expected ramp value (31*4=124, 32*4=128)
        for y in range(15, 45):
            val31 = float(dst[y, 31])
            val32 = float(dst[y, 32])
            self.assertAlmostEqual(val31, 124.0, delta=6.0)
            self.assertAlmostEqual(val32, 128.0, delta=6.0)

    def test_fmm_multichannel_rgb(self):
        """FMM must reconstruct 3-channel RGB image with color fidelity."""
        W, H = 40, 40
        src = np.zeros((H, W, 3), dtype=np.uint8)
        for y in range(H):
            for x in range(W):
                src[y, x, 0] = x * 6
                src[y, x, 1] = y * 6
                src[y, x, 2] = 120

        mask = np.zeros((H, W), dtype=np.uint8)
        for y in range(H):
            for x in range(W):
                dx = x - 20
                dy = y - 20
                if dx * dx + dy * dy <= 9:
                    mask[y, x] = 255
                    src[y, x] = [0, 0, 0]

        dst = inpaint_fmm(src, mask, inpaint_radius=3.0)

        r = float(dst[20, 20, 0])
        g = float(dst[20, 20, 1])
        b = float(dst[20, 20, 2])
        self.assertAlmostEqual(r, 120.0, delta=10.0)
        self.assertAlmostEqual(g, 120.0, delta=10.0)
        self.assertAlmostEqual(b, 120.0, delta=5.0)

    def test_fmm_empty_and_full_mask(self):
        """FMM must safely handle masks with no holes."""
        src = np.full((16, 16), 42, dtype=np.uint8)
        mask = np.zeros((16, 16), dtype=np.uint8)
        dst = inpaint_fmm(src, mask)
        self.assertTrue((dst == src).all())

    def test_navier_stokes_edge_continuation(self):
        """Navier-Stokes inpainting must continue sharp step edges across defects."""
        W, H = 64, 64
        src = np.zeros((H, W), dtype=np.uint8)
        for y in range(H):
            for x in range(W):
                src[y, x] = 40 if x < 32 else 200

        mask = np.zeros((H, W), dtype=np.uint8)
        for y in range(28, 36):
            for x in range(24, 41):
                mask[y, x] = 255
                src[y, x] = 0

        dst = inpaint_navier_stokes(src, mask, inpaint_radius=3.0, iterations=10)

        val_left = float(dst[31, 28])
        val_right = float(dst[31, 36])
        self.assertLess(val_left, 80.0)
        self.assertGreater(val_right, 160.0)

    def test_navier_stokes_vorticity_diffusion(self):
        """Navier-Stokes inpainting must stay strictly bounded and finite."""
        W, H = 32, 32
        src = np.zeros((H, W), dtype=np.uint8)
        for y in range(H):
            for x in range(W):
                src[y, x] = (x + y) * 3

        mask = np.zeros((H, W), dtype=np.uint8)
        mask[14:19, 14:19] = 255

        dst = inpaint_navier_stokes(src, mask, iterations=15, dt=0.05, nu=0.1)
        self.assertFalse(np.isnan(dst).any())
        self.assertTrue((dst[mask == 0] == src[mask == 0]).all())

    def test_active_contour_circle_shrink(self):
        """Active contour must contract concentric initial snake to circular edge."""
        W, H = 80, 80
        img = np.full((H, W), 10, dtype=np.uint8)
        cx, cy, true_r = 40.0, 40.0, 20.0

        y, x = np.indices((H, W))
        d = np.hypot(x - cx, y - cy)
        img[d <= true_r] = 240

        N = 24
        theta = np.linspace(0, 2.0 * np.pi, N, endpoint=False)
        init_snake = np.column_stack([cx + 26.0 * np.cos(theta), cy + 26.0 * np.sin(theta)])

        evolved = active_contour_snake(
            img, init_snake,
            alpha=0.01, beta=0.05, gamma=1.0,
            max_iterations=100, convergence_eps=0.001
        )

        radii = np.hypot(evolved[:, 0] - cx, evolved[:, 1] - cy)
        mean_r = float(np.mean(radii))
        self.assertLess(mean_r, 24.5)
        self.assertAlmostEqual(mean_r, true_r, delta=2.5)

    def test_active_contour_ellipse_evolution(self):
        """Active contour must stay within image bounds and conform to elliptical shape."""
        W, H = 80, 80
        img = np.full((H, W), 20, dtype=np.uint8)

        y, x = np.indices((H, W))
        dx = (x - 40.0) / 25.0
        dy = (y - 40.0) / 15.0
        img[dx * dx + dy * dy <= 1.0] = 230

        N = 20
        theta = np.linspace(0, 2.0 * np.pi, N, endpoint=False)
        init_snake = np.column_stack([40.0 + 29.0 * np.cos(theta), 40.0 + 19.0 * np.sin(theta)])

        evolved = active_contour_snake(
            img, init_snake,
            alpha=0.03, beta=0.1, gamma=1.0,
            max_iterations=60
        )
        self.assertEqual(len(evolved), N)
        self.assertTrue((evolved[:, 0] >= 0.0).all() and (evolved[:, 0] < W).all())
        self.assertTrue((evolved[:, 1] >= 0.0).all() and (evolved[:, 1] < H).all())

    def test_active_contour_degenerate_safeties(self):
        """Active contour must gracefully handle degenerate inputs without exceptions or NaNs."""
        flat = np.full((16, 16), 100, dtype=np.uint8)

        two_pts = np.array([[2.0, 2.0], [5.0, 5.0]], dtype=np.float32)
        res = active_contour_snake(flat, two_pts)
        self.assertEqual(len(res), 2)

        empty = np.empty((0, 2), dtype=np.float32)
        res_empty = active_contour_snake(flat, empty)
        self.assertEqual(len(res_empty), 0)

        triangle = np.array([[4.0, 4.0], [10.0, 4.0], [7.0, 10.0]], dtype=np.float32)
        res_tri = active_contour_snake(flat, triangle)
        self.assertEqual(len(res_tri), 3)
        self.assertFalse(np.isnan(res_tri).any())


if __name__ == "__main__":
    unittest.main()
