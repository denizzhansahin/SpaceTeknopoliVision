import unittest
import numpy as np

from spaceteknopolivision.cv import (
    dct_2d,
    idct_2d,
    block_dct_2d,
    block_idct_2d,
    phase_correlate,
    IntegralHistogram,
)


class TestSTVCVPhase173E(unittest.TestCase):
    """
    Unit tests for Phase 17.3.E: DCT, Phase Correlation, and Integral Histogram.
    Strictly zero external vision dependencies, pure Python/NumPy tests.
    """

    def test_dct_roundtrip_and_energy(self):
        w, h = 32, 32
        x = np.arange(w)[np.newaxis, :]
        y = np.arange(h)[:, np.newaxis]
        img = (np.sin(0.4 * x) * np.cos(0.3 * y) + 1.5).astype(np.float32)

        coeffs = dct_2d(img, orthonormal=True)
        recon = idct_2d(coeffs, orthonormal=True)

        # Parseval theorem: sum(img^2) == sum(coeffs^2)
        spatial_e = float(np.sum(img ** 2))
        spectral_e = float(np.sum(coeffs ** 2))
        self.assertAlmostEqual(spatial_e, spectral_e, delta=1e-2)

        # Reconstructed image accuracy
        np.testing.assert_allclose(recon, img, atol=1e-4)

    def test_dct_constant_field(self):
        w, h = 16, 16
        c = 42.0
        img = np.full((h, w), c, dtype=np.float32)

        coeffs = dct_2d(img, orthonormal=True)

        expected_dc = c * np.sqrt(w * h)
        self.assertAlmostEqual(float(coeffs[0, 0]), expected_dc, delta=1e-3)

        ac_coeffs = coeffs.copy()
        ac_coeffs[0, 0] = 0.0
        self.assertTrue(np.max(np.abs(ac_coeffs)) < 1e-3)

    def test_block_dct_8x8(self):
        w, h = 32, 32
        x = np.arange(w)[np.newaxis, :]
        y = np.arange(h)[:, np.newaxis]
        img = ((x * 3 + y * 7) % 256).astype(np.float32)

        block_coeffs = block_dct_2d(img, block_size=8, orthonormal=True)
        recon = block_idct_2d(block_coeffs, block_size=8, orthonormal=True)

        np.testing.assert_allclose(recon, img, atol=1e-3)

    def test_phase_correlation_integer_shift(self):
        w, h = 64, 64
        x = np.arange(w)[np.newaxis, :]
        y = np.arange(h)[:, np.newaxis]
        a = ((x * 13 + y * 29 + (x ^ y) * 7) % 256).astype(np.float32)

        shift_x, shift_y = 6, -4
        b = np.roll(np.roll(a, shift_x, axis=1), shift_y, axis=0)

        (dx, dy), response = phase_correlate(a, b, use_hann=False, subpixel=False)

        self.assertAlmostEqual(dx, float(shift_x), delta=0.1)
        self.assertAlmostEqual(dy, float(shift_y), delta=0.1)
        self.assertGreater(response, 0.5)

    def test_phase_correlation_subpixel(self):
        w, h = 64, 64
        target_dx, target_dy = 3.35, -2.65

        def sample_val(px, py):
            v = np.sin(1.0 * 2.0 * np.pi * px / 64.0) * np.cos(2.0 * 2.0 * np.pi * py / 64.0)
            v += np.cos(3.0 * 2.0 * np.pi * px / 64.0) * np.sin(1.0 * 2.0 * np.pi * py / 64.0)
            v += np.sin(2.0 * 2.0 * np.pi * (px + py) / 64.0)
            return v.astype(np.float32)

        y, x = np.mgrid[:h, :w].astype(np.float32)
        a = sample_val(x, y)
        b = sample_val(x - target_dx, y - target_dy)

        (dx, dy), response = phase_correlate(a, b, use_hann=False, subpixel=True)

        self.assertAlmostEqual(dx, target_dx, delta=0.25)
        self.assertAlmostEqual(dy, target_dy, delta=0.25)

    def test_phase_correlation_flat_field(self):
        w, h = 32, 32
        flat_a = np.full((h, w), 100.0, dtype=np.float32)
        flat_b = np.full((h, w), 100.0, dtype=np.float32)

        (dx, dy), response = phase_correlate(flat_a, flat_b)

        self.assertEqual(dx, 0.0)
        self.assertEqual(dy, 0.0)
        self.assertEqual(response, 0.0)

    def test_integral_histogram_exact_counts(self):
        w, h = 40, 40
        num_bins = 16
        x = np.arange(w)[np.newaxis, :]
        y = np.arange(h)[:, np.newaxis]
        gray = ((x * 17 + y * 31) % 256).astype(np.uint8)

        ih = IntegralHistogram(num_bins=num_bins)
        ih.build_from_gray(gray)
        self.assertTrue(ih.is_built)

        x1, y1 = 8, 6
        x2, y2 = 28, 32

        fast_counts = ih.query_counts(x1, y1, x2, y2)
        self.assertEqual(len(fast_counts), num_bins)

        # Ground truth naive computation
        patch = gray[y1 : y2 + 1, x1 : x2 + 1]
        quantized = (patch.astype(np.int32) * num_bins) // 256
        naive_counts = np.bincount(quantized.ravel(), minlength=num_bins)

        np.testing.assert_array_equal(fast_counts, naive_counts)

        # Single bin query check
        for k in range(num_bins):
            self.assertEqual(ih.query_bin(k, x1, y1, x2, y2), int(naive_counts[k]))

    def test_integral_histogram_normalized(self):
        w, h = 50, 50
        num_bins = 8
        gray = np.full((h, w), 128, dtype=np.uint8)

        ih = IntegralHistogram(num_bins=num_bins)
        ih.build_from_gray(gray)

        norm = ih.query_normalized(0, 0, w - 1, h - 1)
        self.assertEqual(len(norm), num_bins)
        self.assertAlmostEqual(float(np.sum(norm)), 1.0, delta=1e-5)
        self.assertAlmostEqual(float(norm[4]), 1.0, delta=1e-5)

        # Test reset
        ih.reset()
        self.assertFalse(ih.is_built)


if __name__ == "__main__":
    unittest.main()
