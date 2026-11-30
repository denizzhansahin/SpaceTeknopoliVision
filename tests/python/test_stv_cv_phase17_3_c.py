import unittest
import numpy as np

from spaceteknopolivision.cv import (
    distance_transform_edt,
    extract_distance_peaks,
    marker_watershed,
    slic_superpixels,
    grabcut_segmentation,
)


class TestSTVCVPhase173C(unittest.TestCase):
    """
    Unit tests for Phase 17.3.C: EDT Peaks, Marker-Controlled Watershed, SLIC Superpixels, and GrabCut.
    Strictly zero external vision dependencies, pure Python/NumPy tests.
    """

    def test_extract_distance_peaks_two_disks(self):
        width, height = 100, 100
        mask = np.zeros((height, width), dtype=np.uint8)

        # Two overlapping disks centered at (35, 50) and (65, 50) radius 16
        c1x, c1y = 35.0, 50.0
        c2x, c2y = 65.0, 50.0
        r = 16.0

        y_grid, x_grid = np.ogrid[:height, :width]
        d1_sq = (x_grid - c1x) ** 2 + (y_grid - c1y) ** 2
        d2_sq = (x_grid - c2x) ** 2 + (y_grid - c2y) ** 2
        mask[(d1_sq <= r * r) | (d2_sq <= r * r)] = 255

        edt = distance_transform_edt(mask)

        peaks, marker_map = extract_distance_peaks(
            edt,
            min_distance=15.0,
            min_peak_height=5.0,
            relative_threshold=0.5
        )

        self.assertEqual(len(peaks), 2)
        self.assertEqual(marker_map.shape, (height, width))

        found_c1 = any(abs(p["x"] - c1x) <= 2.0 and abs(p["y"] - c1y) <= 2.0 for p in peaks)
        found_c2 = any(abs(p["x"] - c2x) <= 2.0 and abs(p["y"] - c2y) <= 2.0 for p in peaks)
        self.assertTrue(found_c1, "Disk 1 center not detected")
        self.assertTrue(found_c2, "Disk 2 center not detected")

        # Check marker map count
        self.assertEqual(np.count_nonzero(marker_map > 0), 2)

    def test_extract_distance_peaks_flat_plateau(self):
        width, height = 60, 60
        edt = np.ones((height, width), dtype=np.float32)

        # Flat plateau of value 12.0 in [25..35] x [25..35]
        edt[25:36, 25:36] = 12.0

        peaks, marker_map = extract_distance_peaks(
            edt,
            min_distance=5.0,
            min_peak_height=8.0
        )

        # Plateau must be resolved to exactly 1 centroid peak
        self.assertEqual(len(peaks), 1)
        self.assertAlmostEqual(peaks[0]["x"], 30.0, delta=1.0)
        self.assertAlmostEqual(peaks[0]["y"], 30.0, delta=1.0)
        self.assertAlmostEqual(peaks[0]["value"], 12.0, delta=0.01)

    def test_marker_watershed_two_touching_circles(self):
        width, height = 80, 80
        elevation = np.full((height, width), 200, dtype=np.uint8)

        c1x, c1y = 25.0, 40.0
        c2x, c2y = 55.0, 40.0
        max_rad = 18.0

        y_grid, x_grid = np.ogrid[:height, :width]
        d1 = np.sqrt((x_grid - c1x) ** 2 + (y_grid - c1y) ** 2)
        d2 = np.sqrt((x_grid - c2x) ** 2 + (y_grid - c2y) ** 2)
        d_min = np.minimum(d1, d2)
        in_basin = d_min <= max_rad
        elevation[in_basin] = np.clip(d_min[in_basin] * 10.0, 0, 255).astype(np.uint8)

        markers = np.zeros((height, width), dtype=np.int32)
        markers[int(c1y), int(c1x)] = 1
        markers[int(c2y), int(c2x)] = 2

        labels = marker_watershed(elevation, markers, connectivity=4, produce_boundaries=True)

        self.assertEqual(labels.shape, (height, width))
        self.assertEqual(labels[int(c1y), int(c1x)], 1)
        self.assertEqual(labels[int(c2y), int(c2x)], 2)
        unique_labels = set(np.unique(labels))
        self.assertIn(1, unique_labels)
        self.assertIn(2, unique_labels)

    def test_marker_watershed_boundary_sentinel(self):
        width, height = 60, 60
        elevation = np.full((height, width), 50, dtype=np.uint8)
        # Gradient ridge along center x=30
        elevation[:, 30] = 220

        markers = np.zeros((height, width), dtype=np.int32)
        markers[30, 10] = 1
        markers[30, 50] = 2

        labels = marker_watershed(elevation, markers, connectivity=4, produce_boundaries=True)

        # Along dividing ridge x=30, boundary sentinel -1 must be present
        self.assertTrue(np.any(labels[10:50, 30] == -1))

    def test_slic_superpixels_color_boundary_adherence(self):
        width, height = 80, 80
        rgb = np.zeros((height, width, 3), dtype=np.uint8)
        # Left half Red, Right half Blue
        rgb[:, :40, 0] = 240
        rgb[:, :40, 1] = 20
        rgb[:, :40, 2] = 20

        rgb[:, 40:, 0] = 20
        rgb[:, 40:, 1] = 20
        rgb[:, 40:, 2] = 240

        labels = slic_superpixels(rgb, num_superpixels=16, compactness=10.0, max_iterations=5)

        self.assertEqual(labels.shape, (height, width))
        left_labels = set(labels[10:70, 15])
        right_labels = set(labels[10:70, 65])

        # No superpixel should cross the vertical red/blue boundary
        self.assertTrue(left_labels.isdisjoint(right_labels))

    def test_slic_superpixels_contiguous_labels(self):
        width, height = 64, 64
        rgb = np.full((height, width, 3), 120, dtype=np.uint8)

        labels = slic_superpixels(rgb, num_superpixels=25, compactness=12.0, max_iterations=4)

        unique_labs = np.unique(labels)
        k_actual = len(unique_labs)
        self.assertGreater(k_actual, 0)
        # Labels must be contiguous 0 .. k_actual - 1
        self.assertEqual(set(unique_labs), set(range(k_actual)))

    def test_grabcut_segmentation_bipartite(self):
        width, height = 60, 60
        rgb = np.zeros((height, width, 3), dtype=np.uint8)

        # Background: Green grass (30, 180, 30)
        rgb[:, :] = [30, 180, 30]
        # Foreground: Red square [20..40] x [20..40] (220, 25, 25)
        rgb[20:41, 20:41] = [220, 25, 25]

        roi = (15, 15, 30, 30)
        mask = grabcut_segmentation(rgb, roi=roi, iterations=3, lambda_val=50.0)

        self.assertEqual(mask.shape, (height, width))

        # Outside ROI must remain 0 (DEFINITE_BG)
        self.assertTrue(np.all(mask[:15, :] == 0))
        self.assertTrue(np.all(mask[46:, :] == 0))

        # Inside center of red box [24..36] x [24..36], must be segmented as foreground (3)
        center_fg = mask[24:37, 24:37]
        fg_ratio = np.mean((center_fg == 1) | (center_fg == 3))
        self.assertGreaterEqual(fg_ratio, 0.85)

    def test_grabcut_hard_labels_preservation(self):
        width, height = 40, 40
        rgb = np.full((height, width, 3), 100, dtype=np.uint8)

        init_mask = np.full((height, width), 2, dtype=np.uint8)  # PROBABLE_BG
        init_mask[5, 5] = 0   # DEFINITE_BG
        init_mask[20, 20] = 1 # DEFINITE_FG

        out_mask = grabcut_segmentation(rgb, mask=init_mask, iterations=2)

        self.assertEqual(out_mask[5, 5], 0)
        self.assertEqual(out_mask[20, 20], 1)


if __name__ == "__main__":
    unittest.main()
