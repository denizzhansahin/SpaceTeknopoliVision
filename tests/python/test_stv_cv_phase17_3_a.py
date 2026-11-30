import unittest
import numpy as np

from spaceteknopolivision.cv import (
    fast_corner_detector,
    brief_descriptor,
    bf_matcher,
)


class TestSTVCVPhase173A(unittest.TestCase):
    """
    Unit tests for Phase 17.3.A: FAST Corner Detector, BRIEF Descriptor, and BFMatcher.
    Strictly zero external vision dependencies, pure Python/NumPy tests.
    """

    def test_fast_detector_flat_and_synthetic_box(self):
        # 1. Flat field: all pixels = 128 -> exactly 0 corners
        flat = np.full((100, 100), 128, dtype=np.uint8)
        kps_flat = fast_corner_detector(flat, threshold=20.0, arc_length=9, nonmax_suppression=True)
        self.assertEqual(len(kps_flat), 0)

        # 2. Synthetic high-contrast box [30..70] x [30..70] on dark background (20)
        box_img = np.full((100, 100), 20, dtype=np.uint8)
        box_img[30:71, 30:71] = 220

        kps = fast_corner_detector(box_img, threshold=20.0, arc_length=9, nonmax_suppression=True)
        self.assertGreaterEqual(len(kps), 4)

        # Check for presence of all 4 corners
        found = {"tl": False, "tr": False, "bl": False, "br": False}
        for kp in kps:
            x, y = kp["x"], kp["y"]
            if abs(x - 30) <= 2 and abs(y - 30) <= 2:
                found["tl"] = True
            elif abs(x - 70) <= 2 and abs(y - 30) <= 2:
                found["tr"] = True
            elif abs(x - 30) <= 2 and abs(y - 70) <= 2:
                found["bl"] = True
            elif abs(x - 70) <= 2 and abs(y - 70) <= 2:
                found["br"] = True

        self.assertTrue(found["tl"], "Top-left corner not found")
        self.assertTrue(found["tr"], "Top-right corner not found")
        self.assertTrue(found["bl"], "Bottom-left corner not found")
        self.assertTrue(found["br"], "Bottom-right corner not found")

    def test_fast_detector_illumination_invariance(self):
        base_img = np.full((80, 80), 30, dtype=np.uint8)
        base_img[30:51, 30:51] = 200

        # Uniform +30 shift without saturating
        shifted_img = np.clip(base_img.astype(np.int32) + 30, 0, 255).astype(np.uint8)

        kps_base = fast_corner_detector(base_img, threshold=30.0, nonmax_suppression=True)
        kps_shifted = fast_corner_detector(shifted_img, threshold=30.0, nonmax_suppression=True)

        self.assertEqual(len(kps_base), len(kps_shifted))
        self.assertGreaterEqual(len(kps_base), 4)

        for b, s in zip(kps_base, kps_shifted):
            self.assertAlmostEqual(b["x"], s["x"], delta=0.01)
            self.assertAlmostEqual(b["y"], s["y"], delta=0.01)
            self.assertAlmostEqual(b["response"], s["response"], delta=0.01)

    def test_fast_detector_nms_and_topk(self):
        img = np.full((80, 80), 40, dtype=np.uint8)
        img[15:26, 15:26] = 160
        img[15:26, 50:61] = 210
        img[50:61, 30:41] = 250

        kps_no_nms = fast_corner_detector(img, threshold=20.0, nonmax_suppression=False)
        kps_nms = fast_corner_detector(img, threshold=20.0, nonmax_suppression=True)

        self.assertGreater(len(kps_no_nms), len(kps_nms))

        kps_top3 = fast_corner_detector(img, threshold=20.0, nonmax_suppression=True, max_keypoints=3)
        self.assertEqual(len(kps_top3), 3)
        self.assertGreaterEqual(kps_top3[0]["response"], kps_top3[1]["response"])
        self.assertGreaterEqual(kps_top3[1]["response"], kps_top3[2]["response"])

    def test_brief_descriptor_bit_packing(self):
        img = np.zeros((64, 64), dtype=np.uint8)
        for y in range(64):
            for x in range(64):
                img[y, x] = (x * 3 + y * 7 + 13) % 256

        kps = [{"x": 32.0, "y": 32.0}, {"x": 25.0, "y": 40.0}]

        valid_kps1, desc1 = brief_descriptor(img, kps, descriptor_bytes=32)
        valid_kps2, desc2 = brief_descriptor(img, kps, descriptor_bytes=32)

        self.assertEqual(len(valid_kps1), 2)
        self.assertEqual(desc1.shape, (2, 32))
        self.assertEqual(desc1.dtype, np.uint8)

        # Byte-for-byte deterministic equality
        np.testing.assert_array_equal(desc1, desc2)

    def test_brief_descriptor_hamming_distance(self):
        img_orig = np.zeros((64, 64), dtype=np.uint8)
        for y in range(64):
            for x in range(64):
                img_orig[y, x] = (x * x + y * y) % 256
        img_inv = 255 - img_orig

        kps = [{"x": 32.0, "y": 32.0}]

        _, desc_orig = brief_descriptor(img_orig, kps, descriptor_bytes=32)
        _, desc_inv = brief_descriptor(img_inv, kps, descriptor_bytes=32)

        # Self-match distance must be 0
        self_matches = bf_matcher(desc_orig, desc_orig, ratio_threshold=0.0)
        self.assertEqual(len(self_matches), 1)
        self.assertEqual(self_matches[0]["distance"], 0.0)

        # Inverted patch should have large Hamming distance
        inv_matches = bf_matcher(desc_orig, desc_inv, ratio_threshold=0.0)
        self.assertEqual(len(inv_matches), 1)
        self.assertGreater(inv_matches[0]["distance"], 180.0)

    def test_bf_matcher_knn_and_lowe_ratio(self):
        query = np.zeros((1, 32), dtype=np.uint8)
        train = np.zeros((3, 32), dtype=np.uint8)

        # Train 0: 2 bits set -> distance 2
        train[0, 0] = 0x03
        # Train 1: 10 bits set -> distance 10
        train[1, 0] = 0xFF
        train[1, 1] = 0x03
        # Train 2: 20 bits set -> distance 20
        train[2, 0] = 0xFF
        train[2, 1] = 0xFF
        train[2, 2] = 0x0F

        # Lowe's ratio test: ratio = 2 / 10 = 0.2 < 0.8 -> match should pass
        matches = bf_matcher(query, train, k=2, metric="hamming", ratio_threshold=0.8)
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0]["train_idx"], 0)
        self.assertEqual(matches[0]["distance"], 2.0)

        # Ambiguous match: Train 1 also set to distance 2 -> ratio = 1.0 -> rejected
        train[1, 0] = 0x03
        train[1, 1] = 0x00
        matches_ambig = bf_matcher(query, train, k=2, metric="hamming", ratio_threshold=0.8)
        self.assertEqual(len(matches_ambig), 0)

    def test_bf_matcher_cross_check(self):
        query = np.zeros((2, 32), dtype=np.uint8)
        train = np.zeros((2, 32), dtype=np.uint8)

        query[0, 0] = 0x00  # Q0: dist 5 to T0, dist 1 to T1 -> best for Q0 is T1
        query[1, 0] = 0x0F  # Q1: dist 10 to T0, dist 0 to T1 -> best for Q1 is T1

        train[0, 0] = 0x1F
        train[1, 0] = 0x0F  # Matches Q1 with distance 0

        # For T1, closest is Q1 (dist 0). Q0 is NOT mutual!
        matches = bf_matcher(query, train, ratio_threshold=0.0, cross_check=True)
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0]["query_idx"], 1)
        self.assertEqual(matches[0]["train_idx"], 1)

    def test_end_to_end_pipeline(self):
        w, h = 120, 120
        shift_x, shift_y = 4, 4

        img1 = np.full((h, w), 25, dtype=np.uint8)
        img2 = np.full((h, w), 25, dtype=np.uint8)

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

        kps1_raw = fast_corner_detector(img1, threshold=30.0, nonmax_suppression=True)
        kps2_raw = fast_corner_detector(img2, threshold=30.0, nonmax_suppression=True)

        self.assertGreaterEqual(len(kps1_raw), 4)
        self.assertGreaterEqual(len(kps2_raw), 4)

        kps1, desc1 = brief_descriptor(img1, kps1_raw, descriptor_bytes=32)
        kps2, desc2 = brief_descriptor(img2, kps2_raw, descriptor_bytes=32)

        self.assertGreaterEqual(len(kps1), 4)
        self.assertGreaterEqual(len(kps2), 4)

        matches = bf_matcher(desc1, desc2, ratio_threshold=0.85, cross_check=True)
        self.assertGreaterEqual(len(matches), 4)

        inlier_count = 0
        for m in matches:
            q = kps1[m["query_idx"]]
            t = kps2[m["train_idx"]]
            dx = t["x"] - q["x"]
            dy = t["y"] - q["y"]
            if abs(dx - shift_x) <= 1.0 and abs(dy - shift_y) <= 1.0:
                inlier_count += 1

        inlier_ratio = inlier_count / len(matches)
        self.assertGreaterEqual(inlier_ratio, 0.80)


if __name__ == "__main__":
    unittest.main()
