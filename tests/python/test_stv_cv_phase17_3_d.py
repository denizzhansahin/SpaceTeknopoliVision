import unittest
import numpy as np

from spaceteknopolivision.cv import (
    Mog2BackgroundSubtractor,
    KnnBackgroundSubtractor,
    create_mog2_subtractor,
    create_knn_subtractor,
)


class TestSTVCVPhase173D(unittest.TestCase):
    """
    Unit tests for Phase 17.3.D: MOG2 and KNN Background Models (Module 11 & Module 12).
    Strictly zero external vision dependencies, pure Python/NumPy tests.
    """

    def test_mog2_static_convergence(self):
        width, height = 50, 50
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[:, :, 0] = 50
        frame[:, :, 1] = 100
        frame[:, :, 2] = 150

        mog = Mog2BackgroundSubtractor(history=100, var_threshold=16.0)

        for _ in range(8):
            mask = mog.apply(frame)

        self.assertEqual(mask.shape, (height, width))
        self.assertEqual(np.count_nonzero(mask), 0, "Static frame must converge to 0 foreground pixels")

        bg = mog.get_background_image()
        self.assertEqual(bg.shape, (height, width, 3))
        np.testing.assert_allclose(bg[25, 25], [50, 100, 150], atol=2)

    def test_mog2_moving_object_and_shadow(self):
        width, height = 64, 64
        frame = np.full((height, width), 180, dtype=np.uint8)

        mog = Mog2BackgroundSubtractor(
            history=50,
            var_init=25.0,
            detect_shadows=True,
            shadow_value=127,
            shadow_ratio_min=0.5,
            shadow_ratio_max=0.85,
        )

        # Warm up on background
        for _ in range(20):
            mog.apply(frame)

        # Introduce shadow region (180 * 0.7 = 126) and foreground region (20)
        test_frame = frame.copy()
        test_frame[10:21, 10:21] = 126
        test_frame[40:51, 40:51] = 20

        mask = mog.apply(test_frame)

        self.assertEqual(mask[15, 15], 127, "Shadow region must be classified as 127")
        self.assertEqual(mask[45, 45], 255, "Unshadowed foreground must be classified as 255")
        self.assertEqual(mask[0, 0], 0, "Unperturbed background must remain 0")

    def test_mog2_reset_and_isolation(self):
        w, h = 32, 32
        frame1 = np.full((h, w), 30, dtype=np.uint8)
        frame2 = np.full((h, w), 220, dtype=np.uint8)

        sub1 = Mog2BackgroundSubtractor()
        sub2 = Mog2BackgroundSubtractor()

        for _ in range(6):
            sub1.apply(frame1)
            sub2.apply(frame2)

        bg1 = sub1.get_background_image()
        bg2 = sub2.get_background_image()

        self.assertAlmostEqual(float(bg1[16, 16]), 30.0, delta=2.0)
        self.assertAlmostEqual(float(bg2[16, 16]), 220.0, delta=2.0)

        # Test reset
        sub1.reset()
        self.assertFalse(sub1.is_initialized)

        # Re-initialize on different shape
        new_frame = np.full((40, 40, 3), 90, dtype=np.uint8)
        new_mask = sub1.apply(new_frame)
        self.assertEqual(new_mask.shape, (40, 40))
        self.assertTrue(sub1.is_initialized)

    def test_knn_static_convergence(self):
        width, height = 48, 48
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[:, :, 0] = 75
        frame[:, :, 1] = 120
        frame[:, :, 2] = 185

        knn = KnnBackgroundSubtractor(num_samples=16, k_matches=2, dist_threshold=15.0)

        for _ in range(6):
            mask = knn.apply(frame)

        self.assertEqual(mask.shape, (height, width))
        self.assertEqual(np.count_nonzero(mask), 0, "Static frame must converge to 0 foreground pixels")

        bg = knn.get_background_image()
        self.assertEqual(bg.shape, (height, width, 3))
        np.testing.assert_allclose(bg[24, 24], [75, 120, 185], atol=1)

    def test_knn_moving_target(self):
        width, height = 48, 48
        frame = np.full((height, width), 60, dtype=np.uint8)

        knn = KnnBackgroundSubtractor(num_samples=16, k_matches=2, dist_threshold=20.0)

        for _ in range(5):
            knn.apply(frame)

        test_frame = frame.copy()
        test_frame[15:31, 15:31] = 210

        mask = knn.apply(test_frame)

        self.assertEqual(mask[20, 20], 255, "Moving target inside box must be 255")
        self.assertEqual(mask[0, 0], 0, "Outside box must be 0")

    def test_knn_shadow_classification(self):
        width, height = 40, 40
        frame = np.full((height, width), 200, dtype=np.uint8)

        knn = KnnBackgroundSubtractor(
            num_samples=32,
            k_matches=2,
            detect_shadows=True,
            shadow_value=127,
            shadow_ratio_min=0.5,
            shadow_ratio_max=0.85,
        )

        for _ in range(5):
            knn.apply(frame)

        test_frame = frame.copy()
        test_frame[10:21, 10:21] = 140  # 200 * 0.7 = 140

        mask = knn.apply(test_frame)

        self.assertEqual(mask[15, 15], 127, "Attenuated shadow must be classified as 127")
        self.assertEqual(mask[0, 0], 0, "Static background must remain 0")

    def test_factories_and_color_support(self):
        mog = create_mog2_subtractor(history=200, var_threshold=20.0)
        knn = create_knn_subtractor(history=200, dist_threshold=25.0)

        # 3-channel RGB image
        color_frame = np.random.randint(0, 256, (30, 30, 3), dtype=np.uint8)
        mask_mog = mog.apply(color_frame)
        mask_knn = knn.apply(color_frame)

        self.assertEqual(mask_mog.shape, (30, 30))
        self.assertEqual(mask_knn.shape, (30, 30))
        self.assertEqual(mask_mog.dtype, np.uint8)
        self.assertEqual(mask_knn.dtype, np.uint8)


if __name__ == "__main__":
    unittest.main()
