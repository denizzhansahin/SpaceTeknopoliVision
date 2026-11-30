"""
STV-CV: Comprehensive Python Unit Tests.
Tests color conversions, geometric resize/letterbox, morphology, filters,
drawing, text rendering, and image I/O without any external vision dependencies.
"""

import os
import tempfile
import unittest
import numpy as np

import spaceteknopolivision.cv as stv_cv


class TestSTVCV(unittest.TestCase):

    def test_color_conversions(self):
        # 4x4 RGB image
        rgb = np.zeros((4, 4, 3), dtype=np.uint8)
        rgb[:, :, 0] = 255  # Pure Red

        bgr = stv_cv.rgb2bgr(rgb)
        self.assertEqual(bgr[0, 0, 2], 255)
        self.assertEqual(bgr[0, 0, 0], 0)

        rgb_back = stv_cv.bgr2rgb(bgr)
        np.testing.assert_array_equal(rgb, rgb_back)

        gray = stv_cv.rgb2gray(rgb)
        self.assertEqual(gray.shape, (4, 4))
        # Red ITU-R BT.601: ~0.299 * 255 = 76
        self.assertTrue(70 <= gray[0, 0] <= 80)

        rgb_from_gray = stv_cv.gray2rgb(gray)
        self.assertEqual(rgb_from_gray.shape, (4, 4, 3))

        hsv = stv_cv.rgb2hsv(rgb)
        self.assertEqual(hsv.shape, (4, 4, 3))
        # Red hue is 0, saturation is 1.0, value is 1.0
        self.assertAlmostEqual(hsv[0, 0, 0], 0.0, places=1)
        self.assertAlmostEqual(hsv[0, 0, 1], 1.0, places=2)
        self.assertAlmostEqual(hsv[0, 0, 2], 1.0, places=2)

    def test_resize_bilinear_and_nearest(self):
        img = np.arange(16, dtype=np.uint8).reshape((4, 4))
        # Resize up: 4x4 -> 8x8
        resized_up = stv_cv.resize(img, (8, 8), mode="bilinear")
        self.assertEqual(resized_up.shape, (8, 8))

        # Resize down: 4x4 -> 2x2
        resized_down = stv_cv.resize(img, (2, 2), mode="bilinear")
        self.assertEqual(resized_down.shape, (2, 2))

        # Nearest mode
        resized_nearest = stv_cv.resize(img, (8, 8), mode="nearest")
        self.assertEqual(resized_nearest.shape, (8, 8))

        # 3-channel image
        img_3c = np.stack([img] * 3, axis=-1)
        resized_3c = stv_cv.resize(img_3c, (10, 12), mode="bilinear")
        self.assertEqual(resized_3c.shape, (12, 10, 3))

    def test_letterbox(self):
        img = np.full((100, 200, 3), 200, dtype=np.uint8)
        boxed, ratio, (dw, dh) = stv_cv.letterbox(img, (640, 640), auto=False)
        self.assertEqual(boxed.shape, (640, 640, 3))
        self.assertGreater(ratio[0], 0.0)
        self.assertGreaterEqual(dw, 0.0)
        self.assertGreaterEqual(dh, 0.0)

    def test_morphology(self):
        mask = np.zeros((16, 16), dtype=np.uint8)
        mask[5:11, 5:11] = 255

        eroded = stv_cv.erode(mask, ksize=3)
        dilated = stv_cv.dilate(mask, ksize=3)
        self.assertLess(np.sum(eroded > 0), np.sum(mask > 0))
        self.assertGreater(np.sum(dilated > 0), np.sum(mask > 0))

        opened = stv_cv.morphology_open(mask, ksize=3)
        closed = stv_cv.morphology_close(mask, ksize=3)
        self.assertEqual(opened.shape, (16, 16))
        self.assertEqual(closed.shape, (16, 16))

    def test_filters(self):
        img = np.random.randint(0, 255, (20, 20), dtype=np.uint8)
        blurred = stv_cv.gaussian_blur(img, ksize=5, sigma=1.0)
        self.assertEqual(blurred.shape, (20, 20))

        gx, gy, mag = stv_cv.sobel(blurred)
        self.assertEqual(gx.shape, (20, 20))
        self.assertEqual(gy.shape, (20, 20))
        self.assertEqual(mag.shape, (20, 20))

        # Bimodal image for Otsu
        bimodal = np.zeros((30, 30), dtype=np.uint8)
        bimodal[:15, :] = 20
        bimodal[15:, :] = 220
        thresh, binary = stv_cv.otsu_threshold(bimodal)
        self.assertTrue(20 <= thresh < 220)
        self.assertEqual(binary[0, 0], 0)
        self.assertEqual(binary[25, 25], 255)

    def test_draw_primitives(self):
        canvas = np.zeros((40, 40, 3), dtype=np.uint8)

        # Draw box
        stv_cv.draw_box(canvas, 5, 5, 25, 25, (0, 255, 0), thickness=2)
        self.assertEqual(canvas[5, 10, 1], 255)  # Green top border

        # Draw mask with contours
        mask = np.zeros((40, 40), dtype=np.uint8)
        mask[10:20, 10:20] = 255
        stv_cv.draw_mask(canvas, mask, (255, 0, 0), alpha=0.5, border_thickness=2)

        # Put text
        stv_cv.put_text(canvas, "STV", (2, 30), font_scale=0.5, color=(255, 255, 255), bg_color=(0, 0, 0))
        self.assertEqual(canvas.shape, (40, 40, 3))

    def test_image_io_ppm_and_bmp(self):
        img = np.zeros((32, 48, 3), dtype=np.uint8)
        img[8:24, 12:36] = [100, 150, 200]

        with tempfile.TemporaryDirectory() as tmp_dir:
            # 1. PPM roundtrip
            ppm_path = os.path.join(tmp_dir, "test.ppm")
            stv_cv.imwrite(ppm_path, img)
            self.assertTrue(os.path.exists(ppm_path))
            read_ppm = stv_cv.imread(ppm_path)
            np.testing.assert_array_equal(img, read_ppm)

            # 2. BMP roundtrip
            bmp_path = os.path.join(tmp_dir, "test.bmp")
            stv_cv.imwrite(bmp_path, img)
            self.assertTrue(os.path.exists(bmp_path))
            read_bmp = stv_cv.imread(bmp_path)
            np.testing.assert_array_equal(img, read_bmp)


if __name__ == "__main__":
    unittest.main()
