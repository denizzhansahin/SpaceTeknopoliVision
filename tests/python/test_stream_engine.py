"""
Unit Tests for Phase 6: SpaceTeknopoliVision SDK, Stream Engine, and Trainer Facade.
"""

import unittest
import tempfile
import shutil
import sys
import os
from pathlib import Path

# Add repo root to sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch

from spaceteknopolivision.dataset.dataset_builder import DatasetBuilder
from spaceteknopolivision.engine.vision_engine import VisionEngine, STVResult
from spaceteknopolivision.engine.trainer_facade import Trainer
from stv_net.config import STVNetConfig
from stv_net.model import STVNet


class TestPhase6StreamEngine(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_01_dataset_builder_and_synthetic_dataset(self):
        yaml_path = DatasetBuilder.create_synthetic_dataset(
            output_dir=self.temp_dir, num_train=3, num_val=2
        )
        self.assertTrue(Path(yaml_path).is_file())

        cfg = DatasetBuilder.parse_yaml(yaml_path)
        self.assertEqual(cfg["nc"], 3)
        self.assertEqual(len(cfg["names"]), 3)

        # Test dual label parsing
        cls_id, coords, mode = DatasetBuilder.parse_label_line("0 0.5 0.5 0.2 0.4")
        self.assertEqual(cls_id, 0)
        self.assertEqual(mode, "bbox")
        self.assertEqual(len(coords), 4)

        cls_id2, coords2, mode2 = DatasetBuilder.parse_label_line("1 0.1 0.1 0.5 0.1 0.5 0.5 0.1 0.5")
        self.assertEqual(cls_id2, 1)
        self.assertEqual(mode2, "polygon")
        self.assertEqual(len(coords2), 8)

    def test_02_vision_engine_predict_and_plot(self):
        # Create a nano model
        cfg = STVNetConfig.nano(num_classes=3)
        model = STVNet(cfg)
        model.eval()

        engine = VisionEngine(model=model, device="cpu", conf=0.1)

        # Create dummy image
        img = np.ones((64, 64, 3), dtype=np.uint8) * 128
        result = engine.predict(img)

        self.assertIsInstance(result, STVResult)
        self.assertEqual(result.orig_img.shape, (64, 64, 3))
        self.assertIn("inference_ms", result.speed)

        # Plot result with alpha blending
        rendered = result.plot(alpha=0.4)
        self.assertEqual(rendered.shape, (64, 64, 3))
        self.assertEqual(rendered.dtype, np.uint8)

        # Save result to file
        out_ppm = Path(self.temp_dir) / "output.ppm"
        result.save(out_ppm)
        self.assertTrue(out_ppm.is_file())
        self.assertGreater(out_ppm.stat().st_size, 0)

    def test_03_stream_generator_synthetic(self):
        cfg = STVNetConfig.nano(num_classes=2)
        model = STVNet(cfg)
        model.eval()

        engine = VisionEngine(model=model, device="cpu", conf=0.1)

        frames_seen = 0
        for frame_id, result in engine.stream(source="synthetic", max_frames=4, fps=100.0):
            self.assertEqual(frame_id, frames_seen)
            self.assertIsInstance(result, STVResult)
            frames_seen += 1

        self.assertEqual(frames_seen, 4)

    def test_04_trainer_facade_and_stvm_export(self):
        # Generate small dataset
        yaml_path = DatasetBuilder.create_synthetic_dataset(
            output_dir=self.temp_dir, num_train=2, num_val=1
        )

        out_run = Path(self.temp_dir) / "runs"
        trainer = Trainer(
            data=yaml_path,
            model="n",
            epochs=1,
            batch=2,
            imgsz=64,
            device="cpu",
            output_dir=out_run,
        )

        results = trainer.train()
        self.assertTrue(Path(results["model_pt"]).is_file())
        self.assertTrue(Path(results["model_stvm"]).is_file())
        self.assertGreater(Path(results["model_stvm"]).stat().st_size, 128)

        # Verify VisionEngine can load the newly exported .stvm model!
        engine = VisionEngine(model=results["model_stvm"], device="cpu")
        sample_img = np.zeros((64, 64, 3), dtype=np.uint8)
        res = engine.predict(sample_img)
        self.assertIsInstance(res, STVResult)

    def test_05_other_dataset_layouts_and_tolerances(self):
        import yaml
        from stv_net.dataset.dual_dataset import STVDualDataset

        # 1. Flat co-located layout: images and labels in same folder
        flat_dir = Path(self.temp_dir) / "flat_dataset"
        flat_dir.mkdir(parents=True, exist_ok=True)

        dummy_img = np.zeros((32, 32, 3), dtype=np.uint8)
        img_p = flat_dir / "obj_01.ppm"
        with open(img_p, "wb") as f:
            f.write(b"P6\n32 32\n255\n" + dummy_img.tobytes())

        # 5 tokens (standard bbox) + 6 tokens (bbox with conf) + polygon
        lbl_p = flat_dir / "obj_01.txt"
        with open(lbl_p, "w") as f:
            f.write("0 0.5 0.5 0.2 0.2\n")
            f.write("1 0.6 0.6 0.3 0.3 0.95\n")
            f.write("2 0.1 0.1 0.4 0.1 0.4 0.4 0.1 0.4\n")

        ds = STVDualDataset(images_dir=str(flat_dir), labels_dir=str(flat_dir))
        self.assertEqual(len(ds), 1)
        sample = ds[0]
        # Should parse 2 bboxes (5-token and 6-token) and 1 polygon
        self.assertEqual(sample["boxes"].shape[0], 2)
        self.assertEqual(sample["masks"].shape[0], 1)


if __name__ == "__main__":
    unittest.main()
