"""
SpaceTeknopoliVision - Phase 4 (STV-HAL & .stvm Engine) Verification Suite.

Tests:
1. Device Context & Accelerator Detection (Metal / MPS / CUDA / Host CPU)
2. INT8 PTQ MinMax & KL-Divergence Calibration SNR
3. Model Reparameterization Fusion & Export to 64-byte Aligned .stvm File
4. STVMPredictor Loading from .stvm and Dynamic Resolution Forward Inference
5. Decoding Quality: Bounding Boxes (xyxy) and Segmentation Masks (H x W)
6. Numerical Equivalence between PyTorch Model and .stvm Predictor
"""

import os
import unittest
import struct
import json
import torch
import numpy as np

from stv_net.config import STVNetConfig
from stv_net.model import STVNet
from stv_net.hal.device import select_optimal_device, get_device_info
from stv_net.hal.quantizer import PyTorchINT8Quantizer
from stv_net.engine.exporter import STVMExporter
from stv_net.engine.predictor import STVMPredictor


class TestHALAndSTVMEngine(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(42)
        np.random.seed(42)
        self.tmp_stvm_fp16 = "tests/test_model_nano_fp16.stvm"
        self.tmp_stvm_fp32 = "tests/test_model_nano_fp32.stvm"
        self.tmp_stvm_int8 = "tests/test_model_nano_int8.stvm"

    def tearDown(self):
        for path in [self.tmp_stvm_fp16, self.tmp_stvm_fp32, self.tmp_stvm_int8]:
            if os.path.exists(path):
                os.remove(path)

    def test_hal_device_query(self):
        """Verifies HAL device selection and query diagnostics."""
        info = get_device_info()
        self.assertIn("platform", info)
        self.assertIn("optimal_device", info)
        self.assertIn("machine", info)
        print(f"\n      [HAL Device Query] Detected Platform: {info['platform']} | Machine: {info['machine']} | Optimal: {info['optimal_device']}")

        dev = select_optimal_device()
        self.assertIsInstance(dev, torch.device)

    def test_int8_quantization_minmax(self):
        """Verifies INT8 MinMax quantization error bound and reconstruction SNR."""
        data = torch.randn(1024, 64) * 2.5
        params = PyTorchINT8Quantizer.calibrate_minmax(data)
        self.assertGreater(params.scale, 0.0)

        q = PyTorchINT8Quantizer.quantize(data, params.scale)
        deq = PyTorchINT8Quantizer.dequantize(q, params.scale)

        # Max error bound: |x - deq| <= scale * 0.5 + 1e-4
        max_err = torch.max(torch.abs(data - deq)).item()
        self.assertLessEqual(max_err, params.scale * 0.5 + 1e-4)

        # Signal-to-Noise Ratio (SNR)
        signal_pwr = (data ** 2).sum().item()
        noise_pwr = ((data - deq) ** 2).sum().item()
        snr_db = 10.0 * np.log10(signal_pwr / max(noise_pwr, 1e-9))
        print(f"\n      [HAL Quantizer] INT8 MinMax SNR: {snr_db:.2f} dB (Target: > 35 dB)")
        self.assertGreater(snr_db, 35.0)

    def test_int8_quantization_kl_divergence(self):
        """Verifies INT8 KL-Divergence calibration and clipping on heavy-tailed tensor."""
        # Create bell-shaped tensor with some outlier activations
        data = torch.randn(2048) * 1.5
        data[0] = 12.0
        data[1] = -14.0

        params = PyTorchINT8Quantizer.calibrate_kl_divergence(data, num_bins=1024, num_quant_bins=128)
        self.assertGreater(params.scale, 0.0)
        self.assertLessEqual(params.threshold, float(data.abs().max()) + 1e-5)

        q = PyTorchINT8Quantizer.quantize(data, params.scale)
        deq = PyTorchINT8Quantizer.dequantize(q, params.scale)

        signal_pwr = (data ** 2).sum().item()
        noise_pwr = ((data - deq) ** 2).sum().item()
        snr_db = 10.0 * np.log10(signal_pwr / max(noise_pwr, 1e-9))
        print(f"\n      [HAL Quantizer] INT8 KL-Divergence SNR: {snr_db:.2f} dB")
        self.assertGreater(snr_db, 14.0)

    def test_stvm_export_format_and_alignment(self):
        """Verifies .stvm binary packaging, 128-byte header, and 64-byte alignment."""
        cfg = STVNetConfig.nano(num_classes=3)
        model = STVNet(cfg)

        res = STVMExporter.export_to_stvm(
            model=model,
            filepath=self.tmp_stvm_fp16,
            precision="fp16",
            metadata={"dataset": "space_vision", "version": "1.0"},
            fuse_reparam=True
        )

        self.assertTrue(os.path.exists(self.tmp_stvm_fp16))
        file_sz = os.path.getsize(self.tmp_stvm_fp16)
        print(f"\n      [STVM Exporter] Exported .stvm Size: {file_sz / 1024:.2f} KB | Tensors: {res['num_tensors']}")

        # Read binary header
        with open(self.tmp_stvm_fp16, "rb") as f:
            header_bytes = f.read(128)
            (
                magic, v_maj, v_min, task_flag, prec_flag, is_enc,
                meta_off, meta_sz, graph_off, graph_sz, weights_off, weights_sz,
                _, _, _
            ) = struct.unpack("<IHHIIIQQQQQQ12s16s32s", header_bytes)

        self.assertEqual(magic, STVMExporter.MAGIC_NUMBER)
        self.assertEqual(v_maj, 1)
        self.assertEqual(v_min, 0)
        self.assertEqual(prec_flag, 1)  # FP16

        # Check 64-byte alignment
        self.assertEqual(meta_off % 64, 0)
        self.assertEqual(graph_off % 64, 0)
        self.assertEqual(weights_off % 64, 0)

    def test_stvm_predictor_inference_and_decoding(self):
        """Verifies STVMPredictor loading from .stvm and running end-to-end inference."""
        cfg = STVNetConfig.nano(num_classes=2)
        model = STVNet(cfg)

        STVMExporter.export_to_stvm(
            model=model,
            filepath=self.tmp_stvm_fp16,
            precision="fp16",
            metadata={"classes": ["object_a", "object_b"]},
            fuse_reparam=True
        )

        # Load predictor on CPU/MPS
        predictor = STVMPredictor(self.tmp_stvm_fp16, conf_thresh=0.0)

        # 1. Inference with torch.Tensor [3, 256, 256]
        x_tensor = torch.rand(3, 256, 256)
        out_t = predictor.predict(x_tensor, orig_size=(720, 1280))

        self.assertIn("boxes", out_t)
        self.assertIn("scores", out_t)
        self.assertIn("labels", out_t)
        self.assertIn("masks", out_t)
        self.assertEqual(out_t["num_detections"], cfg.num_queries)
        self.assertEqual(out_t["boxes"].shape, (cfg.num_queries, 4))
        self.assertEqual(out_t["masks"].shape, (cfg.num_queries, 720, 1280))

        # Check unnormalized box bounds
        boxes = out_t["boxes"]
        self.assertTrue((boxes[:, 0] >= 0).all())
        self.assertTrue((boxes[:, 2] <= 1280).all())
        self.assertTrue((boxes[:, 1] >= 0).all())
        self.assertTrue((boxes[:, 3] <= 720).all())

        # 2. Inference with numpy.ndarray [H, W, 3] uint8
        img_np = np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)
        out_np = predictor.predict(img_np)
        self.assertEqual(out_np["num_detections"], cfg.num_queries)
        self.assertEqual(out_np["masks"].shape, (cfg.num_queries, 480, 640))
        print(f"\n      [STVM Predictor] Decoded {out_t['num_detections']} queries -> Boxes: {out_t['boxes'].shape}, Masks: {out_t['masks'].shape}")

    def test_stvm_numerical_equivalence_fp32(self):
        """Verifies exact numerical correspondence between PyTorch fused model and .stvm exported predictor."""
        cfg = STVNetConfig.nano(num_classes=2)
        model = STVNet(cfg)
        model.eval()

        # Export FP32 without extra rounding
        STVMExporter.export_to_stvm(
            model=model,
            filepath=self.tmp_stvm_fp32,
            precision="fp32",
            fuse_reparam=True
        )

        fused_pt = STVMExporter.fuse_model_reparam(model)
        fused_pt.eval()

        predictor = STVMPredictor(self.tmp_stvm_fp32, conf_thresh=0.0)
        device = predictor.device
        fused_pt = fused_pt.to(device)

        x = torch.randn(1, 3, 128, 128, device=device)
        with torch.no_grad():
            pt_out = fused_pt(x)
            stvm_out = predictor.model(x)

        box_diff = torch.max(torch.abs(pt_out.pred_boxes.cpu() - stvm_out.pred_boxes.cpu())).item()
        cls_diff = torch.max(torch.abs(pt_out.pred_obj_logits.cpu() - stvm_out.pred_obj_logits.cpu())).item()
        print(f"\n      [STVM Equivalence] Max Box Diff: {box_diff:.2e} | Max Logits Diff: {cls_diff:.2e}")
        self.assertLess(box_diff, 1e-4)
        self.assertLess(cls_diff, 1e-4)


if __name__ == "__main__":
    unittest.main()
