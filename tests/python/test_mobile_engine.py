"""
SpaceTeknopoliVision - Phase 5 (Mobile & Embedded Engine) Python Verification Suite.

Tests:
1. PyTorch NC4HW4 [N, C/4, H, W, 4] Tensor Packing and Planar NCHW Roundtrip.
2. AES-256-GCM Encrypted .stvm Model Export, Header Verification & Decryption.
3. STVMPredictor Loading of Encrypted .stvm with Key Verification and Tamper Protection.
4. Mobile Architecture Profiler & Adreno/Mali Target Parameter Query.
5. Dynamic Resolutions & Classes on Mobile Predictor (Horizontal, Vertical, Square).
"""

import os
import unittest
import struct
import json
import torch
import numpy as np

from stv_net.config import STVNetConfig
from stv_net.model import STVNet
from stv_net.hal.mobile import nchw_to_nc4hw4, nc4hw4_to_nchw, get_mobile_architecture_info
from stv_net.engine.exporter import STVMExporter
from stv_net.engine.predictor import STVMPredictor


class TestMobileEngine(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(42)
        np.random.seed(42)
        self.tmp_enc_stvm = "tests/test_mobile_encrypted.stvm"

    def tearDown(self):
        if os.path.exists(self.tmp_enc_stvm):
            os.remove(self.tmp_enc_stvm)

    def test_mobile_tensor_pack_pytorch(self):
        """Verifies PyTorch NCHW <-> NC4HW4 mobile layout conversion bitwise exactness."""
        N, C, H, W = 2, 7, 16, 16
        x = torch.randn(N, C, H, W)

        # 1. Pack to mobile layout: [2, 2, 16, 16, 4]
        x_c4 = nchw_to_nc4hw4(x)
        self.assertEqual(x_c4.shape, (N, 2, H, W, 4))

        # Check that the padded channel (index 7, channel 4 in block 1) is 0.0
        pad_channel = x_c4[:, 1, :, :, 3]
        self.assertTrue((pad_channel == 0.0).all())

        # 2. Unpack back to planar NCHW
        x_restored = nc4hw4_to_nchw(x_c4, orig_channels=C)
        self.assertEqual(x_restored.shape, (N, C, H, W))

        # 3. Exact correspondence
        diff = torch.max(torch.abs(x - x_restored)).item()
        print(f"\n      [Mobile TensorPack] Max Diff after NC4HW4 Roundtrip: {diff:.2e} (Target: 0.0)")
        self.assertEqual(diff, 0.0)

    def test_encrypted_stvm_export_and_predict(self):
        """Verifies AES-256-GCM model encryption, header IV/tag serialization and predictor loading."""
        cfg = STVNetConfig.nano(num_classes=3)
        model = STVNet(cfg)
        model.eval()

        # 1. Export with AES-256-GCM encryption and Adreno target tag
        res = STVMExporter.export_to_stvm(
            model=model,
            filepath=self.tmp_enc_stvm,
            precision="fp16",
            metadata={"dataset": "space_mobile", "target": "adreno"},
            fuse_reparam=True,
            encrypt=True,
            target_mobile_arch="adreno"
        )

        self.assertTrue(res["is_encrypted"])
        self.assertIn("aes_key", res)
        self.assertEqual(len(res["aes_key"]), 32)
        self.assertEqual(len(res["gcm_iv"]), 12)
        self.assertEqual(len(res["gcm_tag"]), 16)
        aes_key = res["aes_key"]

        # 2. Inspect raw file header: is_encrypted flag should be 1
        with open(self.tmp_enc_stvm, "rb") as f:
            header_bytes = f.read(128)
            (
                magic, v_maj, v_min, task_flag, prec_flag, is_enc,
                meta_off, meta_sz, graph_off, graph_sz, weights_off, weights_sz,
                iv_raw, tag_raw, _
            ) = struct.unpack("<IHHIIIQQQQQQ12s16s32s", header_bytes)

        self.assertEqual(magic, 0x5354564D)
        self.assertEqual(is_enc, 1)
        self.assertEqual(iv_raw, res["gcm_iv"])
        self.assertEqual(tag_raw, res["gcm_tag"])

        # 3. Loading without key MUST raise ValueError
        with self.assertRaises(ValueError):
            STVMPredictor(self.tmp_enc_stvm, aes_key=None)

        # 4. Loading with wrong key MUST raise an exception (tag mismatch)
        wrong_key = os.urandom(32)
        with self.assertRaises(Exception):
            STVMPredictor(self.tmp_enc_stvm, aes_key=wrong_key)

        # 5. Loading with valid key MUST succeed and run inference
        predictor = STVMPredictor(self.tmp_enc_stvm, aes_key=aes_key, conf_thresh=0.0)
        self.assertEqual(predictor.metadata.get("target_mobile_arch"), "adreno")

        img = torch.rand(3, 128, 128)
        out = predictor.predict(img, orig_size=(720, 1280))
        self.assertIn("boxes", out)
        self.assertIn("masks", out)
        self.assertEqual(out["num_detections"], cfg.num_queries)
        print(f"\n      [Mobile Encrypted STVM] Decrypted and Decoded {out['num_detections']} queries with valid AES-256-GCM key.")

    def test_mobile_architecture_profiler(self):
        """Verifies mobile hardware profiler parameters."""
        info = get_mobile_architecture_info()
        self.assertEqual(info["vector_pack_width"], 4)
        self.assertIn("NC4HW4", info["supported_layouts"])
        self.assertIn("Adreno", info["adreno_optimal_format"])
        self.assertIn("Mali", info["mali_optimal_format"])
        print(f"\n      [Mobile Profiler] Layout: {info['supported_layouts']} | Pack Width: {info['vector_pack_width']}")

    def test_mobile_dynamic_resolutions(self):
        """Verifies mobile inference on dynamic rectangular canvases."""
        cfg = STVNetConfig.nano(num_classes=2)
        model = STVNet(cfg)

        res = STVMExporter.export_to_stvm(
            model=model,
            filepath=self.tmp_enc_stvm,
            precision="fp16",
            fuse_reparam=True,
            encrypt=True
        )

        predictor = STVMPredictor(self.tmp_enc_stvm, aes_key=res["aes_key"], conf_thresh=0.0)

        # Horizontal 16:9 canvas (288 x 512)
        img_horiz = np.random.randint(0, 256, (288, 512, 3), dtype=np.uint8)
        out_h = predictor.predict(img_horiz)
        self.assertEqual(out_h["masks"].shape, (cfg.num_queries, 288, 512))

        # Vertical 9:16 canvas (512 x 288)
        img_vert = np.random.randint(0, 256, (512, 288, 3), dtype=np.uint8)
        out_v = predictor.predict(img_vert)
        self.assertEqual(out_v["masks"].shape, (cfg.num_queries, 512, 288))
        print(f"\n      [Mobile Dynamic Canvas] Horizontal Mask: {out_h['masks'].shape} | Vertical Mask: {out_v['masks'].shape}")


if __name__ == "__main__":
    unittest.main()
