"""Unit tests for STVNet-Large v3 and STVNet-XLarge v3 ("Reka Nisava") configurations."""

import importlib.util
from pathlib import Path
import sys
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "stv_net" / "config.py"


def _load_config_module():
    spec = importlib.util.spec_from_file_location("stv_net_config_standalone", CONFIG_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


STVNetConfig = _load_config_module().STVNetConfig


class TestV3LargeXLargeConfig(unittest.TestCase):
    def test_large_v3_aliases_and_factory(self):
        expected_channels = [64, 128, 256, 448, 576]
        expected_depths = [3, 5, 5, 3]
        for alias in ("large_v3", "l_v3", "l3", "v3_large", "v3_l", "large-v3"):
            cfg = STVNetConfig.get_variant(alias, num_obj_classes=12)
            self.assertEqual(cfg.variant, "large_v3")
            self.assertEqual(cfg.arch_version, "v3")
            self.assertEqual(cfg.channels, expected_channels)
            self.assertEqual(cfg.depths, expected_depths)
            self.assertEqual(cfg.neck_channels, 256)
            self.assertEqual(cfg.head_channels, 96)
            self.assertEqual(cfg.num_queries, 300)
            self.assertEqual(cfg.num_obj_classes, 12)
            self.assertTrue(cfg.p2_residual)
            self.assertTrue(cfg.p2_spd)
            self.assertTrue(cfg.lite_neck)
            self.assertTrue(cfg.dw_cls_head)
            self.assertAlmostEqual(cfg.o2o_grad_scale, 0.25)
            self.assertFalse(cfg.enable_segm)
            raw_cfg = STVNetConfig._get_variant_raw(alias.replace("-", "_"), 12, 2, True)
            self.assertFalse(raw_cfg.use_cdn)

        factory_cfg = STVNetConfig.large_v3(num_classes=8)
        self.assertEqual(factory_cfg.variant, "large_v3")
        self.assertEqual(factory_cfg.num_obj_classes, 8)
        self.assertEqual(factory_cfg.channels, expected_channels)

    def test_xlarge_v3_aliases_and_factory(self):
        expected_channels = [80, 160, 320, 576, 704]
        expected_depths = [3, 6, 6, 3]
        for alias in ("xlarge_v3", "x_v3", "x3", "v3_xlarge", "v3_x", "xlarge-v3"):
            cfg = STVNetConfig.get_variant(alias, num_obj_classes=80)
            self.assertEqual(cfg.variant, "xlarge_v3")
            self.assertEqual(cfg.arch_version, "v3")
            self.assertEqual(cfg.channels, expected_channels)
            self.assertEqual(cfg.depths, expected_depths)
            self.assertEqual(cfg.neck_channels, 320)
            self.assertEqual(cfg.head_channels, 128)
            self.assertEqual(cfg.num_queries, 500)
            self.assertEqual(cfg.num_obj_classes, 80)
            self.assertTrue(cfg.p2_residual)
            self.assertTrue(cfg.p2_spd)
            self.assertTrue(cfg.lite_neck)
            self.assertTrue(cfg.dw_cls_head)
            self.assertAlmostEqual(cfg.o2o_grad_scale, 0.25)
            self.assertFalse(cfg.enable_segm)
            raw_cfg = STVNetConfig._get_variant_raw(alias.replace("-", "_"), 12, 2, True)
            self.assertFalse(raw_cfg.use_cdn)

        factory_cfg = STVNetConfig.xlarge_v3(num_classes=20)
        self.assertEqual(factory_cfg.variant, "xlarge_v3")
        self.assertEqual(factory_cfg.num_obj_classes, 20)
        self.assertEqual(factory_cfg.channels, expected_channels)

    def test_all_v3_tiers_simd_alignment_and_monotonic_scaling(self):
        tiers = ("nano_v3", "small_v3", "medium_v3", "large_v3", "xlarge_v3")
        cfgs = [STVNetConfig.get_variant(t) for t in tiers]
        for cfg in cfgs:
            self.assertEqual(cfg.arch_version, "v3")
            # 16-byte SIMD alignment across all backbone, neck, and head channels
            for ch in cfg.channels + [cfg.neck_channels, cfg.head_channels]:
                self.assertEqual(ch % 16, 0, f"{cfg.variant} channel {ch} not 16-byte aligned")
            # P5-pruned invariant: P5 channel ratio vs P4 is strictly below 2.0x
            self.assertLess(cfg.channels[4], cfg.channels[3] * 2)

        for prev, curr in zip(cfgs, cfgs[1:]):
            self.assertTrue(
                all(b > a for a, b in zip(prev.channels, curr.channels)),
                f"Expected strictly increasing channels from {prev.variant} to {curr.variant}",
            )
            self.assertGreater(curr.neck_channels, prev.neck_channels)

    def test_unknown_variant_error_lists_large_and_xlarge_v3(self):
        with self.assertRaises(ValueError) as ctx:
            STVNetConfig.get_variant("nonexistent_v99")
        msg = str(ctx.exception)
        self.assertIn("large_v3", msg)
        self.assertIn("xlarge_v3", msg)

    def test_optional_torch_forward_and_fuse(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch not installed in this environment")

        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from stv_net.model_v3 import STVNetV3

        expected_deploy = {
            "large_v3": 14_382_000,
            "xlarge_v3": 23_695_000,
        }
        x = torch.randn(1, 3, 256, 256)
        for variant, approx_deploy in expected_deploy.items():
            cfg = STVNetConfig.get_variant(variant, num_obj_classes=2)
            model = STVNetV3(cfg).eval()
            train_params = sum(p.numel() for p in model.parameters())
            model.fuse_for_inference()
            deploy_params = sum(p.numel() for p in model.parameters())
            self.assertLess(deploy_params, train_params)
            self.assertAlmostEqual(deploy_params, approx_deploy, delta=20_000)
            with torch.no_grad():
                out = model(x)
            self.assertIsNotNone(out)


if __name__ == "__main__":
    unittest.main()
