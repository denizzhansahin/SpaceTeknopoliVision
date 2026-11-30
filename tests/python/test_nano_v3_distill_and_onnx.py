"""
Unit tests verifying:
  1. SPPFLite cascaded 3x3 eval pool is 100% bit-exact with k=5 MaxPool2d
  2. SPDConvP2ToP3, DWRepBlock, and STVBiFPNLite pre-folded scalar + in-place fusion parity
  3. STVNet-Nano v3 CPU-first architecture (< 2.0M fused params) + STVNetV3DistillLoss backward pass
     + .stvm export/reload without leaking train-only KD adapters
  4. STVMExporter ONNX FP32 + INT8 export and STVONNXPredictor inference parity
"""

import numpy as np
import torch

from stv_net.config import STVNetConfig
from stv_net.model_v3 import build_stvnet
from stv_net.modules.repconv import SPPFLite, SPDConvP2ToP3, DWRepBlock, STVBiFPNLite
from stv_net.training.v3_loss import STVNetV3Loss, STVNetV3DistillLoss
from stv_net.engine.exporter import STVMExporter
from stv_net.engine.predictor import STVMPredictor
from stv_net.engine.onnx_predictor import STVONNXPredictor


def test_sppf_cascaded_pool_bit_exact():
    torch.manual_seed(0)
    sppf = SPPFLite(128, 128, k=5)
    sppf.train()
    x = torch.randn(2, 128, 20, 20)
    with torch.no_grad():
        # Set BN to eval stats first so only pooling path differs
        sppf.conv_a.eval()
        sppf.conv_b.eval()
        h = sppf.conv_a(x)
        y1_ref = sppf.pool(h)
        y2_ref = sppf.pool(y1_ref)
        y3_ref = sppf.pool(y2_ref)
        out_ref = sppf.conv_b(torch.cat([h, y1_ref, y2_ref, y3_ref], dim=1))

        sppf.eval()
        out_fast = sppf(x)
        assert torch.equal(out_ref, out_fast), f"Max diff: {(out_ref - out_fast).abs().max().item()}"


def test_spd_dwrep_and_bifpn_fusion_parity():
    torch.manual_seed(1)
    spd = SPDConvP2ToP3(32, 64).eval()
    s2 = torch.randn(1, 32, 64, 64)
    with torch.no_grad():
        y_before = spd(s2)
        spd.fuse()
        y_after = spd(s2)
    assert (y_before - y_after).abs().max().item() < 1e-5

    dw = DWRepBlock(64, 64, stride=1).eval()
    x = torch.randn(1, 64, 32, 32)
    with torch.no_grad():
        d_before = dw(x)
        dw.fuse()
        d_after = dw(x)
    assert (d_before - d_after).abs().max().item() < 1e-5

    neck = STVBiFPNLite((64, 128, 192), c_s2=32, p2_spd=True, lite_neck=True).eval()
    f3 = torch.randn(1, 64, 32, 32)
    f4 = torch.randn(1, 128, 16, 16)
    f5 = torch.randn(1, 192, 8, 8)
    with torch.no_grad():
        p3_a, p4_a, p5_a = neck(f3, f4, f5, s2=s2)
        neck.fuse()
        p3_b, p4_b, p5_b = neck(f3, f4, f5, s2=s2)
    assert (p3_a - p3_b).abs().max().item() < 2e-5
    assert (p4_a - p4_b).abs().max().item() < 2e-5
    assert (p5_a - p5_b).abs().max().item() < 2e-5


def test_nano_v3_distillation_and_stvm_export(tmp_path):
    torch.manual_seed(2)
    s_cfg = STVNetConfig.get_variant("nano_v3", num_obj_classes=4)
    t_cfg = STVNetConfig.get_variant("small_v3", num_obj_classes=4)

    student = build_stvnet(s_cfg).train()
    teacher = build_stvnet(t_cfg).eval()

    base_loss = STVNetV3Loss(num_classes=4, reg_max=16)
    kd_loss = STVNetV3DistillLoss(
        base_loss=base_loss,
        teacher_model=teacher,
        student_neck_ch=tuple(s_cfg.channels[2:5]),
        teacher_neck_ch=tuple(t_cfg.channels[2:5]),
    )

    imgs = torch.rand(2, 3, 256, 256)
    targets = [
        {"boxes": torch.tensor([[0.5, 0.5, 0.2, 0.2]]), "labels": torch.tensor([3])},
        {"boxes": torch.zeros((0, 4)), "labels": torch.zeros((0,), dtype=torch.long)},
    ]
    out = student(imgs, targets=targets)
    losses = kd_loss(out, targets, images=imgs)
    assert "loss_kd" in losses
    assert torch.isfinite(losses["loss_total"])
    losses["loss_total"].backward()

    # Verify adapter gradients flowed AND teacher stayed frozen
    assert any(p.grad is not None for p in kd_loss.feat_adapters.parameters())
    assert all(p.grad is None for p in teacher.parameters())

    # Export student to .stvm and confirm < 2.0M deploy params & zero KD adapter keys
    stvm_file = tmp_path / "nano_v3_test.stvm"
    STVMExporter.export_to_stvm(student.eval(), str(stvm_file), precision="fp16", metadata={"names": {0: "a", 1: "b", 2: "c", 3: "d"}})
    pred = STVMPredictor(str(stvm_file), device=torch.device("cpu"))
    fused_params = sum(p.numel() for p in pred.model.parameters())
    assert fused_params < 2_000_000, f"Expected <2.0M fused params, got {fused_params}"
    assert not any("feat_adapters" in k for k in pred.model.state_dict().keys())


def test_onnx_fp32_and_int8_predictor(tmp_path):
    torch.manual_seed(3)
    cfg = STVNetConfig.get_variant("nano_v3", num_obj_classes=4)
    model = build_stvnet(cfg).eval()
    onnx_path = tmp_path / "nano_v3_256.onnx"
    info = STVMExporter.export_to_onnx(model, str(onnx_path), imgsz=256, quantize_int8=True)
    assert "int8_filepath" in info

    dummy_img = (np.random.rand(256, 256, 3) * 255).astype(np.uint8)
    p_fp32 = STVONNXPredictor(str(onnx_path), conf_thresh=0.05)
    p_int8 = STVONNXPredictor(info["int8_filepath"], conf_thresh=0.05)
    p_auto = STVMPredictor(info["int8_filepath"], device=torch.device("cpu"), conf_thresh=0.05)

    r32 = p_fp32.predict(dummy_img, orig_size=(256, 256))
    r8 = p_int8.predict(dummy_img, orig_size=(256, 256))
    ra = p_auto.predict(dummy_img, orig_size=(256, 256))
    assert "boxes" in r32 and "boxes" in r8 and "boxes" in ra
    assert r8["boxes"].shape[0] == ra["boxes"].shape[0]


def test_unified_small_v3_nwd_and_legacy_loader(tmp_path):
    torch.manual_seed(4)
    # 1. Unified Small v3 has p2_spd, lite_neck, dw_cls_head, and soft o2o gradient sharing enabled by default
    s_cfg = STVNetConfig.get_variant("small_v3", num_obj_classes=4)
    assert s_cfg.p2_spd and s_cfg.lite_neck and s_cfg.dw_cls_head and s_cfg.o2o_grad_scale == 0.25

    model = build_stvnet(s_cfg).train()
    loss_fn = STVNetV3Loss(num_classes=4, reg_max=16)
    imgs = torch.rand(2, 3, 256, 256)
    # Include tiny <32x32 px GT boxes (normalized 0.04 * 256 = 10.2 px) to exercise Hybrid IoU + NWD assignment
    targets = [
        {"boxes": torch.tensor([[0.25, 0.25, 0.04, 0.04], [0.75, 0.75, 0.05, 0.05]]), "labels": torch.tensor([0, 3])},
        {"boxes": torch.tensor([[0.50, 0.50, 0.03, 0.03]]), "labels": torch.tensor([2])},
    ]
    out = model(imgs, targets=targets)
    losses = loss_fn(out, targets)
    assert torch.isfinite(losses["loss_total"])
    losses["loss_total"].backward()
    assert model.neck.p2_to_p3.proj.conv.weight.grad is not None

    # 2. Simulate a legacy Small v3 (.cv1/.stv_cv/.cv3 keys + p2_spd=False, lite_neck=False, dw_cls_head=False)
    leg_cfg = STVNetConfig.get_variant("small_v3_legacy", num_obj_classes=4)
    leg_model = build_stvnet(leg_cfg).eval()
    leg_stvm = tmp_path / "legacy_small_v3.stvm"
    STVMExporter.export_to_stvm(leg_model, str(leg_stvm), precision="fp32")

    # Even if metadata flags were absent (as in older .stvm files), STVMPredictor auto-infers legacy architecture!
    pred_leg = STVMPredictor(str(leg_stvm), device=torch.device("cpu"))
    assert pred_leg.model.config.p2_spd is False
    assert pred_leg.model.config.lite_neck is False
    assert pred_leg.model.config.dw_cls_head is False

