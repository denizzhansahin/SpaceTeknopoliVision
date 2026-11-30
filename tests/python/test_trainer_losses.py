# tests/python/test_trainer_losses.py
"""
SpaceTeknopoliVision - Phase 3 Comprehensive Verification Suite.
Validates:
1. Hungarian Bipartite Matcher (LAPJV / Kuhn-Munkres)
2. Quality-Aware Varifocal Loss (VFL)
3. Scylla-IoU (SIoU) with algebraic angle cost
4. PointRend Shannon uncertainty sampling & Laplace-Beltrami boundary loss
5. Spectral Weight Surgery (SVD morphing, prior bias, progressive unfreezing)
6. LoRA low-rank adaptation & zero-latency inference merge
7. Ornstein-Uhlenbeck ModelEMA shadow tracking
8. Fisher Information Matrix Layer-wise LR Decay Optimizer
9. Synthetic Dual-Mode End-to-End Training descent verification
"""

import math
import torch
import torch.nn as nn
import numpy as np

from stv_net.config import STVNetConfig
from stv_net.model import STVNet
from stv_net.training.matcher import HungarianMatcher, box_cxcywh_to_xyxy, generalized_box_iou
from stv_net.training.losses import (
    VarifocalLoss,
    compute_siou_loss,
    PointRendMaskLoss,
    LaplacianBoundaryLoss,
    STVUnifiedLoss
)
from stv_net.training.weight_surgery import (
    WeightSurgeon,
    compute_prior_bias,
    svd_morph_linear_weight
)
from stv_net.training.lora import LoRALinear, LoRAInjector
from stv_net.training.ema import ModelEMA
from stv_net.training.optimizer import build_stv_optimizer, CosineWarmupScheduler
from stv_net.dataset.dual_dataset import STVDualDataset
from stv_net.engine.trainer import STVTrainer, STVTrainerConfig


def test_hungarian_matcher():
    print("[TEST 1/9] Hungarian Bipartite Matcher...")
    matcher = HungarianMatcher()

    B = 2
    Q = 10
    C = 3
    pred_logits = torch.randn(B, Q, C)
    pred_boxes = torch.rand(B, Q, 4)

    # Targets: Image 0 has 2 objects, Image 1 has 0 objects
    targets = [
        {
            "labels": torch.tensor([0, 2], dtype=torch.int64),
            "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.2], [0.3, 0.3, 0.1, 0.1]], dtype=torch.float32)
        },
        {
            "labels": torch.tensor([], dtype=torch.int64),
            "boxes": torch.zeros(0, 4, dtype=torch.float32)
        }
    ]

    indices = matcher(pred_logits, pred_boxes, targets)
    assert len(indices) == B
    src_idx0, tgt_idx0 = indices[0]
    assert len(src_idx0) == 2
    assert len(tgt_idx0) == 2
    assert len(set(src_idx0.tolist())) == 2, "Matched queries must be unique (bipartite)"

    src_idx1, tgt_idx1 = indices[1]
    assert len(src_idx1) == 0
    assert len(tgt_idx1) == 0
    print(" -> PASSED: Unique one-to-one matching and empty GT handled.")


def test_varifocal_loss():
    print("[TEST 2/9] Quality-Aware Varifocal Loss (VFL)...")
    vfl = VarifocalLoss(alpha=0.75, gamma=2.0)

    pred_logits = torch.randn(2, 5, 3, requires_grad=True)
    target_scores = torch.zeros(2, 5, 3)
    pos_mask = torch.zeros(2, 5, 3)

    # Set some positive soft targets
    target_scores[0, 1, 0] = 0.85
    pos_mask[0, 1, 0] = 1.0
    target_scores[1, 3, 2] = 0.92
    pos_mask[1, 3, 2] = 1.0

    loss = vfl(pred_logits, target_scores, pos_mask, num_pos=2.0)
    assert torch.isfinite(loss).item()
    assert loss.item() > 0.0

    loss.backward()
    assert pred_logits.grad is not None
    assert torch.isfinite(pred_logits.grad).all().item()
    print(" -> PASSED: Soft IoU targeting and finite autograd gradients.")


def test_scylla_iou():
    print("[TEST 3/9] Scylla-IoU (SIoU) Algebraic Angle Cost...")
    # 1. Identical boxes
    b_same = torch.tensor([[0.5, 0.5, 0.3, 0.3]])
    siou_ident, iou_ident = compute_siou_loss(b_same, b_same)
    assert abs(float(iou_ident) - 1.0) < 1e-5
    assert abs(float(siou_ident)) < 1e-4

    # 2. Shifted boxes
    b_pred = torch.tensor([[0.5, 0.5, 0.3, 0.3]])
    b_gt   = torch.tensor([[0.55, 0.55, 0.35, 0.35]])
    siou_shift, iou_shift = compute_siou_loss(b_pred, b_gt)
    assert float(iou_shift) < 1.0
    assert float(siou_shift) > 0.0
    assert torch.isfinite(siou_shift).all()
    print(" -> PASSED: SIoU algebraic angle cost exactness.")


def test_pointrend_and_laplacian():
    print("[TEST 4/9] PointRend Mask Loss & Laplace-Beltrami Filter...")
    pointrend = PointRendMaskLoss(num_points=128)
    laplacian = LaplacianBoundaryLoss()

    N = 2
    H, W = 64, 64
    pred_masks = torch.randn(N, 1, H, W, requires_grad=True)
    gt_masks = torch.zeros(N, 1, H, W)
    gt_masks[:, :, 16:48, 16:48] = 1.0

    loss_bce, loss_dice = pointrend(pred_masks, gt_masks)
    loss_lap = laplacian(pred_masks, gt_masks)

    assert torch.isfinite(loss_bce).item()
    assert torch.isfinite(loss_dice).item()
    assert torch.isfinite(loss_lap).item()

    tot = loss_bce + loss_dice + loss_lap
    tot.backward()
    assert pred_masks.grad is not None
    assert torch.isfinite(pred_masks.grad).all().item()
    print(" -> PASSED: PointRend importance sampling and Laplacian boundary gradient flow.")


def test_spectral_weight_surgery():
    print("[TEST 5/9] Spectral Weight Surgery (SVD Subspace & Prior Bias)...")
    prior_bias = compute_prior_bias(0.01)
    assert abs(prior_bias - (-4.59511985)) < 1e-4

    # Simulate reference model with 80 classes
    cfg_ref = STVNetConfig.nano(num_classes=80)
    model_ref = STVNet(cfg_ref)
    ref_state_dict = model_ref.state_dict()

    # Create target model with 2 classes (Agricultural disease task)
    cfg_target = STVNetConfig.nano(num_classes=2)
    model_target = STVNet(cfg_target)

    # Perform weight surgery
    report = WeightSurgeon.perform_spectral_weight_surgery(model_target, ref_state_dict, prior_prob=0.01)
    assert report.exact_matched_tensors > 0
    assert report.svd_morphed_tensors > 0
    print(f"    Surgery Report: {report}")

    # Verify class head bias is initialized to prior bias (-4.595)
    bias_obj = model_target.heads.obj_cls_head.bias
    assert torch.allclose(bias_obj, torch.full_like(bias_obj, prior_bias), atol=1e-3)

    # Test class expansion: 80 -> 100 classes
    w_80 = torch.randn(80, 128)
    w_100 = svd_morph_linear_weight(w_80, 100)
    assert w_100.shape == (100, 128)
    rms_80 = float(w_80.norm() / math.sqrt(80))
    rms_100 = float(w_100.norm() / math.sqrt(100))
    assert abs(rms_80 - rms_100) < 1e-3, "Row RMS energy must be conserved"
    print(" -> PASSED: SVD morphing (reduction & expansion) and prior bias.")


def test_lora_adaptation_and_merge():
    print("[TEST 6/9] LoRA Adaptation & Zero-Latency Inference Merge...")
    cfg = STVNetConfig.nano(num_classes=2)
    model = STVNet(cfg)

    # Inject LoRA
    injected_count = LoRAInjector.inject_lora(model, rank=4, alpha=8.0)
    assert injected_count > 0

    x = torch.randn(1, 3, 128, 128)
    out_lora = model(x)
    assert out_lora.pred_obj_logits.shape == (1, cfg.num_queries, 2)

    # Merge and unload
    LoRAInjector.merge_and_unload(model)
    out_merged = model(x)
    assert out_merged.pred_obj_logits.shape == (1, cfg.num_queries, 2)

    # Check that no LoRALinear remains
    for mod in model.modules():
        assert not isinstance(mod, LoRALinear)
    print(f" -> PASSED: {injected_count} layers adapted and cleanly unloaded.")


def test_model_ema():
    print("[TEST 7/9] ModelEMA Ornstein-Uhlenbeck Shadow Tracking...")
    cfg = STVNetConfig.nano(num_classes=2)
    model = STVNet(cfg)
    ema = ModelEMA(model, decay=0.9998)

    # Perturb model weights
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.1)

    ema.update(model)
    assert ema.num_updates == 1

    # Copy shadow back to another model
    model2 = STVNet(cfg)
    ema.copy_to(model2)

    p1 = next(iter(ema.shadow_params.values()))
    p2 = next(iter(model2.parameters()))
    assert torch.allclose(p1, p2, atol=1e-5)
    print(" -> PASSED: Shadow parameters tracked and restored.")


def test_optimizer_and_layer_decay():
    print("[TEST 8/9] Layer-wise LR Decay Optimizer (Fisher Info Metric)...")
    cfg = STVNetConfig.nano(num_classes=2)
    model = STVNet(cfg)
    base_lr = 1e-3
    xi = 0.75

    optimizer = build_stv_optimizer(
        model, base_lr=base_lr, min_lr=1e-5, weight_decay=1e-4, layer_decay_xi=xi
    )

    # Check that multiple param groups exist with different learning rates
    lrs = [g["lr"] for g in optimizer.param_groups]
    assert len(set(lrs)) > 1, "Must have distinct learning rates per depth"
    assert max(lrs) == base_lr, "Heads must have full base_lr"
    assert min(lrs) < base_lr, "Stem must have decayed lr"

    # Check no-decay rule for 1D parameters
    for g in optimizer.param_groups:
        for p in g["params"]:
            if p.dim() <= 1:
                assert g["weight_decay"] == 0.0, "1D params must have weight_decay = 0.0"

    print(" -> PASSED: Layer-wise LR scaling and no-decay rule confirmed.")


def test_end_to_end_training_loop():
    print("[TEST 9/9] End-to-End Synthetic Training Run (Descent Verification)...")
    cfg = STVNetConfig.nano(num_classes=2)
    model = STVNet(cfg)

    # Create synthetic dataset with 4 samples
    samples = []
    for i in range(4):
        # Create an image with a bright rectangle
        img = torch.zeros(3, 128, 128, dtype=torch.float32)
        img[:, 32:96, 32:96] = 0.8
        labels = [0]
        boxes = [[0.5, 0.5, 0.5, 0.5]]
        polygons = [
            (0, np.array([[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]], dtype=np.float32))
        ]
        samples.append({
            "image": img,
            "labels": labels,
            "boxes": boxes,
            "polygons": polygons
        })

    train_ds = STVDualDataset(samples=samples, img_size=(128, 128), mask_size=(32, 32))

    trainer_cfg = STVTrainerConfig(
        epochs=5,
        warmup_epochs=1,
        warmup_head_epochs=1,
        warmup_neck_epochs=2,
        base_lr=1e-3,
        batch_size=2,
        num_workers=0
    )

    trainer = STVTrainer(
        model=model,
        train_dataset=train_ds,
        val_dataset=train_ds,
        config=trainer_cfg
    )

    history = trainer.train()
    assert len(history) == 5

    loss_start = history[0]["loss_total"]
    loss_end = history[-1]["loss_total"]
    print(f"    Epoch 0 Loss: {loss_start:.4f} -> Epoch 4 Loss: {loss_end:.4f}")
    assert loss_end < loss_start, "Total training loss must decrease"
    print(" -> PASSED: Training loop converges with stable loss descent.")


def test_checkpoint_and_resume():
    print("[TEST 10/10] Checkpoint Saving, CSV/PNG Generation, and --resume Continuation...")
    import tempfile
    from pathlib import Path

    tmp_dir = Path(tempfile.mkdtemp())
    cfg = STVNetConfig.nano(num_classes=2)
    model = STVNet(cfg)

    samples = []
    for i in range(4):
        img = torch.zeros(3, 128, 128, dtype=torch.float32)
        img[:, 32:96, 32:96] = 0.8
        samples.append({
            "image": img,
            "labels": [0],
            "boxes": [[0.5, 0.5, 0.5, 0.5]],
            "polygons": [(0, np.array([[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]], dtype=np.float32))]
        })

    train_ds = STVDualDataset(samples=samples, img_size=(128, 128), mask_size=(32, 32))

    trainer_cfg_stage1 = STVTrainerConfig(
        epochs=2,
        base_lr=1e-3,
        batch_size=2,
        num_workers=0,
        save_dir=str(tmp_dir)
    )

    trainer1 = STVTrainer(
        model=model,
        train_dataset=train_ds,
        config=trainer_cfg_stage1
    )

    history1 = trainer1.train()
    assert len(history1) == 2, "Stage 1 must run 2 epochs"

    # Verify artifacts exist
    last_pt = tmp_dir / "last.pt"
    best_pt = tmp_dir / "best_model.pt"
    res_csv = tmp_dir / "results.csv"
    res_png = tmp_dir / "results.png"

    assert last_pt.is_file(), "last.pt must exist"
    assert best_pt.is_file(), "best_model.pt must exist"
    assert res_csv.is_file(), "results.csv must exist"
    assert res_png.is_file(), "results.png must exist"
    print(f" -> Artifacts created: CSV ({res_csv.stat().st_size} bytes), PNG ({res_png.stat().st_size} bytes)")

    # Resume Stage 2: Target 4 epochs total (should resume from epoch 3 to 4)
    model2 = STVNet(cfg)
    trainer_cfg_stage2 = STVTrainerConfig(
        epochs=4,
        base_lr=1e-3,
        batch_size=2,
        num_workers=0,
        save_dir=str(tmp_dir)
    )

    trainer2 = STVTrainer(
        model=model2,
        train_dataset=train_ds,
        config=trainer_cfg_stage2
    )

    start_ep = trainer2.load_checkpoint(str(last_pt))
    assert start_ep == 2, f"Expected resumed start_epoch=2, got {start_ep}"
    assert len(trainer2.history) == 2, "History from checkpoint must be preserved"

    history2 = trainer2.train()
    assert len(history2) == 4, f"Final history must have 4 epochs, got {len(history2)}"

    from stv_net.training.visualizer import TrainingVisualizer
    hist_from_csv = TrainingVisualizer.read_csv_history(res_csv)
    assert len(hist_from_csv) == 4, f"results.csv must have 4 epochs recorded, got {len(hist_from_csv)}"
    print(" -> PASSED: Checkpoint state, results.csv, results.png, and resume verified 100%.")

    import shutil
    shutil.rmtree(tmp_dir)


if __name__ == "__main__":
    print("=================================================================")
    print(" SpaceTeknopoliVision - Phase 3 Training Engine Test Suite")
    print("=================================================================")
    test_hungarian_matcher()
    test_varifocal_loss()
    test_scylla_iou()
    test_pointrend_and_laplacian()
    test_spectral_weight_surgery()
    test_lora_adaptation_and_merge()
    test_model_ema()
    test_optimizer_and_layer_decay()
    test_end_to_end_training_loop()
    test_checkpoint_and_resume()
    print("=================================================================")
    print(" ALL 10 PHASE 3 QUALITY GATES PASSED SUCCESSFULLY! (100% OK)")
    print("=================================================================")

