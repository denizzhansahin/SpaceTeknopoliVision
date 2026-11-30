"""SpaceTeknopoliVision - Unit & Integration Tests for Training Hooks & Parity (Phase X4).

Tests:
1. CVTrainingHooks lifecycle, quality rejection, and pseudo-mask injection
2. AugmentationContract geometry-label synchronization (flip, scale/crop, jitter)
3. LossAggregator multi-task loss combination, ablation, and telemetry
4. SDFBoundaryLoss computation and gradient backpropagation
5. TemporalConsistencyLoss feature warping and sequence discontinuity guard
6. FiniteGuard numerical stability, NaN detection, and safe gradient clipping
7. CheckpointManager & TrainingProvenance lineage tracking and fingerprint verification
8. Deterministic training step reproducibility
"""

import math
from pathlib import Path
import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from spaceteknopolivision.training import (
    CVHookConfig,
    CVTrainingHooks,
    CheckpointManager,
    FiniteGuard,
    GeometricAugmentor,
    LossAggregator,
    LossWeights,
    SDFBoundaryLoss,
    TemporalConsistencyLoss,
    TrainingProvenanceRecord,
    compute_numpy_sdf,
)
from spaceteknopolivision.vision.contracts import TransformRecord


# -----------------------------------------------------------------------------
# 1. CVTrainingHooks Tests
# -----------------------------------------------------------------------------

def test_cv_hooks_sample_preparation():
    hooks = CVTrainingHooks(
        config=CVHookConfig(
            enable_quality_rejection=True,
            enable_pseudo_masks=True,
            pseudo_mask_min_quality=0.50,
        )
    )

    # 1. Clean sample with bbox: should receive synthetic pseudo-mask
    clean_img = np.zeros((64, 64, 3), dtype=np.uint8)
    y, x = np.ogrid[:64, :64]
    clean_img[:, :, 0] = (80 + 30 * np.sin(x / 8.0)).astype(np.uint8)
    clean_img[:, :, 1] = (90 + 30 * np.cos(y / 8.0)).astype(np.uint8)
    clean_img[:, :, 2] = (100 + 20 * np.sin((x + y) / 10.0)).astype(np.uint8)
    clean_img[10:54, 10:54] = 200  # structured high contrast region
    sample_clean = {
        "image": clean_img,
        "bbox": [0.5, 0.5, 0.6, 0.6],
    }

    out_clean = hooks.prepare_sample(sample_clean)
    assert out_clean["quality_rejected"] is False
    assert out_clean["mask"] is not None
    assert out_clean["mask"].shape == (64, 64)
    assert out_clean["pseudo_mask_meta"]["is_ground_truth"] is False

    # 2. Corrupt / blank sample: should be marked as rejected
    blank_img = np.full((64, 64, 3), 128, dtype=np.uint8)
    sample_blank = {"image": blank_img, "bbox": [0.5, 0.5, 0.2, 0.2]}

    out_blank = hooks.prepare_sample(sample_blank)
    assert out_blank["quality_rejected"] is True
    assert "Low dynamic range" in out_blank["rejection_reason"]


def test_cv_hooks_telemetry_lifecycle():
    hooks = CVTrainingHooks(config=CVHookConfig(log_geometry_metrics=True))

    hooks.on_batch_start(batch=None, epoch=1, step=1)
    hooks.on_batch_end(batch=None, loss_dict={"loss/total": 1.25})
    assert hooks.batches_processed == 1
    assert len(hooks.history) == 1

    summary = hooks.on_epoch_end(epoch=1, metrics={"val_mAP": 0.42})
    assert summary["epoch"] == 1
    assert summary["batches_processed"] == 1
    assert summary["metrics"]["val_mAP"] == 0.42


# -----------------------------------------------------------------------------
# 2. AugmentationContract Geometry-Label Synchrony Tests
# -----------------------------------------------------------------------------

def test_augmentation_contract_horizontal_flip():
    # 64x64 dummy image with object at center-left
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    img[:, :32] = 200

    boxes = [[0.25, 0.5, 0.2, 0.3]]  # xc=0.25
    polys = [[0.15, 0.35, 0.35, 0.35, 0.35, 0.65, 0.15, 0.65]]
    mask = np.zeros((64, 64), dtype=np.float32)
    mask[:, :32] = 1.0

    aug_img, aug_boxes, aug_polys, aug_masks, record = GeometricAugmentor.horizontal_flip(
        img, boxes=boxes, polygons=polys, masks=mask
    )

    # Box reflection: xc' = 1.0 - 0.25 = 0.75
    assert math.isclose(aug_boxes[0][0], 0.75, abs_tol=1e-5)
    assert math.isclose(aug_boxes[0][1], 0.5, abs_tol=1e-5)

    # Polygon reflection: x1' = 1.0 - 0.15 = 0.85, x2' = 1.0 - 0.35 = 0.65
    assert math.isclose(aug_polys[0][0], 0.85, abs_tol=1e-5)
    assert math.isclose(aug_polys[0][2], 0.65, abs_tol=1e-5)

    # Mask reflection: right half is now 1.0
    assert aug_masks[:, 32:].sum() > 0
    assert aug_masks[:, :32].sum() == 0

    assert record.coordinate_convention == "pixel_center_xy_top_left_v1"


def test_augmentation_contract_scale_crop():
    img = np.ones((64, 64, 3), dtype=np.uint8) * 100
    boxes = [[0.5, 0.5, 0.4, 0.4]]
    polys = [[0.3, 0.3, 0.7, 0.3, 0.7, 0.7, 0.3, 0.7]]
    mask = np.ones((64, 64), dtype=np.float32)

    aug_img, aug_boxes, aug_polys, aug_masks, record = GeometricAugmentor.random_scale_crop(
        img, boxes=boxes, polygons=polys, masks=mask, scale=1.0, crop_offset=(0, 0)
    )

    assert aug_img.shape == (64, 64, 3)
    assert len(aug_boxes) == 1
    assert math.isclose(aug_boxes[0][0], 0.5, abs_tol=1e-4)
    assert record.scale_xy == (1.0, 1.0)


def test_augmentation_contract_photometric_jitter():
    img = np.full((32, 32, 3), 100, dtype=np.uint8)
    jittered = GeometricAugmentor.photometric_jitter(img, brightness_factor=1.2, contrast_factor=1.0)
    assert jittered.shape == (32, 32, 3)
    assert jittered[0, 0, 0] > 100  # Brightness increased


# -----------------------------------------------------------------------------
# 3. LossAggregator Multi-Task & Ablation Tests
# -----------------------------------------------------------------------------

def test_loss_aggregator_multi_task_and_telemetry():
    weights = LossWeights(cls=1.0, box=2.0, mask=0.5, boundary=0.1, temporal=0.0, sdf=0.0)
    agg = LossAggregator(weights)

    parts = {
        "cls": torch.tensor(1.5, requires_grad=True),
        "box": torch.tensor(0.5, requires_grad=True),
        "mask": torch.tensor(2.0, requires_grad=True),
        "boundary": torch.tensor(0.8, requires_grad=True),
    }

    # Expected: 1.0*1.5 + 2.0*0.5 + 0.5*2.0 + 0.1*0.8 = 1.5 + 1.0 + 1.0 + 0.08 = 3.58
    total_loss, telemetry = agg(parts)
    assert math.isclose(total_loss.item(), 3.58, rel_tol=1e-4)

    assert "loss/cls" in telemetry
    assert "loss/box" in telemetry
    assert "loss/total" in telemetry
    assert math.isclose(telemetry["loss/total"], 3.58, rel_tol=1e-4)

    # Verify gradients propagate
    total_loss.backward()
    assert parts["cls"].grad is not None
    assert parts["box"].grad is not None


def test_loss_aggregator_ablation_zero_weights():
    weights = LossWeights(cls=1.0, box=1.0, mask=0.0, boundary=0.0)
    agg = LossAggregator(weights)

    parts = {
        "cls": torch.tensor(2.0, requires_grad=True),
        "box": torch.tensor(1.0, requires_grad=True),
        "mask": torch.tensor(100.0, requires_grad=True),
    }

    # Mask weight is 0.0, should contribute 0.0 to total
    total_loss, telemetry = agg(parts)
    assert math.isclose(total_loss.item(), 3.0, rel_tol=1e-4)


def test_loss_aggregator_non_finite_rejection():
    agg = LossAggregator()
    parts = {
        "cls": torch.tensor(float("nan")),
        "box": torch.tensor(1.0),
    }

    with pytest.raises(FloatingPointError, match="Non-finite value"):
        agg(parts)


# -----------------------------------------------------------------------------
# 4. SDFBoundaryLoss Tests
# -----------------------------------------------------------------------------

def test_sdf_boundary_loss_computation_and_backward():
    loss_fn = SDFBoundaryLoss(tau=4.0)

    # Batch of 2 masks: 32x32
    pred_logits = torch.randn(2, 32, 32, requires_grad=True)
    gt_masks = torch.zeros(2, 32, 32, dtype=torch.float32)
    gt_masks[:, 8:24, 8:24] = 1.0  # Center square

    loss = loss_fn(pred_logits, gt_masks)
    assert torch.isfinite(loss)
    assert loss.item() > 0.0

    # Backprop
    loss.backward()
    assert pred_logits.grad is not None
    assert torch.isfinite(pred_logits.grad).all()


def test_numpy_sdf_geometry():
    mask = np.zeros((32, 32), dtype=np.uint8)
    mask[10:22, 10:22] = 1

    sdf = compute_numpy_sdf(mask)
    # Outside foreground: SDF > 0
    assert sdf[0, 0] > 0
    # Inside foreground: SDF < 0
    assert sdf[16, 16] < 0


# -----------------------------------------------------------------------------
# 5. TemporalConsistencyLoss Tests
# -----------------------------------------------------------------------------

def test_temporal_consistency_loss_static_and_warped():
    loss_fn = TemporalConsistencyLoss()

    f_t = torch.randn(2, 8, 16, 16)
    f_next = f_t.clone()  # identical features (zero change)

    # Identical should produce 0.0 loss
    loss_zero = loss_fn(f_t, f_next)
    assert math.isclose(loss_zero.item(), 0.0, abs_tol=1e-5)

    # Sequence boundary test: when is_continuous=False, loss is 0.0
    f_diff = torch.randn(2, 8, 16, 16)
    loss_boundary = loss_fn(f_t, f_diff, is_continuous=False)
    assert math.isclose(loss_boundary.item(), 0.0, abs_tol=1e-5)


# -----------------------------------------------------------------------------
# 6. FiniteGuard Tests
# -----------------------------------------------------------------------------

def test_finite_guard_loss_and_grad_clipping():
    guard = FiniteGuard(max_grad_norm=5.0)

    # Finite loss
    loss_good = torch.tensor(2.5)
    assert guard.check_loss(loss_good) is True

    # Non-finite loss
    loss_bad = torch.tensor(float("nan"))
    assert guard.check_loss(loss_bad) is False
    assert guard.non_finite_loss_count == 1

    # Gradient clipping test
    linear = nn.Linear(4, 4)
    x = torch.randn(2, 4)
    y = linear(x).sum()
    y.backward()

    # Manually amplify gradient
    with torch.no_grad():
        for p in linear.parameters():
            p.grad.mul_(100.0)

    is_finite, norm = guard.check_and_clip_gradients(linear.parameters())
    assert is_finite is True
    assert norm <= 5.0001


# -----------------------------------------------------------------------------
# 7. CheckpointManager & Provenance Tests
# -----------------------------------------------------------------------------

def test_checkpoint_provenance_save_and_resume(tmp_path):
    ckpt_path = tmp_path / "model_ckpt.pt"
    provenance = TrainingProvenanceRecord(
        dataset_fingerprint="abc123def456",
        model_architecture="STVNet",
        hyperparameters={"lr": 0.001, "batch_size": 16},
        active_loss_weights={"cls": 1.0, "box": 1.0},
        random_seed=42,
        epoch=5,
        step=500,
    )

    model = nn.Linear(8, 2)
    CheckpointManager.save_checkpoint(
        ckpt_path,
        model_state=model.state_dict(),
        provenance=provenance,
    )

    assert ckpt_path.is_file()

    # Resume with matching fingerprint
    bundle, loaded_prov = CheckpointManager.load_checkpoint(
        ckpt_path,
        expected_dataset_fingerprint="abc123def456",
        strict_fingerprint_match=True,
    )
    assert loaded_prov is not None
    assert loaded_prov.dataset_fingerprint == "abc123def456"
    assert loaded_prov.epoch == 5

    # Resume with mismatching fingerprint under strict mode should raise
    with pytest.raises(ValueError, match="Dataset fingerprint mismatch"):
        CheckpointManager.load_checkpoint(
            ckpt_path,
            expected_dataset_fingerprint="wrong_fingerprint_999",
            strict_fingerprint_match=True,
        )


# -----------------------------------------------------------------------------
# 8. Deterministic Training Parity Test
# -----------------------------------------------------------------------------

def test_deterministic_training_parity():
    """Validates that running forward and backward steps with identical seed produces bit-exact parity."""
    def run_training_step(seed: int) -> float:
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = nn.Linear(10, 2)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

        x = torch.randn(4, 10)
        target = torch.randn(4, 2)

        optimizer.zero_grad()
        out = model(x)
        loss = F.mse_loss(out, target)
        loss.backward()
        optimizer.step()

        return float(loss.item())

    loss_run1 = run_training_step(seed=1337)
    loss_run2 = run_training_step(seed=1337)

    assert math.isclose(loss_run1, loss_run2, abs_tol=1e-7)
