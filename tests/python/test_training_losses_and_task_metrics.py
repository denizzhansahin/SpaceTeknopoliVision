"""SpaceTeknopoliVision - FAZ 8 Comprehensive Verification Suite.

Conforms to: Planlama/STV_MASTER_ENGINEERING_PLAN_2026.md (FAZ 8 / Sections 8.1-8.10, 11.7, 12.1-12.3)
Verifies:
1. Loss registry schema validation, registration, and parameter bounds.
2. Baseline classification losses (CE, BCE, Focal, VFL).
3. Bounding box IoU-family losses (IoU, GIoU, DIoU, CIoU, SIoU, SmoothL1, NWD).
4. Segmentation & Boundary losses (Dice, Laplacian boundary, SDF).
5. Keypoint OKS & Monocular Depth SiLog losses.
6. Finite-difference numerical gradient verification (< 1e-2 rel err).
7. Multi-task loss aggregator dynamic weights, finite guards, and per-task gradient norms.
8. Deterministic seed controller and bit-identical RNG reproducibility.
9. Atomic checkpoint save/resume parity verification (< 1e-6 diff).
10. Loss ablation matrix, per-task metric audit, calibration report, and experiment manifest generation.
"""

import json
import math
from pathlib import Path
import pytest
import torch
import torch.nn as nn
import numpy as np

from spaceteknopolivision.training.loss_registry import (
    LossCategory,
    LossRegistry,
    LossValidationError,
)
from spaceteknopolivision.training.losses import (
    BinaryCrossEntropyLoss,
    BoxIoULoss,
    CIoULoss,
    CrossEntropyLoss,
    DepthSiLogLoss,
    DIoULoss,
    DiceLoss,
    FocalLoss,
    GIoULoss,
    KeypointOKSLoss,
    LaplacianBoundaryLoss,
    NormalizedWassersteinLoss,
    SIoULoss,
    SmoothL1Loss,
    VarifocalLoss,
    SDFBoundaryLoss,
)
from spaceteknopolivision.training.gradient_check import (
    check_loss_gradient_finite_difference,
    run_gradient_verification_suite,
)
from spaceteknopolivision.training.loss_aggregator import (
    LossAggregator,
    LossWeights,
)
from spaceteknopolivision.training.seed import (
    DeterministicSeedController,
)
from spaceteknopolivision.training.resume_verifier import (
    CheckpointResumeVerifier,
)
from spaceteknopolivision.training.ablation import (
    LossAblationSuite,
)
from spaceteknopolivision.evaluation.task_metric_audit import (
    TaskMetricAuditor,
)
from spaceteknopolivision.evaluation.calibration import (
    generate_calibration_report,
)
from spaceteknopolivision.training.experiment_manifest import (
    ExperimentManifest,
)


def test_loss_registry_schema_and_parameter_validation():
    """Validates loss registry registration, parameter constraints, and schema export."""
    losses = LossRegistry.list_losses()
    assert "cross_entropy" in losses
    assert "binary_cross_entropy" in losses
    assert "focal" in losses
    assert "varifocal" in losses
    assert "iou" in losses
    assert "siou" in losses
    assert "dice" in losses
    assert "laplacian_boundary" in losses
    assert "oks_keypoint" in losses
    assert "depth_silog" in losses
    assert "nwd_wasserstein" in losses
    assert "sdf" in losses

    # Parameter range validation: negative alpha must raise LossValidationError
    with pytest.raises(LossValidationError):
        LossRegistry.build("focal", alpha=-0.5)

    # Invalid reduction mode must raise LossValidationError
    with pytest.raises(LossValidationError):
        LossRegistry.build("cross_entropy", reduction="invalid_mode")

    # Valid build with custom parameters
    ce_module = LossRegistry.build("cross_entropy", label_smoothing=0.1)
    assert isinstance(ce_module, CrossEntropyLoss)
    assert ce_module.label_smoothing == 0.1

    # Export schema artifact
    schema_path = LossRegistry.export_schema("artifacts/verification/loss_registry_schema.json")
    assert Path(schema_path).is_file()

    with open(schema_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["total_losses"] >= 12
    assert "classification" in data["categories"]


def test_baseline_classification_losses():
    """Validates Categorical CE, Binary CE, Focal, and Varifocal loss calculations."""
    logits = torch.tensor([[2.0, 1.0, 0.1], [0.5, 3.0, 0.2]], requires_grad=True)
    targets = torch.tensor([0, 1], dtype=torch.int64)

    # 1. Categorical CE
    ce = CrossEntropyLoss(label_smoothing=0.05)
    loss_ce = ce(logits, targets)
    assert loss_ce.item() > 0.0
    loss_ce.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()

    # 2. Binary CE with logits
    bce = BinaryCrossEntropyLoss(clamp_min=-25.0, clamp_max=25.0)
    b_logits = torch.tensor([[-2.0], [3.0]], requires_grad=True)
    b_targets = torch.tensor([[0.0], [1.0]])
    loss_bce = bce(b_logits, b_targets)
    assert loss_bce.item() < 0.25  # High confidence correct predictions

    # 3. Focal Loss
    focal = FocalLoss(alpha=0.25, gamma=2.0)
    loss_focal = focal(b_logits, b_targets)
    assert loss_focal.item() > 0.0

    # 4. Varifocal Loss (VFL)
    vfl = VarifocalLoss(alpha=0.75, gamma=2.0)
    v_logits = torch.tensor([[1.5], [-2.0]], requires_grad=True)
    v_targets = torch.tensor([[0.85], [0.0]])  # Positive soft IoU and negative
    loss_vfl = vfl(v_logits, v_targets)
    assert loss_vfl.item() > 0.0


def test_box_iou_family_losses():
    """Validates BoxIoU, GIoU, DIoU, CIoU, SIoU, SmoothL1, and NWD."""
    # Identical boxes must yield 0.0 loss for IoU families
    exact_p = torch.tensor([[0.5, 0.5, 0.2, 0.2]])
    exact_g = torch.tensor([[0.5, 0.5, 0.2, 0.2]])

    assert math.isclose(BoxIoULoss()(exact_p, exact_g).item(), 0.0, abs_tol=1e-5)
    assert math.isclose(GIoULoss()(exact_p, exact_g).item(), 0.0, abs_tol=1e-5)
    assert math.isclose(DIoULoss()(exact_p, exact_g).item(), 0.0, abs_tol=1e-5)
    assert math.isclose(CIoULoss()(exact_p, exact_g).item(), 0.0, abs_tol=1e-5)
    assert math.isclose(SIoULoss()(exact_p, exact_g).item(), 0.0, abs_tol=1e-5)
    assert math.isclose(NormalizedWassersteinLoss()(exact_p, exact_g).item(), 0.0, abs_tol=1e-5)

    # Displaced boxes
    disp_p = torch.tensor([[0.4, 0.4, 0.2, 0.2]], requires_grad=True)
    disp_g = torch.tensor([[0.6, 0.6, 0.2, 0.2]])

    l_siou = SIoULoss()(disp_p, disp_g)
    assert l_siou.item() > 0.0
    l_siou.backward()
    assert disp_p.grad is not None and torch.isfinite(disp_p.grad).all()

    # Smooth L1
    sl1 = SmoothL1Loss(beta=0.5)
    diff_val = sl1(torch.tensor([0.2]), torch.tensor([0.0]))
    assert diff_val.item() > 0.0


def test_segmentation_and_boundary_losses():
    """Validates Dice, Laplacian boundary, and SDF losses."""
    pred_mask = torch.tensor([[[[10.0, -10.0], [-10.0, 10.0]]]], requires_grad=True)
    gt_mask = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]]])

    # 1. Dice Loss
    dice = DiceLoss(smooth=1.0)
    l_dice = dice(pred_mask, gt_mask)
    assert l_dice.item() < 0.05  # Near perfect match
    l_dice.backward()
    assert pred_mask.grad is not None

    # 2. Laplacian Boundary Loss
    lap = LaplacianBoundaryLoss()
    img_pred = torch.randn(2, 1, 16, 16, requires_grad=True)
    img_gt = (torch.rand(2, 1, 16, 16) > 0.5).float()
    l_lap = lap(img_pred, img_gt)
    assert l_lap.item() > 0.0

    # 3. SDF Boundary Loss
    sdf = SDFBoundaryLoss(tau=4.0)
    l_sdf = sdf(img_pred, img_gt)
    assert l_sdf.item() > 0.0


def test_keypoint_oks_and_depth_silog_losses():
    """Validates Object Keypoint Similarity loss and Scale-Invariant Logarithmic depth loss."""
    # 1. Keypoint OKS
    pred_kpts = torch.tensor([[[10.0, 10.0], [20.0, 20.0]]], requires_grad=True)
    gt_kpts = torch.tensor([[[10.0, 10.0], [20.0, 20.0]]])
    scales = torch.tensor([[50.0]])

    oks_loss = KeypointOKSLoss()
    l_perfect = oks_loss(pred_kpts, gt_kpts, scales=scales)
    assert math.isclose(l_perfect.item(), 0.0, abs_tol=1e-5)

    # Displaced keypoint
    pred_disp = torch.tensor([[[15.0, 15.0], [25.0, 25.0]]], requires_grad=True)
    l_disp = oks_loss(pred_disp, gt_kpts, scales=scales)
    assert l_disp.item() > 0.0
    l_disp.backward()
    assert pred_disp.grad is not None and torch.isfinite(pred_disp.grad).all()

    # 2. Scale-Invariant Log Depth (SiLog)
    silog = DepthSiLogLoss(lambda_scale=0.85, alpha=1.0)
    p_depth = torch.tensor([[[[2.0, 4.0], [6.0, 8.0]]]], requires_grad=True)
    g_depth = torch.tensor([[[[2.0, 4.0], [6.0, 8.0]]]])
    l_silog_zero = silog(p_depth, g_depth)
    assert math.isclose(l_silog_zero.item(), 0.0, abs_tol=1e-5)

    # Scale invariance: scaling prediction by constant factor has minimal effect on variance
    p_scaled = p_depth * 2.0
    g_scaled = g_depth * 2.0
    l_silog_scaled = silog(p_scaled, g_scaled)
    assert math.isclose(l_silog_scaled.item(), 0.0, abs_tol=1e-5)


def test_finite_difference_numerical_gradient_verification():
    """Executes finite-difference numerical gradient verification across differentiable loss functions."""
    artifact_path = run_gradient_verification_suite("artifacts/verification/gradient_verification.json")
    assert Path(artifact_path).is_file()

    with open(artifact_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert data["status"] == "PASS"
    assert data["passed_count"] == data["total_losses_verified"]
    assert data["total_losses_verified"] >= 6


def test_multi_task_loss_aggregator_dynamic_and_grad_norms():
    """Validates dynamic multi-task loss weighting, zero-weight pruning, finite guards, and grad norm telemetry."""
    weights = LossWeights()
    weights.cls = 1.0
    weights.box = 2.0
    weights.set("keypoint", 0.5)
    weights.set("depth", 0.0)  # Pruned

    aggregator = LossAggregator(weights=weights, required_keys=["cls", "box"])

    p_model = nn.Linear(8, 2)
    x = torch.randn(4, 8)
    logits = p_model(x)

    parts = {
        "cls": (logits ** 2).mean(),
        "box": torch.tensor(1.5, requires_grad=True),
        "keypoint": torch.tensor(0.8, requires_grad=True),
        "depth": torch.tensor(3.0, requires_grad=True),
    }

    total_loss, telemetry = aggregator(parts)
    # Expected total: 1.0 * cls + 2.0 * 1.5 + 0.5 * 0.8 + 0.0 * 3.0 = cls + 3.0 + 0.4 = cls + 3.4
    expected_scalar = parts["cls"].item() + 3.4
    assert math.isclose(total_loss.item(), expected_scalar, abs_tol=1e-4)
    assert telemetry["loss/cls"] > 0.0
    assert telemetry["loss/depth"] == 3.0  # Telemetry still logs detached value

    # Non-finite guard: NaN in active term must raise FloatingPointError
    bad_parts = {
        "cls": torch.tensor(float("nan")),
        "box": torch.tensor(1.0),
    }
    with pytest.raises(FloatingPointError):
        aggregator(bad_parts)

    # Per-task gradient norm telemetry
    parts_differentiable = {
        "cls": (logits ** 2).mean(),
        "box": (logits.abs()).mean(),
    }
    grad_norms = aggregator.compute_task_gradient_norms(list(p_model.parameters()), parts_differentiable)
    assert "grad_norm/cls" in grad_norms
    assert "grad_norm/box" in grad_norms
    assert grad_norms["grad_norm/cls"] >= 0.0


def test_deterministic_seed_controller_reproducibility():
    """Validates deterministic seed controller and exact RNG state capture and restore."""
    DeterministicSeedController.seed_everything(42)

    # Capture initial RNG state
    snapshot = DeterministicSeedController.capture_rng_state()

    # Generate sequence A
    t_a1 = torch.randn(10)
    np_a1 = np.random.rand(10)

    # Restore state and generate sequence B
    DeterministicSeedController.restore_rng_state(snapshot)
    t_b1 = torch.randn(10)
    np_b1 = np.random.rand(10)

    assert torch.equal(t_a1, t_b1)
    assert np.array_equal(np_a1, np_b1)


def test_checkpoint_resume_parity(tmp_path):
    """Validates bit-accurate forward loss and gradient parity upon reloading atomic checkpoint."""
    report = CheckpointResumeVerifier.verify_parity(
        checkpoint_dir=str(tmp_path),
        output_artifact_path="artifacts/verification/checkpoint_resume_parity.json",
    )
    assert report["status"] == "PASS"
    assert report["parity_verified"] is True
    assert report["loss_absolute_difference"] < 1e-6
    assert report["max_weight_difference"] < 1e-6
    assert Path("artifacts/verification/checkpoint_resume_parity.json").is_file()


def test_ablation_matrix_and_task_metric_audit_and_manifest():
    """Validates loss ablation matrix, per-task metric audit, calibration export, and experiment manifest."""
    # 1. Loss Ablation Matrix
    ablation_report = LossAblationSuite.run_ablation_matrix("artifacts/verification/loss_ablation_matrix.json")
    assert ablation_report["total_experiments"] >= 4
    assert Path("artifacts/verification/loss_ablation_matrix.json").is_file()

    # 2. Per-Task Metric Implementation Audit
    audit_report = TaskMetricAuditor.audit_all("artifacts/verification/task_metric_audit.json")
    assert audit_report["status"] == "PASS"
    assert audit_report["total_tasks_audited"] == 7
    assert Path("artifacts/verification/task_metric_audit.json").is_file()

    # 3. Calibration Export
    confs = [0.95, 0.85, 0.70, 0.60, 0.55, 0.40]
    accs = [1, 1, 1, 0, 1, 0]
    cal_rep = generate_calibration_report(confs, accs, num_bins=5)
    cal_path = cal_rep.export_artifact("artifacts/verification/calibration_report.json")
    assert Path(cal_path).is_file()

    # 4. Experiment Manifest
    manifest = ExperimentManifest(
        experiment_id="exp_faz8_baseline_001",
        experiment_name="FAZ 8 Loss & Metric Verification",
        seed=42,
        dataset_fingerprint="sha256_mock_dataset_fingerprint",
        loss_configuration={
            "cls": "varifocal",
            "box": "siou",
            "mask": "dice",
        },
        metrics={
            "map_50": 0.885,
            "miou": 0.762,
            "ece": cal_rep.ece,
        },
    )
    man_path = manifest.export_artifact("artifacts/verification/experiment_manifest.json")
    assert Path(man_path).is_file()

    with open(man_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["experiment_id"] == "exp_faz8_baseline_001"
    assert "device_info" in data
