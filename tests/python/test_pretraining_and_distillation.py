"""SpaceTeknopoliVision - Self-Supervised Pretraining & Distillation Unit Tests (Phase Y6).

Tests PatchTargetBuilder, MaskedImageModel, CenteringSharpening, TeacherStudentEMA,
MultiCropSampler, RepresentationLosses, BackboneFeatureProtocol, and LinearProbeEvaluator.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn

from spaceteknopolivision.evaluation.linear_probe import LinearProbeEvaluator
from spaceteknopolivision.evaluation.transfer_matrix import TransferBenchmarkMatrix
from spaceteknopolivision.models.feature_specs import (
    BackboneFeatureProtocol,
    FeatureMapSpec,
    IncompatibleBackboneError,
)
from stv_net.pretraining.centering_sharpening import CenteringSharpening
from stv_net.pretraining.masked_image_model import MaskedImageModel
from stv_net.pretraining.multi_crop_sampler import MultiCropSampler
from stv_net.pretraining.patch_target_builder import PatchTargetBuilder
from stv_net.pretraining.representation_loss import (
    CompositeSelfSupervisedLoss,
    FeatureDistillationLoss,
    KnowledgeDistillationLoss,
)
from stv_net.pretraining.teacher_student import TeacherStudentEMA


class TestPatchTargetBuilder:
    """Verifies patch extraction, masking ratios, and reconstruction round-trips."""

    def test_patchify_and_unpatchify(self):
        builder = PatchTargetBuilder(patch_size=8, in_channels=3)
        images = torch.randn(2, 3, 32, 32)

        patches = builder.patchify(images)
        # 32/8 = 4 -> 4*4 = 16 patches. Patch dim = 8*8*3 = 192.
        assert patches.shape == (2, 16, 192)

        recovered = builder.unpatchify(patches, (32, 32))
        assert recovered.shape == (2, 3, 32, 32)
        torch.testing.assert_close(recovered, images)

    def test_mask_generation_ratio(self):
        builder = PatchTargetBuilder(patch_size=8, mask_ratio=0.75)
        mask, vis_idx, mask_idx = builder.generate_mask(batch_size=4, num_patches=16, device=torch.device("cpu"))

        assert mask.shape == (4, 16)
        # 75% of 16 is 12 masked patches, 4 visible patches
        assert mask_idx.shape == (4, 12)
        assert vis_idx.shape == (4, 4)
        assert mask.sum(dim=1).unique().item() == 12

    def test_build_targets_normalization(self):
        builder = PatchTargetBuilder(patch_size=4, in_channels=1, mask_ratio=0.5, normalize_targets=True)
        images = torch.rand(1, 1, 16, 16) * 10.0 + 5.0

        targets_dict = builder.build_targets(images)
        targets = targets_dict["targets"]
        # Per-patch normalized targets should have near-zero mean and unit variance
        assert abs(targets.mean().item()) < 0.2
        assert abs(targets.var().item() - 1.0) < 0.2


class TestMaskedImageModel:
    """Tests masked autoencoder forward pass and autograd backpropagation."""

    def test_forward_and_loss(self):
        model = MaskedImageModel(
            image_size=(32, 32),
            patch_size=8,
            in_channels=3,
            embed_dim=32,
            decoder_dim=16,
            mask_ratio=0.5,
        )
        images = torch.randn(2, 3, 32, 32, requires_grad=True)
        out = model(images)

        assert "loss" in out
        loss = out["loss"]
        assert loss.ndim == 0
        assert loss.item() > 0.0

        # Backward autograd check
        loss.backward()
        assert images.grad is not None


class TestCenteringSharpening:
    """Tests collapse prevention and temperature sharpening."""

    def test_center_update_and_loss(self):
        cs = CenteringSharpening(output_dim=10, teacher_temp=0.05, student_temp=0.1, center_momentum=0.9)
        cs.train()

        student_logits = torch.randn(4, 10, requires_grad=True)
        teacher_logits = torch.randn(4, 10)

        loss = cs(student_logits, teacher_logits, update_center=True)
        assert loss.item() > 0.0
        assert cs.center.abs().sum().item() > 0.0

        loss.backward()
        assert student_logits.grad is not None


class TestTeacherStudentEMA:
    """Tests momentum parameter updating and teacher freeze guarantees."""

    def test_teacher_freeze_and_momentum_step(self):
        student = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 8))
        ts_framework = TeacherStudentEMA(student, base_momentum=0.9, final_momentum=0.99)

        # Confirm teacher parameters have requires_grad == False
        for p in ts_framework.teacher.parameters():
            assert p.requires_grad is False

        # Alter student parameter manually
        with torch.no_grad():
            for p in ts_framework.student.parameters():
                p.add_(1.0)

        # Initial teacher parameter does not equal student
        p_s = next(ts_framework.student.parameters())
        p_t = next(ts_framework.teacher.parameters())
        assert not torch.equal(p_s, p_t)

        # Update teacher
        m = ts_framework.update_teacher(current_step=0, total_steps=100)
        assert 0.9 <= m <= 0.99


class TestMultiCropSampler:
    """Tests generation of global and local visual crops."""

    def test_multi_crop_output_shapes(self):
        sampler = MultiCropSampler(
            global_crop_size=(32, 32),
            local_crop_size=(16, 16),
            num_local_crops=3,
        )
        images = torch.randn(2, 3, 48, 48)
        crops = sampler(images)

        assert len(crops["global_crops"]) == 2
        for g in crops["global_crops"]:
            assert g.shape == (2, 3, 32, 32)

        assert len(crops["local_crops"]) == 3
        for loc in crops["local_crops"]:
            assert loc.shape == (2, 3, 16, 16)


class TestRepresentationLosses:
    """Tests KnowledgeDistillationLoss, FeatureDistillationLoss, and CompositeSelfSupervisedLoss."""

    def test_kd_loss(self):
        kd = KnowledgeDistillationLoss(temperature=2.0)
        logits_s = torch.randn(4, 5, requires_grad=True)
        logits_t = logits_s.clone().detach()

        # Identical logits -> near-zero KL divergence
        loss_zero = kd(logits_s, logits_t)
        assert abs(loss_zero.item()) < 1e-4

        # Perturbed teacher logits -> strictly positive loss
        logits_t_diff = torch.randn(4, 5)
        loss_pos = kd(logits_s, logits_t_diff)
        assert loss_pos.item() > 0.0

    def test_feature_distillation_adapter(self):
        # Student dim 16, teacher dim 32 -> adapter layer projects 16 -> 32
        feat_distill = FeatureDistillationLoss(student_dim=16, teacher_dim=32, loss_type="mse")
        feat_s = torch.randn(4, 16)
        feat_t = torch.randn(4, 32)

        loss = feat_distill(feat_s, feat_t)
        assert loss.item() > 0.0

    def test_composite_loss_aggregation(self):
        comp = CompositeSelfSupervisedLoss(weight_reconstruction=1.0, weight_kd=2.0, weight_feature=0.5)
        l_rec = torch.tensor(1.0)
        l_kd = torch.tensor(2.0)
        l_feat = torch.tensor(4.0)

        out = comp(reconstruction_loss=l_rec, kd_loss=l_kd, feature_loss=l_feat)
        # Expected: 1.0*1.0 + 2.0*2.0 + 0.5*4.0 = 1 + 4 + 2 = 7.0
        assert abs(out["total_loss"].item() - 7.0) < 1e-5


class TestBackboneFeatureProtocol:
    """Tests architectural contract validation and mismatch detection."""

    def test_protocol_success(self):
        specs = [
            FeatureMapSpec(stage_name="p3", stride=8, channels=64),
            FeatureMapSpec(stage_name="p4", stride=16, channels=128),
        ]
        proto = BackboneFeatureProtocol(specs)

        features = {
            "p3": torch.zeros(1, 64, 8, 8),
            "p4": torch.zeros(1, 128, 4, 4),
        }
        assert proto.validate_features(features, input_hw=(64, 64)) is True

    def test_protocol_channel_mismatch_raises(self):
        specs = [FeatureMapSpec(stage_name="p3", stride=8, channels=64)]
        proto = BackboneFeatureProtocol(specs)

        # Channel 32 instead of expected 64
        features = {"p3": torch.zeros(1, 32, 8, 8)}
        with pytest.raises(IncompatibleBackboneError, match="channel mismatch"):
            proto.validate_features(features)


class TestLinearProbeAndTransferMatrix:
    """Tests frozen backbone linear probe and transfer report generation."""

    def test_linear_probe_frozen_backbone(self):
        backbone = nn.Sequential(nn.Linear(10, 16), nn.ReLU())
        evaluator = LinearProbeEvaluator(backbone, feature_dim=16, num_classes=3, lr=0.05)

        train_feat = torch.randn(20, 16)
        train_lbl = torch.randint(0, 3, (20,))
        val_feat = torch.randn(10, 16)
        val_lbl = torch.randint(0, 3, (10,))

        results = evaluator.fit_and_evaluate(train_feat, train_lbl, val_feat, val_lbl, epochs=3)
        assert "val_accuracy" in results
        assert results["is_backbone_frozen"] is True
        assert results["zero_leakage_verified"] is True

    def test_transfer_matrix_reporting(self):
        matrix = TransferBenchmarkMatrix()
        matrix.add_result("frozen_linear_probe", top1_accuracy=0.74, mAP=0.68, training_compute_cost="0.05 GPU-h", label_fraction=1.0)
        matrix.add_result("few_shot_10pct", top1_accuracy=0.71, mAP=0.64, training_compute_cost="0.10 GPU-h", label_fraction=0.1)
        matrix.add_result("full_fine_tune", top1_accuracy=0.82, mAP=0.79, training_compute_cost="1.20 GPU-h", label_fraction=1.0)

        report = matrix.generate_report()
        assert report["protocols_count"] == 3
        assert report["all_leakage_free"] is True
        assert report["results"]["full_fine_tune"]["top1_accuracy"] == 0.82
