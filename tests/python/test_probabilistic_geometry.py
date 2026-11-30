# tests/python/test_probabilistic_geometry.py
"""
SpaceTeknopoliVision (STV) - Verification Suite for Probabilistic Geometry,
Optimal Transport (NWD), Sym_2^+ Riemannian Manifold, and Dirichlet Evidential Uncertainty.
"""

import math
import torch
import pytest

from stv_net.training.gaussian_wasserstein import ProbabilisticBoxLoss
from stv_net.training.evidential_dirichlet import EvidentialDirichletLoss
from stv_net.training.matcher import HungarianMatcher
from stv_net.training.losses import STVUnifiedLoss


class TestProbabilisticGeometry:

    def test_nwd_zero_intersection_gradient(self):
        """
        Quality Gate: Prove that when IoU == 0 (disjoint small targets),
        Normalized Wasserstein Distance (NWD) produces smooth non-zero gradients.
        """
        loss_fn = ProbabilisticBoxLoss(tau_scale=0.05)

        # Disjoint tiny boxes with zero overlap (IoU = 0)
        pred_box = torch.tensor([[0.1, 0.1, 0.02, 0.02]], requires_grad=True)
        gt_box = torch.tensor([[0.8, 0.8, 0.02, 0.02]])

        loss_nwd, nwd_score = loss_fn.compute_nwd_loss(pred_box, gt_box)

        assert 0.0 < nwd_score.item() < 1.0
        assert loss_nwd.item() > 0.0

        loss_nwd.backward()

        assert pred_box.grad is not None
        grad_norm = pred_box.grad.norm().item()
        assert grad_norm > 0.0, "NWD gradient must be strictly positive at IoU == 0"
        assert not torch.isnan(pred_box.grad).any()
        assert not torch.isinf(pred_box.grad).any()

    def test_sym2_log_map_isometry_and_angular_periodicity(self):
        """
        Quality Gate: Prove Theorem 2 (Angle periodicity on Sym_2^+):
        theta = -pi/2 and theta = +pi/2 are mathematically identical in Sym_2^+.
        """
        loss_fn = ProbabilisticBoxLoss(tau_scale=0.05)

        boxes = torch.tensor([[0.5, 0.5, 0.4, 0.1]])
        angle_neg = torch.tensor([-math.pi * 0.5])
        angle_pos = torch.tensor([math.pi * 0.5])

        # Riemannian distance between theta=-pi/2 and theta=+pi/2
        spd_loss = loss_fn.compute_spd_riemannian_loss(
            pred_boxes=boxes,
            gt_boxes=boxes,
            pred_angles=angle_neg,
            gt_angles=angle_pos
        )
        assert spd_loss.item() < 1e-4, f"Angle -pi/2 and +pi/2 must yield near-zero loss, got {spd_loss.item()}"

        # Isotropic square box (w == h): off-diagonal elements in log(Sigma) must be 0
        _, cov_square = loss_fn.box_to_2d_gaussian(torch.tensor([[0.5, 0.5, 0.2, 0.2]]))
        log_cov = loss_fn.sym2_matrix_log(cov_square)
        assert abs(log_cov[0, 0, 1].item()) < 1e-5
        assert abs(log_cov[0, 1, 0].item()) < 1e-5

    def test_scale_invariant_kld_divergence(self):
        """
        Quality Gate: Jeffreys divergence normalizes center error by box dimensions,
        yielding equal penalty for equivalent relative displacements.
        """
        loss_fn = ProbabilisticBoxLoss()

        # Small box with 20% center shift
        small_pred = torch.tensor([[0.52, 0.50, 0.10, 0.10]])
        small_gt   = torch.tensor([[0.50, 0.50, 0.10, 0.10]])
        kld_small = loss_fn.compute_scale_invariant_kld_loss(small_pred, small_gt)

        # Large box with proportional 20% center shift
        large_pred = torch.tensor([[0.58, 0.50, 0.40, 0.40]])
        large_gt   = torch.tensor([[0.50, 0.50, 0.40, 0.40]])
        kld_large = loss_fn.compute_scale_invariant_kld_loss(large_pred, large_gt)

        # Relative difference should be negligible due to scale invariance
        rel_diff = abs(kld_small.item() - kld_large.item()) / max(kld_small.item(), 1e-6)
        assert rel_diff < 0.05, f"KLD must be scale-invariant, got rel_diff={rel_diff}"

    def test_dirichlet_evidence_and_belief_conservation(self):
        """
        Quality Gate: Subjective Logic Probability Conservation Axiom:
        sum_{k=1}^K b_k + u == 1.0 for any arbitrary logit vector.
        """
        K = 10
        logits = torch.randn(4, 50, K)
        evidence, alpha, uncertainty = EvidentialDirichletLoss.logits_to_dirichlet(logits)

        S = torch.sum(alpha, dim=-1, keepdim=True)
        belief = evidence / S

        sum_belief_plus_u = torch.sum(belief, dim=-1, keepdim=True) + uncertainty
        ones = torch.ones_like(sum_belief_plus_u)

        assert torch.allclose(sum_belief_plus_u, ones, atol=1e-5), "Belief + Uncertainty must equal 1.0"

    def test_dirichlet_ood_and_negative_background_rejection(self):
        """
        Quality Gate: For Out-of-Distribution or negative samples, evidence -> 0 and u -> 1.0.
        """
        edl_loss_fn = EvidentialDirichletLoss(num_classes=5)

        # Strong negative logits (empty background)
        neg_logits = torch.full((2, 10, 5), -15.0)
        target_scores = torch.zeros((2, 10, 5))

        loss, stats = edl_loss_fn(neg_logits, target_scores, current_epoch=0)

        assert stats["edl/uncertainty_neg"] > 0.85, f"Negative sample uncertainty should approach 1.0, got {stats['edl/uncertainty_neg']}"
        assert not torch.isnan(loss)

    def test_hungarian_matcher_with_nwd(self):
        """
        Quality Gate: Verify HungarianMatcher incorporates NWD cost matrix without regressions.
        """
        matcher = HungarianMatcher(cost_class=2.0, cost_bbox=5.0, cost_giou=2.0, cost_nwd=2.0)

        pred_logits = torch.randn(2, 20, 4)
        pred_boxes = torch.rand(2, 20, 4)

        targets = [
            {
                "labels": torch.tensor([0, 2], dtype=torch.int64),
                "boxes": torch.tensor([[0.2, 0.2, 0.1, 0.1], [0.8, 0.8, 0.05, 0.05]])
            },
            {
                "labels": torch.tensor([1], dtype=torch.int64),
                "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.2]])
            }
        ]

        indices = matcher(pred_logits, pred_boxes, targets)
        assert len(indices) == 2
        assert len(indices[0][0]) == 2
        assert len(indices[1][0]) == 1

    def test_end_to_end_unified_loss_with_probabilistic_and_edl(self):
        """
        Quality Gate: Verify STVUnifiedLoss calculates total loss with NWD and EDL,
        guaranteeing backward pass validity without NaNs or Infs.
        """
        criterion = STVUnifiedLoss(
            num_classes=4,
            use_probabilistic_box=True,
            lambda_nwd=0.5,
            lambda_edl=0.05,
            enable_segmentation=False
        )

        pred_logits = torch.randn(2, 30, 4, requires_grad=True)
        pred_boxes = torch.rand(2, 30, 4, requires_grad=True)

        outputs = {
            "pred_obj_logits": pred_logits,
            "pred_obj_boxes": pred_boxes
        }

        targets = [
            {
                "labels": torch.tensor([1, 3], dtype=torch.int64),
                "boxes": torch.tensor([[0.3, 0.3, 0.15, 0.15], [0.7, 0.6, 0.2, 0.1]])
            },
            {
                "labels": torch.tensor([], dtype=torch.int64),
                "boxes": torch.zeros((0, 4))
            }
        ]

        loss_dict = criterion(outputs, targets)

        assert "loss_total" in loss_dict
        assert "loss_nwd" in loss_dict
        assert "loss_edl" in loss_dict
        assert loss_dict["loss_nwd"].item() >= 0.0
        assert loss_dict["loss_edl"].item() >= 0.0

        loss_dict["loss_total"].backward()

        assert pred_logits.grad is not None
        assert pred_boxes.grad is not None
        assert not torch.isnan(pred_logits.grad).any()
        assert not torch.isnan(pred_boxes.grad).any()
