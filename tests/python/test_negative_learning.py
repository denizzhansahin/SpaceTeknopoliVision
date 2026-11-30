"""
SpaceTeknopoliVision - Negative Sample Learning, Zero-Target Manifold & Hard-Negative Miner Unit Tests.
"""

import os
import tempfile
import numpy as np
import torch
import pytest

from stv_net.data.negative_miner import HardNegativeVideoMiner
from stv_net.data.dataset import STVZeroTargetDataset, stv_collate_fn
from stv_net.losses.stv_loss import NegativeAwareSTVLoss
from stv_net.dataset.dual_dataset import STVDualDataset


def test_shannon_entropy_calculation():
    """Validates Shannon entropy against zero-information and high-information images."""
    # 1. Pure black uniform image (H -> 0.0)
    black_img = np.zeros((100, 100), dtype=np.uint8)
    entropy_black = HardNegativeVideoMiner.compute_shannon_entropy(black_img)
    assert entropy_black == 0.0

    # 2. Pure white uniform image (H -> 0.0)
    white_img = np.full((100, 100), 255, dtype=np.uint8)
    entropy_white = HardNegativeVideoMiner.compute_shannon_entropy(white_img)
    assert entropy_white == 0.0

    # 3. High-entropy random noise image (H should be close to 8 bits for 256 uniform bins)
    rng = np.random.RandomState(42)
    noise_img = rng.randint(0, 256, (200, 200), dtype=np.uint8)
    entropy_noise = HardNegativeVideoMiner.compute_shannon_entropy(noise_img)
    assert entropy_noise > 7.5


def test_laplacian_variance_texture():
    """Validates discrete 2D Laplacian sharpness variance."""
    # 1. Flat image (no edge / zero variance)
    flat_img = np.full((64, 64), 128, dtype=np.uint8)
    var_flat = HardNegativeVideoMiner.compute_laplacian_variance(flat_img)
    assert var_flat == 0.0

    # 2. Checkerboard / crisp textured image (high Laplacian variance)
    grid = np.indices((64, 64)).sum(axis=0) % 2
    texture_img = (grid * 255).astype(np.uint8)
    var_texture = HardNegativeVideoMiner.compute_laplacian_variance(texture_img)
    assert var_texture > 1000.0


def test_average_hash_deduplication():
    """Validates pHash Hamming distance duplicate avoidance."""
    miner = HardNegativeVideoMiner(
        hash_threshold=6,
        min_laplacian_var=40.0,
        min_shannon_entropy=3.5
    )

    rng = np.random.RandomState(123)
    frame1 = rng.randint(0, 256, (120, 120), dtype=np.uint8)

    # Frame 1: Valid texture and entropy
    valid1, reason1 = miner.is_frame_valid_and_unique(frame1)
    assert valid1 is True
    assert reason1 == "Accepted"

    # Frame 2: Identical frame -> must be rejected as duplicate
    valid2, reason2 = miner.is_frame_valid_and_unique(frame1)
    assert valid2 is False
    assert "Duplicate Frame" in reason2

    # Frame 3: Blank black frame -> must be rejected as low entropy
    black_frame = np.zeros((120, 120), dtype=np.uint8)
    valid3, reason3 = miner.is_frame_valid_and_unique(black_frame)
    assert valid3 is False
    assert "Low Entropy" in reason3


def test_zero_target_dataset_and_collate():
    """Validates STVZeroTargetDataset and stv_collate_fn with positive and 0-byte negative files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        img_dir = os.path.join(tmpdir, "images")
        lbl_dir = os.path.join(tmpdir, "labels")
        os.makedirs(img_dir)
        os.makedirs(lbl_dir)

        # 1. Create a positive sample (image + label with 2 objects)
        from PIL import Image
        img_pos = Image.new("RGB", (640, 640), (200, 100, 50))
        img_pos.save(os.path.join(img_dir, "sample_pos.jpg"))
        with open(os.path.join(lbl_dir, "sample_pos.txt"), "w") as f:
            f.write("0 0.5 0.5 0.2 0.2\n")
            f.write("1 0.3 0.3 0.1 0.1\n")

        # 2. Create a negative sample (image + 0-byte label file)
        img_neg = Image.new("RGB", (640, 640), (100, 100, 100))
        img_neg.save(os.path.join(img_dir, "sample_neg.jpg"))
        with open(os.path.join(lbl_dir, "sample_neg.txt"), "w") as f:
            pass  # 0 bytes

        dataset = STVZeroTargetDataset(img_dir=img_dir, label_dir=lbl_dir)
        assert len(dataset) == 2

        # Item 0 (sample_neg) or Item 1 (sample_pos) sorted
        item0_img, item0_tgt, item0_meta = dataset[0]
        item1_img, item1_tgt, item1_meta = dataset[1]

        # One must be positive, one must be negative
        has_pos = (item0_tgt.shape[0] == 2 or item1_tgt.shape[0] == 2)
        has_neg = (item0_tgt.shape[0] == 0 or item1_tgt.shape[0] == 0)
        assert has_pos and has_neg

        # Collate test
        batch = [dataset[0], dataset[1]]
        images, targets, metas = stv_collate_fn(batch)

        assert images.shape == (2, 3, 640, 640)
        assert len(targets) == 2
        assert any(t.shape == (0, 5) for t in targets)
        assert any(t.shape == (2, 5) for t in targets)


def test_dual_dataset_negative_flag():
    """Validates that STVDualDataset sets is_negative=True on empty label files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        img_dir = os.path.join(tmpdir, "images")
        lbl_dir = os.path.join(tmpdir, "labels")
        os.makedirs(img_dir)
        os.makedirs(lbl_dir)

        from PIL import Image
        img = Image.new("RGB", (64, 64), (120, 120, 120))
        img.save(os.path.join(img_dir, "background_01.jpg"))
        with open(os.path.join(lbl_dir, "background_01.txt"), "w") as f:
            pass  # 0-byte

        ds = STVDualDataset(images_dir=img_dir, labels_dir=lbl_dir, img_size=(64, 64))
        assert len(ds) == 1
        sample = ds[0]
        assert sample["is_negative"] is True
        assert sample["boxes"].shape[0] == 0
        assert sample["labels"].shape[0] == 0

        # Test collate_fn
        images, targets = STVDualDataset.collate_fn([sample])
        assert images.shape == (1, 3, 64, 64)
        assert targets[0]["is_negative"] is True


def test_negative_aware_loss_pure_negative_batch():
    """Validates NegativeAwareSTVLoss on an all-negative batch (N_pos = 0)."""
    loss_engine = NegativeAwareSTVLoss(num_classes=12, alpha=0.75, gamma=2.0)

    B, Q, K = 2, 100, 12
    pred_logits = torch.randn(B, Q, K, requires_grad=True)
    pred_boxes = torch.rand(B, Q, 4, requires_grad=True)

    # Pure negative batch
    targets = [torch.zeros((0, 5), dtype=torch.float32), torch.zeros((0, 5), dtype=torch.float32)]

    total_loss, metrics = loss_engine(pred_logits, pred_boxes, targets)

    # 1. Assert loss is finite and valid
    assert torch.isfinite(total_loss)
    assert not torch.isnan(total_loss)
    assert total_loss.item() > 0.0

    # 2. Box loss must be exactly 0.0
    assert metrics["loss/box"] == 0.0
    assert metrics["batch/pos_targets"] == 0.0
    assert metrics["batch/neg_images"] == 2.0
    assert metrics["norm/ema_z"] >= 1.0

    # 3. Backward propagation must succeed without unused parameter warnings
    total_loss.backward()
    assert pred_logits.grad is not None
    assert torch.isfinite(pred_logits.grad).all()
    assert pred_boxes.grad is not None
    assert torch.all(pred_boxes.grad == 0.0)


def test_negative_aware_loss_mixed_batch():
    """Validates NegativeAwareSTVLoss on a mixed batch (1 positive + 1 negative)."""
    loss_engine = NegativeAwareSTVLoss(num_classes=12, alpha=0.75, gamma=2.0)

    B, Q, K = 2, 50, 12
    pred_logits = torch.randn(B, Q, K, requires_grad=True)
    pred_boxes = torch.rand(B, Q, 4, requires_grad=True)

    # Image 0 has 2 targets, Image 1 is negative (0 targets)
    target_pos = torch.tensor([
        [1.0, 0.5, 0.5, 0.2, 0.2],
        [3.0, 0.2, 0.2, 0.1, 0.1]
    ], dtype=torch.float32)
    target_neg = torch.zeros((0, 5), dtype=torch.float32)

    total_loss, metrics = loss_engine(pred_logits, pred_boxes, [target_pos, target_neg])

    assert torch.isfinite(total_loss)
    assert metrics["batch/pos_targets"] == 2.0
    assert metrics["batch/neg_images"] == 1.0
    assert metrics["loss/box"] > 0.0

    total_loss.backward()
    assert pred_logits.grad is not None
    assert pred_boxes.grad is not None


def test_spectral_covariance_loss():
    """Validates Linear Attention spectral covariance penalty on negative scenes."""
    loss_engine = NegativeAwareSTVLoss(num_classes=4, lambda_spectral=1e-2)

    pred_logits = torch.randn(2, 20, 4)
    pred_boxes = torch.rand(2, 20, 4)
    targets = [torch.tensor([[0.0, 0.5, 0.5, 0.2, 0.2]]), torch.zeros((0, 5))]

    # Artificial non-zero covariance matrix for Linear Attention [B, d, d_v]
    attn_cov = torch.ones(2, 16, 16)

    total_loss, metrics = loss_engine(pred_logits, pred_boxes, targets, attn_cov_matrix=attn_cov)
    assert metrics["loss/spectral"] > 0.0
