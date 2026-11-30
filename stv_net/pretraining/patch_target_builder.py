"""SpaceTeknopoliVision - Patch Extraction and Masking Target Builder (Phase Y6).

Divides images into non-overlapping patches, generates masking indices,
and builds reconstruction targets for masked image modeling.
Conforms to Plan 18 Section 4.3.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn


class PatchTargetBuilder:
    """Extracts patches, applies stochastic masking, and builds target representations."""

    def __init__(
        self,
        patch_size: int = 16,
        in_channels: int = 3,
        mask_ratio: float = 0.6,
        normalize_targets: bool = True,
    ):
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.mask_ratio = max(0.0, min(1.0, float(mask_ratio)))
        self.normalize_targets = normalize_targets

    def patchify(self, images: torch.Tensor) -> torch.Tensor:
        """Converts image tensor (B, C, H, W) into patch sequence (B, N, patch_dim)."""
        B, C, H, W = images.shape
        p = self.patch_size
        assert H % p == 0 and W % p == 0, f"Image dimensions ({H}, {W}) must be divisible by patch size {p}"

        h_patches = H // p
        w_patches = W // p
        num_patches = h_patches * w_patches
        patch_dim = p * p * C

        # Reshape: (B, C, h_p, p, w_p, p) -> (B, h_p, w_p, p, p, C) -> (B, N, patch_dim)
        x = images.reshape(B, C, h_patches, p, w_patches, p)
        x = torch.einsum("bchpwq->bhwpqc", x)
        patches = x.reshape(B, num_patches, patch_dim)
        return patches

    def unpatchify(self, patches: torch.Tensor, image_shape: Tuple[int, int]) -> torch.Tensor:
        """Reconstructs image tensor (B, C, H, W) from patch sequence (B, N, patch_dim)."""
        B, N, patch_dim = patches.shape
        p = self.patch_size
        H, W = image_shape
        C = self.in_channels
        h_patches = H // p
        w_patches = W // p
        assert N == h_patches * w_patches, f"Patch count mismatch: {N} != {h_patches * w_patches}"

        x = patches.reshape(B, h_patches, w_patches, p, p, C)
        x = torch.einsum("bhwpqc->bchpwq", x)
        images = x.reshape(B, C, H, W)
        return images

    def generate_mask(self, batch_size: int, num_patches: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Generates random boolean mask, visible indices, and masked indices."""
        num_masked = int(num_patches * self.mask_ratio)

        # Random noise for ranking: (B, N)
        noise = torch.rand(batch_size, num_patches, device=device)
        sorted_indices = torch.argsort(noise, dim=1)

        masked_indices = sorted_indices[:, :num_masked]
        visible_indices = sorted_indices[:, num_masked:]

        # Binary mask: 1 = masked, 0 = visible
        mask = torch.zeros(batch_size, num_patches, dtype=torch.bool, device=device)
        mask.scatter_(1, masked_indices, True)

        return mask, visible_indices, masked_indices

    def build_targets(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Builds normalized patch targets and masking masks for an input batch."""
        B, C, H, W = images.shape
        patches = self.patchify(images)
        N = patches.shape[1]

        targets = patches
        if self.normalize_targets:
            # Per-patch mean and variance normalization
            mean = patches.mean(dim=-1, keepdim=True)
            var = patches.var(dim=-1, keepdim=True)
            targets = (patches - mean) / torch.sqrt(var + 1e-6)

        mask, visible_idx, masked_idx = self.generate_mask(B, N, images.device)

        return {
            "all_patches": patches,
            "targets": targets,
            "mask": mask,
            "visible_indices": visible_idx,
            "masked_indices": masked_idx,
            "image_shape": torch.tensor([H, W], device=images.device),
        }
