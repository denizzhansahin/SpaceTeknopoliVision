"""SpaceTeknopoliVision - Masked Image Reconstruction Model (Phase Y6).

Implements masked autoencoding representation learning with L1 patch reconstruction.
Conforms to Plan 18 Section 4.3.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F

from stv_net.pretraining.patch_target_builder import PatchTargetBuilder


class MaskedImageModel(nn.Module):
    """Masked autoencoder model predicting missing image patches from visible tokens."""

    def __init__(
        self,
        image_size: Tuple[int, int] = (64, 64),
        patch_size: int = 8,
        in_channels: int = 3,
        embed_dim: int = 128,
        decoder_dim: int = 64,
        mask_ratio: float = 0.6,
    ):
        super().__init__()
        self.image_size = image_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.embed_dim = embed_dim
        self.decoder_dim = decoder_dim
        self.mask_ratio = mask_ratio

        self.target_builder = PatchTargetBuilder(
            patch_size=patch_size,
            in_channels=in_channels,
            mask_ratio=mask_ratio,
            normalize_targets=True,
        )

        patch_dim = patch_size * patch_size * in_channels
        self.patch_dim = patch_dim
        num_patches = (image_size[0] // patch_size) * (image_size[1] // patch_size)
        self.num_patches = num_patches

        # Encoder: Linear patch projection + positional embeddings
        self.patch_proj = nn.Linear(patch_dim, embed_dim)
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches, embed_dim) * 0.02)

        # Decoder: Mask token + decoder projection + prediction head
        self.decoder_proj = nn.Linear(embed_dim, decoder_dim)
        self.mask_token = nn.Parameter(torch.randn(1, 1, decoder_dim) * 0.02)
        self.decoder_pos_embed = nn.Parameter(torch.randn(1, num_patches, decoder_dim) * 0.02)
        self.pred_head = nn.Linear(decoder_dim, patch_dim)

    def forward(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass computing patch reconstruction loss."""
        B, C, H, W = images.shape
        targets_info = self.target_builder.build_targets(images)

        all_patches = targets_info["all_patches"]
        targets = targets_info["targets"]
        visible_idx = targets_info["visible_indices"]
        masked_idx = targets_info["masked_indices"]
        mask = targets_info["mask"]

        # 1. Project all patches to embedding dimension
        tokens = self.patch_proj(all_patches) + self.pos_embed

        # 2. Gather only visible tokens for the encoder
        B, N, D = tokens.shape
        vis_dim_idx = visible_idx.unsqueeze(-1).expand(-1, -1, D)
        visible_tokens = torch.gather(tokens, dim=1, index=vis_dim_idx)

        # 3. Project to decoder dimension
        dec_vis = self.decoder_proj(visible_tokens)

        # 4. Reconstruct full sequence with mask tokens
        dec_tokens = torch.zeros(B, N, self.decoder_dim, device=images.device, dtype=tokens.dtype)
        # Scatter visible tokens
        vis_dec_idx = visible_idx.unsqueeze(-1).expand(-1, -1, self.decoder_dim)
        dec_tokens.scatter_(dim=1, index=vis_dec_idx, src=dec_vis)
        # Scatter mask tokens
        mask_tokens = self.mask_token.expand(B, masked_idx.shape[1], -1)
        mask_dec_idx = masked_idx.unsqueeze(-1).expand(-1, -1, self.decoder_dim)
        dec_tokens.scatter_(dim=1, index=mask_dec_idx, src=mask_tokens)

        # Add decoder positional embedding
        dec_tokens = dec_tokens + self.decoder_pos_embed

        # 5. Predict patch pixels
        pred_patches = self.pred_head(dec_tokens)

        # 6. Compute L1 loss strictly over masked patches
        # Gather predicted and target patches for masked indices
        p_dim_idx = masked_idx.unsqueeze(-1).expand(-1, -1, self.patch_dim)
        pred_masked = torch.gather(pred_patches, dim=1, index=p_dim_idx)
        target_masked = torch.gather(targets, dim=1, index=p_dim_idx)

        loss_l1 = F.l1_loss(pred_masked, target_masked)

        return {
            "loss": loss_l1,
            "pred_patches": pred_patches,
            "target_patches": targets,
            "mask": mask,
        }
