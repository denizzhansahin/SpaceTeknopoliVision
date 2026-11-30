"""
STV-DualHeads: NMS-Free Detection Head and Conditional Dynamic Mask Head.

Section 3.7:
7A: Inverse-Sigmoid Iterative Box Refinement and Unlimited/Dynamic Classification.
7B: High-Resolution (H/4 x W/4) Mask Feature Space and Instance-Specific Dynamic Convolution.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from dataclasses import dataclass
from typing import Optional, List, Dict, Any


@dataclass
class STVNetOutput:
    """Standardized output container for STV-Net inference and training."""
    pred_obj_logits: torch.Tensor          # [B, Q, num_obj_classes]
    pred_boxes: torch.Tensor               # [B, Q, 4] normalized (cx, cy, w, h) in [0, 1]
    pred_segm_logits: Optional[torch.Tensor] = None # [B, Q, num_segm_classes]
    pred_masks: Optional[torch.Tensor] = None       # [B, Q, H/4, W/4] high-res mask logits
    pred_enc_logits: Optional[torch.Tensor] = None  # [B, N_enc, num_obj_classes] two-stage supervision
    pred_enc_boxes: Optional[torch.Tensor] = None   # [B, N_enc, 4] two-stage refined boxes
    aux_outputs: Optional[List[Dict[str, torch.Tensor]]] = None  # intermediate decoder layer outputs
    dn_outputs: Optional[Dict[str, Any]] = None     # training-only Contrastive Denoising outputs


class STVDualHeads(nn.Module):
    """
    Combined Detection and Dynamic Segmentation Output Heads.
    Fully decoupled from fixed class numbers (supports any runtime N).
    """
    def __init__(
        self,
        d_model: int,
        c_s2: int,
        num_obj_classes: int,
        num_segm_classes: int,
        c_proto: int = 16,
        c_dyn: int = 8,
        enable_segm: bool = True
    ):
        super().__init__()
        self.d_model = d_model
        self.c_s2 = c_s2
        self.num_obj_classes = num_obj_classes
        self.num_segm_classes = num_segm_classes
        self.c_proto = c_proto
        self.c_dyn = c_dyn
        self.enable_segm = enable_segm

        # =========================================================================
        # 7A: NMS-Free Detection Branch
        # =========================================================================
        self.obj_cls_head = nn.Linear(d_model, num_obj_classes)
        # Prior probability bias initialization (pi = 0.01) for stability
        prior_prob = 0.01
        bias_init = -math.log((1.0 - prior_prob) / prior_prob)
        nn.init.constant_(self.obj_cls_head.bias, bias_init)

        self.bbox_delta_mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 4)
        )
        nn.init.zeros_(self.bbox_delta_mlp[-1].weight)
        nn.init.zeros_(self.bbox_delta_mlp[-1].bias)

        # =========================================================================
        # 7B: High-Resolution Conditional Dynamic Mask Branch
        # =========================================================================
        if self.enable_segm:
            self.segm_cls_head = nn.Linear(d_model, num_segm_classes)
            nn.init.constant_(self.segm_cls_head.bias, bias_init)

            # Lateral fusion: S2 (H/4) + Upsampled P3 (H/8 -> H/4)
            self.lateral_s2 = nn.Conv2d(c_s2, c_proto, kernel_size=1, bias=False)
            self.lateral_p3 = nn.Conv2d(d_model, c_proto, kernel_size=1, bias=False)

            # Coordinate-aware Mask Feature Conv (c_proto + 2 coord channels -> c_proto)
            self.mask_feat_conv = nn.Sequential(
                nn.Conv2d(c_proto + 2, c_proto, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(c_proto),
                nn.SiLU(),
                nn.Conv2d(c_proto, c_proto, kernel_size=3, padding=1, bias=True)
            )

            # Dynamic Controller MLP: predicts [W1, b1, W2, b2] parameters per query
            # W1: [c_proto, c_dyn], b1: [c_dyn], W2: [c_dyn, 1], b2: [1]
            self.w1_size = c_proto * c_dyn
            self.b1_size = c_dyn
            self.w2_size = c_dyn * 1
            self.b2_size = 1
            self.total_dyn_params = self.w1_size + self.b1_size + self.w2_size + self.b2_size

            self.dynamic_controller = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.SiLU(),
                nn.Linear(d_model, self.total_dyn_params)
            )

    def _generate_coord_channels(self, b: int, h: int, w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Generates relative coordinate meshgrid in range [-1, 1]."""
        y = torch.linspace(-1.0, 1.0, h, device=device, dtype=dtype)
        x = torch.linspace(-1.0, 1.0, w, device=device, dtype=dtype)
        grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")
        coords = torch.stack([grid_x, grid_y], dim=0).unsqueeze(0).expand(b, -1, -1, -1) # [B, 2, H, W]
        return coords

    def forward(
        self,
        final_queries: torch.Tensor,       # [B, Q, d_model]
        ref_boxes_inv: torch.Tensor,       # [B, Q, 4] in logit space
        s2_features: torch.Tensor,         # [B, C_s2, H/4, W/4]
        p3_features: torch.Tensor          # [B, d_model, H/8, W/8]
    ) -> STVNetOutput:
        B, Q, _ = final_queries.shape

        # 1. Detection Predictions
        pred_obj_logits = self.obj_cls_head(final_queries)
        box_deltas = self.bbox_delta_mlp(final_queries)
        pred_boxes = torch.sigmoid(box_deltas + ref_boxes_inv)

        if not self.enable_segm:
            return STVNetOutput(
                pred_obj_logits=pred_obj_logits,
                pred_boxes=pred_boxes
            )

        # 2. Segmentation Predictions
        pred_segm_logits = self.segm_cls_head(final_queries)

        # Build High-Resolution Mask Feature Space (F_mask at H/4 x W/4)
        _, _, H4, W4 = s2_features.shape
        s2_lat = self.lateral_s2(s2_features)
        p3_lat_up = F.interpolate(self.lateral_p3(p3_features), size=(H4, W4), mode="bilinear", align_corners=False)
        f_base = s2_lat + p3_lat_up

        coords = self._generate_coord_channels(B, H4, W4, f_base.device, f_base.dtype)
        f_mask = self.mask_feat_conv(torch.cat([f_base, coords], dim=1)) # [B, C_proto, H4, W4]

        # 3. Dynamic Convolution Mask Generation
        # Predict parameters: [B, Q, total_dyn_params]
        dyn_params = self.dynamic_controller(final_queries)

        w1_end = self.w1_size
        b1_end = w1_end + self.b1_size
        w2_end = b1_end + self.w2_size

        w1 = dyn_params[..., :w1_end].reshape(B, Q, self.c_dyn, self.c_proto)
        b1 = dyn_params[..., w1_end:b1_end].reshape(B, Q, self.c_dyn, 1)
        w2 = dyn_params[..., b1_end:w2_end].reshape(B, Q, 1, self.c_dyn)
        b2 = dyn_params[..., w2_end:].reshape(B, Q, 1, 1)

        # Vectorized Dynamic Convolution:
        # F_mask: [B, C_proto, N] where N = H4 * W4
        f_mask_flat = f_mask.flatten(2) # [B, C_proto, N]

        # Layer 1: h = SiLU(w1 * f_mask + b1)
        # w1: [B, Q, c_dyn, c_proto], f_mask: [B, c_proto, N]
        # h: [B, Q, c_dyn, N]
        h = torch.einsum("bqdc,bcn->bqdn", w1, f_mask_flat) + b1
        h = F.silu(h)

        # Layer 2: out = w2 * h + b2
        # w2: [B, Q, 1, c_dyn], h: [B, Q, c_dyn, N]
        # pred_masks: [B, Q, 1, N] -> [B, Q, H4, W4]
        mask_flat = torch.einsum("bqod,bqdn->bqon", w2, h) + b2
        pred_masks = mask_flat.view(B, Q, H4, W4)

        return STVNetOutput(
            pred_obj_logits=pred_obj_logits,
            pred_boxes=pred_boxes,
            pred_segm_logits=pred_segm_logits,
            pred_masks=pred_masks
        )
