"""
STV-DeformDecoder: IoU-Aware Dynamic Query Selection and Multi-Scale Deformable Attention.

Section 3.6: End-to-end NMS-free Transformer decoder with subpixel sampling calculus.
Pure PyTorch implementation without external CUDA compilation dependencies.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import List, Tuple, Optional, Dict, Any
from stv_net.modules.transformer import RMSNorm, SwiGLU
from stv_net.modules.grid_sample import safe_grid_sample


def _inverse_sigmoid(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Computes log-odds / logit (inverse sigmoid) clamped safely."""
    x = x.clamp(min=eps, max=1.0 - eps)
    return torch.log(x / (1.0 - x))


def build_cdn_queries(
    targets: List[Dict[str, torch.Tensor]],
    label_enc: nn.Embedding,
    num_classes: int,
    num_queries: int,
    num_dn_groups: int = 3,
    max_dn_queries: int = 120,
    box_noise_scale: float = 0.4,
    label_noise_ratio: float = 0.25,
    device: torch.device = torch.device("cpu"),
    dtype: torch.dtype = torch.float32,
) -> Optional[Dict[str, Any]]:
    """
    RT-DETR / DINO-style Contrastive Denoising (CDN) query generator.
    Generates positive (small jitter) and negative (large jitter) noisy GT queries
    plus a block-diagonal self-attention mask so normal queries never see DN queries.
    Returns None when no ground-truth boxes exist in the batch.
    """
    bs = len(targets)
    gt_counts = [len(t["labels"]) for t in targets]
    max_gt = max(gt_counts) if gt_counts else 0
    if max_gt == 0:
        return None

    # Cap per-image GT used in DN to keep total DN queries bounded on very dense images
    max_gt_dn = min(max_gt, max(1, max_dn_queries // (2 * max(1, num_dn_groups))))
    num_groups = max(1, min(num_dn_groups, max_dn_queries // (2 * max_gt_dn)))
    single_pad = max_gt_dn * 2  # [pos_0..pos_M-1, neg_0..neg_M-1]
    pad_size = single_pad * num_groups

    d_model = label_enc.embedding_dim
    dn_labels = torch.full((bs, pad_size), num_classes, dtype=torch.long, device=device)
    dn_boxes = torch.full((bs, pad_size, 4), 0.5, dtype=torch.float32, device=device)
    dn_pos_mask = torch.zeros((bs, pad_size), dtype=torch.bool, device=device)
    dn_valid_mask = torch.zeros((bs, pad_size), dtype=torch.bool, device=device)
    gt_boxes_target = torch.zeros((bs, pad_size, 4), dtype=torch.float32, device=device)
    gt_labels_target = torch.zeros((bs, pad_size), dtype=torch.long, device=device)

    for b, t in enumerate(targets):
        lbls = t["labels"].to(device)
        bxs = t["boxes"].to(device).float()
        m = len(lbls)
        if m == 0:
            continue
        if m > max_gt_dn:
            perm = torch.randperm(m, device=device)[:max_gt_dn]
            lbls = lbls[perm]
            bxs = bxs[perm]
            m = max_gt_dn

        for g in range(num_groups):
            base_off = g * single_pad
            # Positive queries: small center/size noise in [-0.5*s, +0.5*s] * wh
            pos_slice = slice(base_off, base_off + m)
            neg_slice = slice(base_off + max_gt_dn, base_off + max_gt_dn + m)

            # Positive labels (randomly flip a fraction for robustness)
            pos_lbls = lbls.clone()
            if label_noise_ratio > 0.0 and num_classes > 1:
                flip = torch.rand(m, device=device) < (label_noise_ratio * 0.5)
                if flip.any():
                    pos_lbls[flip] = torch.randint(0, num_classes, (int(flip.sum().item()),), device=device)

            # Negative labels (random class)
            neg_lbls = torch.randint(0, max(1, num_classes), (m,), device=device)

            # Positive box jitter: small displacement inside object
            rand_pos = (torch.rand((m, 4), device=device) * 2.0 - 1.0) * (0.5 * box_noise_scale)
            wh = bxs[:, 2:4].clamp(min=1e-3)
            pos_bxs = bxs.clone()
            pos_bxs[:, 0:2] = (bxs[:, 0:2] + rand_pos[:, 0:2] * wh).clamp(1e-3, 1.0 - 1e-3)
            pos_bxs[:, 2:4] = (bxs[:, 2:4] * (1.0 + rand_pos[:, 2:4])).clamp(1e-3, 1.0 - 1e-3)

            # Negative box jitter: larger displacement in [0.5*s, 1.5*s] * wh
            signs = torch.sign(torch.rand((m, 4), device=device) - 0.5)
            signs[signs == 0] = 1.0
            mag = (0.5 + torch.rand((m, 4), device=device)) * box_noise_scale
            neg_bxs = bxs.clone()
            neg_bxs[:, 0:2] = (bxs[:, 0:2] + signs[:, 0:2] * mag[:, 0:2] * wh).clamp(1e-3, 1.0 - 1e-3)
            neg_bxs[:, 2:4] = (bxs[:, 2:4] * (1.0 + signs[:, 2:4] * mag[:, 2:4] * 0.5)).clamp(1e-3, 1.0 - 1e-3)

            dn_labels[b, pos_slice] = pos_lbls
            dn_labels[b, neg_slice] = neg_lbls
            dn_boxes[b, pos_slice] = pos_bxs
            dn_boxes[b, neg_slice] = neg_bxs
            dn_pos_mask[b, pos_slice] = True
            dn_valid_mask[b, pos_slice] = True
            dn_valid_mask[b, neg_slice] = True
            gt_boxes_target[b, pos_slice] = bxs
            gt_labels_target[b, pos_slice] = lbls

    dn_queries = label_enc(dn_labels).to(dtype=dtype)
    dn_boxes = dn_boxes.to(dtype=dtype)

    # Block-diagonal self-attention mask [pad_size + Q, pad_size + Q] (True = masked out)
    tgt_size = pad_size + num_queries
    attn_mask = torch.zeros((tgt_size, tgt_size), dtype=torch.bool, device=device)
    # Normal matching queries cannot see DN queries
    attn_mask[pad_size:, :pad_size] = True
    # Different DN groups cannot see each other or matching queries
    for g in range(num_groups):
        g_start = g * single_pad
        g_end = (g + 1) * single_pad
        attn_mask[g_start:g_end, :g_start] = True
        attn_mask[g_start:g_end, g_end:] = True

    return {
        "dn_queries": dn_queries,
        "dn_boxes": dn_boxes,
        "attn_mask": attn_mask,
        "pad_size": pad_size,
        "dn_pos_mask": dn_pos_mask,
        "dn_valid_mask": dn_valid_mask,
        "gt_boxes_target": gt_boxes_target,
        "gt_labels_target": gt_labels_target,
    }


class IoUDynamicQuerySelector(nn.Module):
    """
    Selects Top-Q object queries and initial reference bounding boxes
    from multi-scale encoder feature tokens P3, P4, P5.
    Includes a zero-initialized encoder bbox refinement head for true two-stage supervision.
    """
    def __init__(self, neck_channels: int, num_obj_classes: int, num_queries: int = 100):
        super().__init__()
        self.neck_channels = neck_channels
        self.num_obj_classes = num_obj_classes
        self.num_queries = num_queries

        # Score head to select top tokens
        self.score_head = nn.Linear(neck_channels, num_obj_classes)
        # Prior probability initialization (pi = 0.01)
        prior_prob = 0.01
        bias_init = -math.log((1.0 - prior_prob) / prior_prob)
        nn.init.constant_(self.score_head.bias, bias_init)

        # Two-stage encoder box delta refinement head (zero-initialized last layer)
        self.bbox_head = nn.Sequential(
            nn.Linear(neck_channels, neck_channels),
            nn.SiLU(),
            nn.Linear(neck_channels, 4),
        )
        nn.init.zeros_(self.bbox_head[-1].weight)
        nn.init.zeros_(self.bbox_head[-1].bias)
        self._grid_cache: Dict[Tuple, Tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_cached_grid_boxes(
        self,
        spatial_shapes: Tuple[Tuple[int, int], ...],
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        key = (spatial_shapes, device, dtype)
        cached = self._grid_cache.get(key)
        if cached is not None:
            return cached

        grid_coords = []
        for l, (H, W) in enumerate(spatial_shapes):
            y = (torch.arange(H, device=device, dtype=dtype) + 0.5) / float(H)
            x = (torch.arange(W, device=device, dtype=dtype) + 0.5) / float(W)
            grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")
            scale_wh = 0.05 * (2 ** l)
            w_box = torch.full_like(grid_x, scale_wh)
            h_box = torch.full_like(grid_y, scale_wh)
            boxes = torch.stack([grid_x, grid_y, w_box, h_box], dim=-1).reshape(-1, 4)
            grid_coords.append(boxes)

        all_grid_boxes = torch.cat(grid_coords, dim=0)  # [N_enc, 4]
        all_grid_inv = _inverse_sigmoid(all_grid_boxes)  # [N_enc, 4]
        if len(self._grid_cache) > 8:
            self._grid_cache.clear()
        self._grid_cache[key] = (all_grid_boxes, all_grid_inv)
        return all_grid_boxes, all_grid_inv

    def forward(
        self,
        pyramid_features: List[torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        pyramid_features: [P3, P4, P5]
        Returns:
            queries_0: [B, Q, C_neck]
            init_reference_boxes: [B, Q, 4] in (cx, cy, w, h) normalized to [0, 1]
            flattened_memory: [B, N_enc, C_neck]
            enc_logits: [B, N_enc, num_obj_classes]
            enc_boxes: [B, N_enc, 4] refined encoder proposal boxes in [0, 1] (None at inference)
        """
        B = pyramid_features[0].shape[0]
        device = pyramid_features[0].device
        dtype = pyramid_features[0].dtype

        flattened_feats = []
        spatial_shapes = []
        for feat in pyramid_features:
            _, _, H, W = feat.shape
            spatial_shapes.append((H, W))
            flattened_feats.append(feat.flatten(2).transpose(1, 2))

        memory = torch.cat(flattened_feats, dim=1)  # [B, N_enc, C]
        _, all_grid_inv = self._get_cached_grid_boxes(tuple(spatial_shapes), device, dtype)

        # Score all memory tokens and select Top-Q
        logits = self.score_head(memory)  # [B, N_enc, num_obj_classes]
        scores = logits.sigmoid().max(dim=-1)[0]  # [B, N_enc]

        top_k = min(self.num_queries, memory.shape[1])
        top_indices = torch.topk(scores, k=top_k, dim=1)[1]  # [B, Q]
        batch_idx = torch.arange(B, device=device).unsqueeze(1).expand(-1, top_k)
        queries_0 = memory[batch_idx, top_indices]  # [B, Q, C]

        if self.training:
            # Two-stage encoder supervision requires refined boxes for all N_enc tokens
            enc_box_deltas = self.bbox_head(memory)
            enc_boxes = torch.sigmoid(all_grid_inv.unsqueeze(0) + enc_box_deltas)
            init_boxes = enc_boxes[batch_idx, top_indices]
        else:
            # Inference fast-path: run 2-layer bbox MLP ONLY on Top-Q selected tokens (215x fewer ops at 1024px)
            q_box_deltas = self.bbox_head(queries_0)
            init_boxes = torch.sigmoid(all_grid_inv[top_indices] + q_box_deltas)
            enc_boxes = None

        return queries_0, init_boxes, memory, logits, enc_boxes


class MultiScaleDeformableAttention(nn.Module):
    """
    Multi-Scale Deformable Cross-Attention.
    Attends only to K continuous sub-pixel sampling points per head per pyramid level.
    """
    def __init__(self, d_model: int = 64, num_heads: int = 4, num_levels: int = 3, num_points: int = 4):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_levels = num_levels
        self.num_points = num_points
        self.head_dim = d_model // num_heads

        # Offset projection: predicts 2D (dx, dy) offsets for each (head, level, point)
        self.sampling_offsets = nn.Linear(d_model, num_heads * num_levels * num_points * 2)
        # Attention weights projection
        self.attention_weights = nn.Linear(d_model, num_heads * num_levels * num_points)
        # Value and output projections
        self.value_proj = nn.Linear(d_model, d_model)
        self.output_proj = nn.Linear(d_model, d_model)

        self._reset_parameters()

    def _reset_parameters(self):
        # Initialize offsets geometrically along concentric circles
        nn.init.constant_(self.sampling_offsets.weight, 0.0)
        thetas = torch.arange(self.num_heads, dtype=torch.float32) * (2.0 * math.pi / self.num_heads)
        grid_init = torch.stack([thetas.cos(), thetas.sin()], -1)
        grid_init = (grid_init / grid_init.abs().max(-1, keepdim=True)[0]).view(self.num_heads, 1, 1, 2)
        grid_init = grid_init.repeat(1, self.num_levels, self.num_points, 1)

        for i in range(self.num_points):
            grid_init[:, :, i, :] *= (i + 1)
        with torch.no_grad():
            self.sampling_offsets.bias = nn.Parameter(grid_init.view(-1))

        nn.init.constant_(self.attention_weights.weight, 0.0)
        nn.init.constant_(self.attention_weights.bias, 0.0)

    def forward(
        self,
        query: torch.Tensor,               # [B, Q, d_model]
        reference_boxes: torch.Tensor,      # [B, Q, 4] (cx, cy, w, h)
        value_list: List[torch.Tensor]     # [P3, P4, P5] list of [B, C, H_l, W_l]
    ) -> torch.Tensor:
        B, Q, _ = query.shape

        # Predict sampling offsets and attention weights
        offsets = self.sampling_offsets(query).view(
            B, Q, self.num_heads, self.num_levels, self.num_points, 2
        )
        attn_weights = self.attention_weights(query).view(
            B, Q, self.num_heads, self.num_levels * self.num_points
        )
        attn_weights = F.softmax(attn_weights, dim=-1).view(
            B, Q, self.num_heads, self.num_levels, self.num_points
        )

        # Reference points center & scale
        ref_cx = reference_boxes[:, :, 0].view(B, Q, 1, 1, 1)
        ref_cy = reference_boxes[:, :, 1].view(B, Q, 1, 1, 1)
        ref_w  = reference_boxes[:, :, 2].view(B, Q, 1, 1, 1)
        ref_h  = reference_boxes[:, :, 3].view(B, Q, 1, 1, 1)

        # Modulate sampling coordinates by box width and height
        sampling_locations_x = ref_cx + offsets[..., 0] * ref_w * 0.5
        sampling_locations_y = ref_cy + offsets[..., 1] * ref_h * 0.5

        # Normalize sampling locations from [0, 1] to [-1, 1] for grid_sample
        grid_x = sampling_locations_x * 2.0 - 1.0
        grid_y = sampling_locations_y * 2.0 - 1.0
        # [B, Q, heads, levels, points, 2]
        grid = torch.stack([grid_x, grid_y], dim=-1)

        # Sample from each pyramid level
        output = torch.zeros(B, Q, self.num_heads, self.head_dim, device=query.device, dtype=query.dtype)

        for l, feat in enumerate(value_list):
            # feat: [B, C, H_l, W_l] -> project to values
            v = self.value_proj(feat.permute(0, 2, 3, 1)).permute(0, 3, 1, 2) # [B, C, H, W]
            # Reshape into [B * heads, head_dim, H, W]
            v = v.reshape(B * self.num_heads, self.head_dim, feat.shape[2], feat.shape[3])

            # Grid for level l: [B, heads, Q, points, 2] -> [B * heads, Q, points, 2]
            lvl_grid = grid[:, :, :, l, :, :].permute(0, 2, 1, 3, 4).reshape(
                B * self.num_heads, Q, self.num_points, 2
            )

            # Bilinear interpolation via safe_grid_sample (MPS-safe)
            sampled = safe_grid_sample(v, lvl_grid, mode="bilinear", padding_mode="zeros", align_corners=False)
            # sampled: [B * heads, head_dim, Q, points] -> [B, heads, head_dim, Q, points]
            sampled = sampled.view(B, self.num_heads, self.head_dim, Q, self.num_points).permute(0, 3, 1, 4, 2)
            # sampled is now [B, Q, heads, points, head_dim]

            # Attention weights for level l: [B, Q, heads, points, 1]
            w_l = attn_weights[:, :, :, l, :].unsqueeze(-1)
            output = output + (sampled * w_l).sum(dim=3)

        output = output.reshape(B, Q, self.d_model)
        return self.output_proj(output)


class STVDeformDecoderLayer(nn.Module):
    """
    Single Decoder Layer: Self-Attention + MultiScale Deformable Cross-Attention + SwiGLU.
    """
    def __init__(self, d_model: int = 64, num_heads: int = 4, num_levels: int = 3, num_points: int = 4):
        super().__init__()
        # Self-Attention
        self.norm1 = RMSNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, num_heads=num_heads, batch_first=True)

        # Cross-Attention
        self.norm2 = RMSNorm(d_model)
        self.cross_attn = MultiScaleDeformableAttention(d_model, num_heads, num_levels, num_points)

        # Feed-Forward
        self.norm3 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model)

    def forward(
        self,
        query: torch.Tensor,
        reference_boxes: torch.Tensor,
        pyramid_features: List[torch.Tensor],
        query_pos: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # 1. Self-Attention (with spatial query positional embedding & optional CDN mask)
        q_norm = self.norm1(query)
        q_sa = k_sa = (q_norm + query_pos) if query_pos is not None else q_norm
        sa_out, _ = self.self_attn(q_sa, k_sa, q_norm, attn_mask=attn_mask, need_weights=False)
        query = query + sa_out

        # 2. Deformable Cross-Attention
        q_ca = self.norm2(query)
        if query_pos is not None:
            q_ca = q_ca + query_pos
        ca_out = self.cross_attn(q_ca, reference_boxes, pyramid_features)
        query = query + ca_out

        # 3. SwiGLU FFN
        query = query + self.ffn(self.norm3(query))
        return query


class STVDeformDecoder(nn.Module):
    """
    Multi-layer Deformable Transformer Decoder.
    Iteratively refines reference boxes in inverse-sigmoid log-odds space
    with 4D reference-box positional embeddings and optional intermediate outputs.
    """
    def __init__(
        self,
        d_model: int = 64,
        num_layers: int = 3,
        num_heads: int = 4,
        num_levels: int = 3,
        num_points: int = 4
    ):
        super().__init__()
        self.layers = nn.ModuleList([
            STVDeformDecoderLayer(d_model, num_heads, num_levels, num_points)
            for _ in range(num_layers)
        ])
        # Spatial positional embedding projecting 4D reference boxes (cx, cy, w, h) -> d_model
        self.query_pos_head = nn.Sequential(
            nn.Linear(4, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        # Box delta predictor for intermediate refinement (zero-initialized last layer)
        self.box_refine_mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 4)
        )
        nn.init.zeros_(self.box_refine_mlp[-1].weight)
        nn.init.zeros_(self.box_refine_mlp[-1].bias)

    def forward(
        self,
        query: torch.Tensor,
        init_boxes: torch.Tensor,
        pyramid_features: List[torch.Tensor],
        attn_mask: Optional[torch.Tensor] = None,
        return_intermediate: bool = False,
    ):
        """
        Returns:
            final_query: [B, Q, d_model]
            refined_boxes: [B, Q, 4] in (cx, cy, w, h) in [0, 1]
            ref_boxes_inv: [B, Q, 4] in logit space
            (and optionally intermediate list of (query, boxes, inv_boxes) if return_intermediate=True)
        """
        curr_query = query
        curr_boxes = init_boxes
        inv_boxes = _inverse_sigmoid(curr_boxes)
        intermediates = []

        for idx, layer in enumerate(self.layers):
            query_pos = self.query_pos_head(curr_boxes)
            curr_query = layer(
                curr_query,
                curr_boxes,
                pyramid_features,
                query_pos=query_pos,
                attn_mask=attn_mask,
            )
            # Refine box in logit space
            delta = self.box_refine_mlp(curr_query)
            inv_boxes = inv_boxes + delta
            curr_boxes = torch.sigmoid(inv_boxes)
            if return_intermediate and idx < len(self.layers) - 1:
                intermediates.append((curr_query, curr_boxes, inv_boxes))

        if return_intermediate:
            return curr_query, curr_boxes, inv_boxes, intermediates
        return curr_query, curr_boxes, inv_boxes
