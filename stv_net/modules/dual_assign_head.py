"""
STVNet v3 DualAssignHead (NMS-Free One-to-One + Rich One-to-Many Training Head).

Training mode:
  - Runs One-to-Many (o2m) head (Task-Aligned Top-10) for rich backbone gradients.
  - Runs One-to-One (o2o) head (Task-Aligned Top-1 exclusive assignment) so the model
    learns natively to emit ONE calibrated box per object and suppress duplicates to 0.
Inference / ONNX Export mode:
  - o2m branches are completely bypassed (and can be pruned permanently during fuse()).
  - Only o2o executes -> DFL(reg_max=16) box decode -> Top-K selection directly on device.
  - Zero NMS required, zero duplicate boxes, <22ms video P50 target on Apple M4 MPS.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple

from stv_net.modules.repconv import RepConv, DWRepBlock


class DualAssignHead(nn.Module):
    """
    NMS-Free Dual Label Assignment Head with Distribution Focal Loss (DFL, reg_max=16).
    """

    def __init__(
        self,
        num_classes: int = 4,
        ch: Tuple[int, ...] = (64, 128, 192),
        strides: Tuple[int, ...] = (8, 16, 32),
        reg_max: int = 16,
        topk_infer: int = 300,
        detach_o2o: bool = True,
        head_channels: Optional[int] = None,
        dw_cls: bool = False,
        o2o_grad_scale: float = 0.25,
    ):
        super().__init__()
        self.nc = int(num_classes)
        self.reg_max = int(reg_max)
        self.nl = len(ch)
        self.strides = tuple(int(s) for s in strides)
        self.topk_infer = int(topk_infer)
        self.detach_o2o = bool(detach_o2o)
        self.dw_cls = bool(dw_cls)
        self.o2o_grad_scale = float(max(0.0, min(1.0, o2o_grad_scale)))

        # Compact per-level head channel width (keeps Nano <3.5 MB, Small <12 MB ONNX FP32)
        c_reg = int(head_channels) if (head_channels is not None and int(head_channels) > 0) else max(32, min(ch[0], 64))
        c_cls = int(head_channels) if (head_channels is not None and int(head_channels) > 0) else max(32, min(ch[0], 64))

        # One-to-Many (o2m) branches — training only
        self.o2m_box = nn.ModuleList(self._make_branch(c, c_reg, 4 * self.reg_max, use_dw=False) for c in ch)
        self.o2m_cls = nn.ModuleList(self._make_branch(c, c_cls, self.nc, use_dw=self.dw_cls) for c in ch)

        # One-to-One (o2o) branches — training + inference (NMS-Free!)
        self.o2o_box = nn.ModuleList(self._make_branch(c, c_reg, 4 * self.reg_max, use_dw=False) for c in ch)
        self.o2o_cls = nn.ModuleList(self._make_branch(c, c_cls, self.nc, use_dw=self.dw_cls) for c in ch)

        # DFL expectation projection vector [0, 1, ..., reg_max-1]
        self.register_buffer("dfl_proj", torch.arange(self.reg_max, dtype=torch.float32), persistent=False)
        self._anchor_cache: Dict[Tuple, Tuple[torch.Tensor, torch.Tensor]] = {}
        self.o2m_pruned = False

        self._init_biases()

    @staticmethod
    def _make_branch(c_in: int, c_mid: int, c_out: int, use_dw: bool = False) -> nn.Sequential:
        blk_cls = DWRepBlock if use_dw else RepConv
        return nn.Sequential(
            blk_cls(c_in, c_mid, stride=1),
            blk_cls(c_mid, c_mid, stride=1),
            nn.Conv2d(c_mid, c_out, kernel_size=1, bias=True),
        )

    def _init_biases(self) -> None:
        # Prior probability pi = 0.01 prevents early focal/VFL explosion
        prior_bias = -math.log((1.0 - 0.01) / 0.01)
        for cls_list in (self.o2m_cls, self.o2o_cls):
            for branch in cls_list:
                nn.init.constant_(branch[-1].bias, prior_bias)
        for box_list in (self.o2m_box, self.o2o_box):
            for branch in box_list:
                nn.init.constant_(branch[-1].bias, 1.0)

    def _make_anchors(
        self,
        feat_shapes: List[Tuple[int, int]],
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Generates and caches multi-scale anchor center points [N, 2] and stride tensor [N, 1]."""
        key = (tuple(feat_shapes), device, dtype)
        cached = self._anchor_cache.get(key)
        if cached is not None:
            return cached

        anchor_pts = []
        stride_list = []
        for (h, w), s in zip(feat_shapes, self.strides):
            sy = torch.arange(h, device=device, dtype=dtype) + 0.5
            sx = torch.arange(w, device=device, dtype=dtype) + 0.5
            gy, gx = torch.meshgrid(sy, sx, indexing="ij")
            anchor_pts.append(torch.stack([gx, gy], dim=-1).reshape(-1, 2) * float(s))
            stride_list.append(torch.full((h * w, 1), float(s), device=device, dtype=dtype))

        anchors = torch.cat(anchor_pts, dim=0)   # [N, 2] in pixel coordinates
        strides = torch.cat(stride_list, dim=0)  # [N, 1]
        if len(self._anchor_cache) > 8:
            self._anchor_cache.clear()
        self._anchor_cache[key] = (anchors, strides)
        return anchors, strides

    def _decode_dfl_boxes(
        self,
        box_dist: torch.Tensor,   # [B, N, 4 * reg_max]
        anchors: torch.Tensor,    # [N, 2]
        strides: torch.Tensor,    # [N, 1]
        img_h: int,
        img_w: int,
    ) -> torch.Tensor:
        """
        Decodes DFL probability distributions into normalized (cx, cy, w, h) in [0, 1].
        """
        b, n, _ = box_dist.shape
        proj = self.dfl_proj.to(device=box_dist.device, dtype=box_dist.dtype)
        # [B, N, 4, reg_max] -> softmax -> expected ltrb distance in stride units
        ltrb = F.softmax(box_dist.view(b, n, 4, self.reg_max), dim=-1)
        ltrb = torch.matmul(ltrb, proj) * strides.unsqueeze(0)  # [B, N, 4] in pixels

        ax = anchors[:, 0].unsqueeze(0)  # [1, N]
        ay = anchors[:, 1].unsqueeze(0)  # [1, N]
        x1 = (ax - ltrb[..., 0]).clamp(min=0.0, max=float(img_w))
        y1 = (ay - ltrb[..., 1]).clamp(min=0.0, max=float(img_h))
        x2 = (ax + ltrb[..., 2]).clamp(min=0.0, max=float(img_w))
        y2 = (ay + ltrb[..., 3]).clamp(min=0.0, max=float(img_h))

        cx = (0.5 * (x1 + x2)) / float(img_w)
        cy = (0.5 * (y1 + y2)) / float(img_h)
        bw = (x2 - x1).clamp(min=1e-4) / float(img_w)
        bh = (y2 - y1).clamp(min=1e-4) / float(img_h)
        return torch.stack([cx, cy, bw, bh], dim=-1)

    def _run_branch(
        self,
        feats: List[torch.Tensor],
        box_heads: nn.ModuleList,
        cls_heads: nn.ModuleList,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        box_list, cls_list = [], []
        for i, f in enumerate(feats):
            b_out = box_heads[i](f)  # [B, 4*reg_max, H, W]
            c_out = cls_heads[i](f)  # [B, nc, H, W]
            box_list.append(b_out.flatten(2).transpose(1, 2))
            cls_list.append(c_out.flatten(2).transpose(1, 2))
        return torch.cat(box_list, dim=1), torch.cat(cls_list, dim=1)

    def forward(
        self,
        feats: List[torch.Tensor],
        img_hw: Tuple[int, int],
    ) -> Dict[str, torch.Tensor]:
        img_h, img_w = int(img_hw[0]), int(img_hw[1])
        feat_shapes = [(f.shape[-2], f.shape[-1]) for f in feats]
        anchors, strides = self._make_anchors(feat_shapes, feats[0].device, feats[0].dtype)

        if not self.training:
            # Ultra-fast NMS-Free o2o path: skip o2m completely, select Top-K directly!
            o2o_dist, o2o_logits = self._run_branch(feats, self.o2o_box, self.o2o_cls)
            # Top-K by max class logit BEFORE DFL softmax/decode -> massive speedup at 1024px!
            max_logits = o2o_logits.max(dim=-1).values  # [B, N]
            k = min(self.topk_infer, o2o_logits.shape[1])
            topk_idx = torch.topk(max_logits, k=k, dim=1).indices  # [B, K]

            top_logits = torch.gather(
                o2o_logits, 1, topk_idx.unsqueeze(-1).expand(-1, -1, self.nc)
            )
            top_dist = torch.gather(
                o2o_dist, 1, topk_idx.unsqueeze(-1).expand(-1, -1, 4 * self.reg_max)
            )
            # Gather anchors & strides for selected Top-K points
            b_size = o2o_logits.shape[0]
            anc_exp = anchors.unsqueeze(0).expand(b_size, -1, -1)
            str_exp = strides.unsqueeze(0).expand(b_size, -1, -1)
            top_anc = torch.gather(anc_exp, 1, topk_idx.unsqueeze(-1).expand(-1, -1, 2))
            top_str = torch.gather(str_exp, 1, topk_idx.unsqueeze(-1).expand(-1, -1, 1))

            # Decode only the Top-K boxes!
            proj = self.dfl_proj.to(device=top_dist.device, dtype=top_dist.dtype)
            ltrb = F.softmax(top_dist.view(b_size, k, 4, self.reg_max), dim=-1)
            ltrb = torch.matmul(ltrb, proj) * top_str  # [B, K, 4]
            x1 = (top_anc[..., 0] - ltrb[..., 0]).clamp(min=0.0, max=float(img_w))
            y1 = (top_anc[..., 1] - ltrb[..., 1]).clamp(min=0.0, max=float(img_h))
            x2 = (top_anc[..., 0] + ltrb[..., 2]).clamp(min=0.0, max=float(img_w))
            y2 = (top_anc[..., 1] + ltrb[..., 3]).clamp(min=0.0, max=float(img_h))
            top_boxes = torch.stack(
                [
                    0.5 * (x1 + x2) / float(img_w),
                    0.5 * (y1 + y2) / float(img_h),
                    (x2 - x1).clamp(min=1e-4) / float(img_w),
                    (y2 - y1).clamp(min=1e-4) / float(img_h),
                ],
                dim=-1,
            )
            return {
                "pred_obj_logits": top_logits,
                "pred_boxes": top_boxes,
            }

        # Training path: compute both o2m (full gradient) and o2o (soft-shared or detached gradient)
        o2m_dist, o2m_logits = self._run_branch(feats, self.o2m_box, self.o2m_cls)
        if not self.detach_o2o or self.o2o_grad_scale >= 1.0:
            o2o_feats = feats
        elif self.o2o_grad_scale <= 0.0:
            o2o_feats = [f.detach() for f in feats]
        else:
            g = self.o2o_grad_scale
            o2o_feats = [f * g + f.detach() * (1.0 - g) for f in feats]
        o2o_dist, o2o_logits = self._run_branch(o2o_feats, self.o2o_box, self.o2o_cls)

        o2m_boxes = self._decode_dfl_boxes(o2m_dist, anchors, strides, img_h, img_w)
        o2o_boxes = self._decode_dfl_boxes(o2o_dist, anchors, strides, img_h, img_w)

        return {
            "pred_obj_logits": o2o_logits,
            "pred_boxes": o2o_boxes,
            "o2m_dist": o2m_dist,
            "o2m_logits": o2m_logits,
            "o2m_boxes": o2m_boxes,
            "o2o_dist": o2o_dist,
            "o2o_logits": o2o_logits,
            "o2o_boxes": o2o_boxes,
            "anchors": anchors,
            "strides": strides,
            "img_hw": (img_h, img_w),
        }

    def fuse(self, prune_o2m: bool = True) -> None:
        """Fuses all RepConv / DWRepBlock layers in o2o (and optionally prunes training-only o2m branches)."""
        for branch_list in (self.o2o_box, self.o2o_cls):
            for branch in branch_list:
                for m in branch:
                    if hasattr(m, "fuse") and callable(m.fuse):
                        m.fuse()
        if prune_o2m and not self.o2m_pruned:
            # Remove training-only o2m weights so .stvm / ONNX files stay ultra-compact!
            self.o2m_box = nn.ModuleList()
            self.o2m_cls = nn.ModuleList()
            self.o2m_pruned = True
        elif not self.o2m_pruned:
            for branch_list in (self.o2m_box, self.o2m_cls):
                for branch in branch_list:
                    for m in branch:
                        if hasattr(m, "fuse") and callable(m.fuse):
                            m.fuse()
