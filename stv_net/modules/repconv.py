"""
STVNet v3 Structural Reparameterization Modules:
  - ConvBNSiLU: Standard Conv2d + BatchNorm2d + SiLU with exact in-place Conv+BN fusion.
  - RepConv: Multi-branch (3x3 + 1x1 + Identity BN) during training; collapses to a
    single plain 3x3 Conv(bias=True) + SiLU at inference/ONNX export to minimize
    Memory Access Cost (MAC) on Apple M4 MPS, CUDA, and ARM64 Raspberry Pi 5.
  - CSPRepStage: Lightweight CSP stage built from RepConv blocks for fast high-res (1024px) flow.
  - SPPFLite: Fast Spatial Pyramid Pooling on pruned P5 with fused Conv+BN.
  - STVBiFPNLite: P5-pruned, small-object (P3/P4) focused weighted BiFPN neck with RepConv.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional


def fuse_conv_bn_weights(
    weight: torch.Tensor,
    bn: nn.BatchNorm2d,
    bias: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Mathematically exact Conv + BatchNorm2d folding."""
    std = torch.sqrt(bn.running_var + bn.eps)
    scale = bn.weight / std
    w_fused = weight * scale.reshape(-1, 1, 1, 1)
    b_in = bias if bias is not None else torch.zeros_like(bn.running_mean)
    b_fused = (b_in - bn.running_mean) * scale + bn.bias
    return w_fused, b_fused


class ConvBNSiLU(nn.Module):
    """Fusable Conv2d + BatchNorm2d + SiLU building block."""

    def __init__(
        self,
        c_in: int,
        c_out: int,
        k: int = 1,
        s: int = 1,
        p: Optional[int] = None,
        g: int = 1,
        act: bool = True,
    ):
        super().__init__()
        if p is None:
            p = k // 2
        self.conv = nn.Conv2d(c_in, c_out, k, s, p, groups=g, bias=False)
        self.bn: Optional[nn.BatchNorm2d] = nn.BatchNorm2d(c_out)
        self.act = nn.SiLU(inplace=True) if act else nn.Identity()
        self.is_fused = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.is_fused or self.bn is None:
            return self.act(self.conv(x))
        return self.act(self.bn(self.conv(x)))

    @torch.no_grad()
    def fuse(self) -> None:
        if self.is_fused or self.bn is None:
            return
        w_f, b_f = fuse_conv_bn_weights(self.conv.weight, self.bn, self.conv.bias)
        fused = nn.Conv2d(
            self.conv.in_channels,
            self.conv.out_channels,
            kernel_size=self.conv.kernel_size,
            stride=self.conv.stride,
            padding=self.conv.padding,
            groups=self.conv.groups,
            bias=True,
        ).to(device=w_f.device, dtype=w_f.dtype)
        fused.weight.copy_(w_f)
        fused.bias.copy_(b_f)
        self.conv = fused
        self.bn = None
        self.is_fused = True


class RepConv(nn.Module):
    """
    Structural Reparameterization Convolution (STVNet v3 Structural Reparameterization).
    Training:  y = SiLU(BN(Conv3x3(x)) + BN(Conv1x1(x)) + [BN_id(x)])
    Inference: y = SiLU(FusedConv3x3(x))  -> single plain 3x3 conv, zero branching!
    """

    def __init__(self, c_in: int, c_out: int, stride: int = 1, groups: int = 1, act: bool = True):
        super().__init__()
        self.c_in = c_in
        self.c_out = c_out
        self.stride = stride
        self.groups = groups
        self.act = nn.SiLU(inplace=True) if act else nn.Identity()

        self.conv3x3 = nn.Conv2d(c_in, c_out, 3, stride, 1, groups=groups, bias=False)
        self.bn3 = nn.BatchNorm2d(c_out)

        self.conv1x1 = nn.Conv2d(c_in, c_out, 1, stride, 0, groups=groups, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)

        self.bn_id: Optional[nn.BatchNorm2d] = (
            nn.BatchNorm2d(c_in) if (c_in == c_out and stride == 1) else None
        )
        self.fused_conv: Optional[nn.Conv2d] = None
        self.is_fused = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.is_fused and self.fused_conv is not None:
            return self.act(self.fused_conv(x))
        out = self.bn3(self.conv3x3(x)) + self.bn1(self.conv1x1(x))
        if self.bn_id is not None:
            out = out + self.bn_id(x)
        return self.act(out)

    @torch.no_grad()
    def fuse(self) -> None:
        """Collapses 3x3 + 1x1 + Identity BN into a single biased 3x3 Conv2d."""
        if self.is_fused:
            return
        k3, b3 = fuse_conv_bn_weights(self.conv3x3.weight, self.bn3)
        k1, b1 = fuse_conv_bn_weights(self.conv1x1.weight, self.bn1)
        k1_pad = F.pad(k1, [1, 1, 1, 1])

        k_id = torch.zeros_like(k3)
        b_id = torch.zeros_like(b3)
        if self.bn_id is not None:
            in_per_group = self.c_in // self.groups
            id_w = torch.zeros(
                (self.c_out, in_per_group, 3, 3), device=k3.device, dtype=k3.dtype
            )
            for i in range(self.c_out):
                id_w[i, i % in_per_group, 1, 1] = 1.0
            k_id, b_id = fuse_conv_bn_weights(id_w, self.bn_id)

        self.fused_conv = nn.Conv2d(
            self.c_in, self.c_out, 3, self.stride, 1, groups=self.groups, bias=True
        ).to(device=k3.device, dtype=k3.dtype)
        self.fused_conv.weight.copy_(k3 + k1_pad + k_id)
        self.fused_conv.bias.copy_(b3 + b1 + b_id)

        # Free training branches
        self.conv3x3 = None
        self.bn3 = None
        self.conv1x1 = None
        self.bn1 = None
        self.bn_id = None
        self.is_fused = True


class CSPRepStage(nn.Module):
    """
    Fast Cross-Stage Partial block using RepConv bottlenecks.
    Minimizes MAC memory traffic while retaining strong multi-scale gradient flow.
    """

    def __init__(self, c_in: int, c_out: int, num_blocks: int = 2, stride: int = 2, expansion: float = 0.5):
        super().__init__()
        self.down = RepConv(c_in, c_out, stride=stride) if stride > 1 or c_in != c_out else nn.Identity()
        c_mid = max(16, int(c_out * expansion))
        self.conv_a = ConvBNSiLU(c_out, c_mid, k=1)
        self.conv_b = ConvBNSiLU(c_out, c_mid, k=1)
        self.blocks = nn.ModuleList([RepConv(c_mid, c_mid, stride=1) for _ in range(num_blocks)])
        self.conv_c = ConvBNSiLU(c_mid * 2, c_out, k=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.down(x)
        y1 = self.conv_a(x)
        for blk in self.blocks:
            y1 = blk(y1)
        y2 = self.conv_b(x)
        return self.conv_c(torch.cat([y1, y2], dim=1))

    def fuse(self) -> None:
        if isinstance(self.down, RepConv):
            self.down.fuse()
        self.conv_a.fuse()
        self.conv_b.fuse()
        for blk in self.blocks:
            blk.fuse()
        self.conv_c.fuse()


class SPPFLite(nn.Module):
    """Lightweight Fast Spatial Pyramid Pooling on pruned P5 with stateless eval pooling."""

    def __init__(self, c_in: int, c_out: int, k: int = 5):
        super().__init__()
        self.k = int(k)
        c_mid = max(16, c_in // 2)
        self.conv_a = ConvBNSiLU(c_in, c_mid, k=1)
        self.conv_b = ConvBNSiLU(c_mid * 4, c_out, k=1)
        self.pool = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_a(x)
        if (not self.training) and self.k == 5 and (not torch.onnx.is_in_onnx_export()):
            # Bit-exact 5x5 MaxPool decomposition into two 3x3 stride-1 pools -> avoids slow CPU max_pool2d_with_indices int64 allocs
            y1 = F.max_pool2d(F.max_pool2d(x, 3, 1, 1), 3, 1, 1)
            y2 = F.max_pool2d(F.max_pool2d(y1, 3, 1, 1), 3, 1, 1)
            y3 = F.max_pool2d(F.max_pool2d(y2, 3, 1, 1), 3, 1, 1)
        else:
            y1 = self.pool(x)
            y2 = self.pool(y1)
            y3 = self.pool(y2)
        return self.conv_b(torch.cat([x, y1, y2, y3], dim=1))

    def fuse(self) -> None:
        self.conv_a.fuse()
        self.conv_b.fuse()


class SPDConvP2ToP3(nn.Module):
    """
    Lossless 2x2 Space-to-Depth projection from H/4 (P2) to H/8 (P3).
    Preserves 100% of sub-pixel detail for <32x32 px small objects with zero 3x3 conv on H/4.
    """

    def __init__(self, c_s2: int, c_p3: int):
        super().__init__()
        self.proj = ConvBNSiLU(c_s2 * 4, c_p3, k=1, s=1, act=True)

    def forward(self, s2: torch.Tensor) -> torch.Tensor:
        b, c, h, w = s2.shape
        h2, w2 = h // 2, w // 2
        if h % 2 != 0 or w % 2 != 0:
            s2 = s2[:, :, : h2 * 2, : w2 * 2]
        x = s2.reshape(b, c, h2, 2, w2, 2).permute(0, 1, 3, 5, 2, 4).reshape(b, c * 4, h2, w2)
        return self.proj(x)

    def fuse(self) -> None:
        self.proj.fuse()


class DWRepBlock(nn.Module):
    """
    CPU-First Depthwise-Separable RepConv block:
      - Training: multi-branch Depthwise RepConv (3x3 + 1x1 + Identity BN) + Pointwise 1x1 ConvBNSiLU
      - Inference: single fused 3x3 Depthwise Conv + 1x1 Pointwise Conv (~5-8x lower CPU MACs than dense 3x3)
    """

    def __init__(self, c_in: int, c_out: int, stride: int = 1):
        super().__init__()
        self.dw = RepConv(c_in, c_in, stride=stride, groups=c_in, act=True)
        self.pw = ConvBNSiLU(c_in, c_out, k=1, s=1, act=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pw(self.dw(x))

    def fuse(self) -> None:
        self.dw.fuse()
        self.pw.fuse()


class STVBiFPNLite(nn.Module):
    """
    Pruned-P5 Agricultural Small-Object Neck (P3 / P4 / P5 + optional P2->P3 edge/SPD residual).
    Supports pre-folded scalar fusion weights (zero extra buffer allocs on CPU) and optional
    CPU-first DWRepBlock neck smoothing (lite_neck=True) + lossless SPD-Conv P2->P3 (p2_spd=True).
    """

    def __init__(
        self,
        in_channels: Tuple[int, int, int],  # (C3, C4, C5)
        c_s2: Optional[int] = None,         # optional P2 edge injection into P3
        p2_spd: bool = False,
        lite_neck: bool = False,
    ):
        super().__init__()
        c3, c4, c5 = in_channels
        self.c3, self.c4, self.c5 = c3, c4, c5
        self.p2_spd = bool(p2_spd)
        self.lite_neck = bool(lite_neck)

        # Optional P2->P3 high-frequency injection (lossless SPD-Conv or stride-2 3x3 RepConv)
        if c_s2 is not None:
            self.p2_to_p3: Optional[nn.Module] = (
                SPDConvP2ToP3(c_s2, c3) if self.p2_spd else RepConv(c_s2, c3, stride=2)
            )
        else:
            self.p2_to_p3 = None

        smooth_cls = DWRepBlock if self.lite_neck else RepConv

        # Top-down pathway: P5 -> P4 -> P3
        self.up_p5_to_p4 = ConvBNSiLU(c5, c4, k=1)
        self.td_p4 = smooth_cls(c4, c4, stride=1)

        self.up_p4_to_p3 = ConvBNSiLU(c4, c3, k=1)
        self.td_p3 = smooth_cls(c3, c3, stride=1)

        # Bottom-up pathway: P3 -> P4 -> P5
        self.down_p3_to_p4 = DWRepBlock(c3, c4, stride=2) if self.lite_neck else RepConv(c3, c4, stride=2)
        self.bu_p4 = smooth_cls(c4, c4, stride=1)

        self.down_p4_to_p5 = DWRepBlock(c4, c5, stride=2) if self.lite_neck else RepConv(c4, c5, stride=2)
        self.bu_p5 = smooth_cls(c5, c5, stride=1)

        # Fast-normalized learnable fusion weights (BiFPN style, scalar per branch)
        self.w_td4 = nn.Parameter(torch.ones(2, dtype=torch.float32))
        self.w_td3 = nn.Parameter(torch.ones(3 if c_s2 is not None else 2, dtype=torch.float32))
        self.w_bu4 = nn.Parameter(torch.ones(3, dtype=torch.float32))
        self.w_bu5 = nn.Parameter(torch.ones(2, dtype=torch.float32))

        # Pre-folded Python float weights populated by fuse()
        self._fw_td4: Optional[Tuple[float, ...]] = None
        self._fw_td3: Optional[Tuple[float, ...]] = None
        self._fw_bu4: Optional[Tuple[float, ...]] = None
        self._fw_bu5: Optional[Tuple[float, ...]] = None

    @staticmethod
    def _norm_w(w: torch.Tensor) -> torch.Tensor:
        rw = F.relu(w)
        return rw / (rw.sum() + 1e-4)

    def forward(
        self,
        s3: torch.Tensor,
        s4: torch.Tensor,
        s5: torch.Tensor,
        s2: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        use_inplace = (not self.training) and (self._fw_td4 is not None) and (not torch.onnx.is_in_onnx_export())

        # Top-down P5 -> P4
        p5_up = F.interpolate(self.up_p5_to_p4(s5), size=s4.shape[-2:], mode="nearest")
        if self._fw_td4 is not None:
            w4_0, w4_1 = self._fw_td4[0], self._fw_td4[1]
            if use_inplace:
                p4_sum = p5_up.mul(w4_1).add_(s4, alpha=w4_0)
            else:
                p4_sum = s4 * w4_0 + p5_up * w4_1
        else:
            w4 = self._norm_w(self.w_td4)
            p4_sum = w4[0] * s4 + w4[1] * p5_up
        p4_td = self.td_p4(p4_sum)

        # Top-down P4 -> P3 (+ optional P2 high-res edge/SPD map)
        p4_up = F.interpolate(self.up_p4_to_p3(p4_td), size=s3.shape[-2:], mode="nearest")
        if self._fw_td3 is not None:
            if self.p2_to_p3 is not None and s2 is not None:
                w3_0, w3_1, w3_2 = self._fw_td3[0], self._fw_td3[1], self._fw_td3[2]
                p2_feat = self.p2_to_p3(s2)
                if use_inplace:
                    p3_fused = p2_feat.mul_(w3_2).add_(p4_up, alpha=w3_1).add_(s3, alpha=w3_0)
                else:
                    p3_fused = s3 * w3_0 + p4_up * w3_1 + p2_feat * w3_2
            else:
                w3_0, w3_1 = self._fw_td3[0], self._fw_td3[1]
                p3_fused = p4_up.mul(w3_1).add_(s3, alpha=w3_0) if use_inplace else (s3 * w3_0 + p4_up * w3_1)
        else:
            w3 = self._norm_w(self.w_td3)
            if self.p2_to_p3 is not None and s2 is not None:
                p3_fused = w3[0] * s3 + w3[1] * p4_up + w3[2] * self.p2_to_p3(s2)
            else:
                p3_fused = w3[0] * s3 + w3[1] * p4_up
        p3_out = self.td_p3(p3_fused)

        # Bottom-up P3 -> P4
        p3_dn = self.down_p3_to_p4(p3_out)
        if self._fw_bu4 is not None:
            wb4_0, wb4_1, wb4_2 = self._fw_bu4[0], self._fw_bu4[1], self._fw_bu4[2]
            if use_inplace:
                p4_bu_in = p3_dn.mul_(wb4_2).add_(p4_td, alpha=wb4_1).add_(s4, alpha=wb4_0)
            else:
                p4_bu_in = s4 * wb4_0 + p4_td * wb4_1 + p3_dn * wb4_2
        else:
            wb4 = self._norm_w(self.w_bu4)
            p4_bu_in = wb4[0] * s4 + wb4[1] * p4_td + wb4[2] * p3_dn
        p4_out = self.bu_p4(p4_bu_in)

        # Bottom-up P4 -> P5
        p4_dn = self.down_p4_to_p5(p4_out)
        if self._fw_bu5 is not None:
            wb5_0, wb5_1 = self._fw_bu5[0], self._fw_bu5[1]
            p5_bu_in = p4_dn.mul_(wb5_1).add_(s5, alpha=wb5_0) if use_inplace else (s5 * wb5_0 + p4_dn * wb5_1)
        else:
            wb5 = self._norm_w(self.w_bu5)
            p5_bu_in = wb5[0] * s5 + wb5[1] * p4_dn
        p5_out = self.bu_p5(p5_bu_in)

        return p3_out, p4_out, p5_out

    @torch.no_grad()
    def fuse(self) -> None:
        if self.p2_to_p3 is not None and hasattr(self.p2_to_p3, "fuse"):
            self.p2_to_p3.fuse()
        self.up_p5_to_p4.fuse()
        self.td_p4.fuse()
        self.up_p4_to_p3.fuse()
        self.td_p3.fuse()
        self.down_p3_to_p4.fuse()
        self.bu_p4.fuse()
        self.down_p4_to_p5.fuse()
        self.bu_p5.fuse()
        self._fw_td4 = tuple(float(v) for v in self._norm_w(self.w_td4.detach().float()).cpu().tolist())
        self._fw_td3 = tuple(float(v) for v in self._norm_w(self.w_td3.detach().float()).cpu().tolist())
        self._fw_bu4 = tuple(float(v) for v in self._norm_w(self.w_bu4.detach().float()).cpu().tolist())
        self._fw_bu5 = tuple(float(v) for v in self._norm_w(self.w_bu5.detach().float()).cpu().tolist())
