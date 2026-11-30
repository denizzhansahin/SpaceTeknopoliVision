"""
STV-BiFPN-Neck: Weighted Bidirectional Feature Pyramid Network.

Section 3.5: Fast-normalized bidirectional multi-scale fusion across
S3 (1/8), S4 (1/16), and S5 (1/32) -> P3, P4, P5 with learnable positive weights.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from stv_net.modules.grds import GRDSBlock, STVDownsample, _fuse_dw_conv_bn


class FastNormalizedFusion(nn.Module):
    """
    Fast normalized fusion layer with learnable positive weights:
    w_i = ReLU(omega_i) >= 0
    Output = sum(w_i * F_i) / (sum(w_i) + eps)
    """
    def __init__(self, num_inputs: int, eps: float = 1e-4):
        super().__init__()
        self.num_inputs = num_inputs
        self.eps = eps
        # Initialized to equal positive weights (1.0)
        self.weights = nn.Parameter(torch.ones(num_inputs, dtype=torch.float32))

    def forward(self, inputs: list[torch.Tensor]) -> torch.Tensor:
        w = F.relu(self.weights)
        w_sum = w.sum() + self.eps

        out = 0.0
        for i, feat in enumerate(inputs):
            out = out + (w[i] / w_sum) * feat
        return out


class STVBiFPN(nn.Module):
    """
    Bidirectional Feature Pyramid Network (BiFPN).
    Fuses {S3, S4, S5} -> {P3, P4, P5} with C_neck channels.
    """
    def __init__(self, in_channels_list: list[int], neck_channels: int = 64):
        super().__init__()
        c3, c4, c5 = in_channels_list
        self.neck_channels = neck_channels

        # 1x1 Lateral Convolutions to equalize channels to neck_channels
        self.lat_s3 = nn.Conv2d(c3, neck_channels, kernel_size=1, bias=False)
        self.bn_s3 = nn.BatchNorm2d(neck_channels)

        self.lat_s4 = nn.Conv2d(c4, neck_channels, kernel_size=1, bias=False)
        self.bn_s4 = nn.BatchNorm2d(neck_channels)

        self.lat_s5 = nn.Conv2d(c5, neck_channels, kernel_size=1, bias=False)
        self.bn_s5 = nn.BatchNorm2d(neck_channels)

        # Top-Down Fusion weights and GRDS processing blocks
        self.fuse_p4_td = FastNormalizedFusion(num_inputs=2)
        self.grds_p4_td = GRDSBlock(neck_channels)

        self.fuse_p3_out = FastNormalizedFusion(num_inputs=2)
        self.grds_p3_out = GRDSBlock(neck_channels)

        # Bottom-Up Fusion weights and GRDS processing blocks
        self.down_p3_to_p4 = STVDownsample(neck_channels, neck_channels)
        self.fuse_p4_out = FastNormalizedFusion(num_inputs=3)
        self.grds_p4_out = GRDSBlock(neck_channels)

        self.down_p4_to_p5 = STVDownsample(neck_channels, neck_channels)
        self.fuse_p5_out = FastNormalizedFusion(num_inputs=2)
        self.grds_p5_out = GRDSBlock(neck_channels)

    def forward(self, s3: torch.Tensor, s4: torch.Tensor, s5: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Lateral projections: [B, C_neck, H_i, W_i]
        s3_t = self.lat_s3(s3)
        s3_tilde = F.silu(self.bn_s3(s3_t) if self.bn_s3 is not None else s3_t)
        s4_t = self.lat_s4(s4)
        s4_tilde = F.silu(self.bn_s4(s4_t) if self.bn_s4 is not None else s4_t)
        s5_t = self.lat_s5(s5)
        s5_tilde = F.silu(self.bn_s5(s5_t) if self.bn_s5 is not None else s5_t)

        # 1. Top-Down Pathway
        # S5 upsampled to match S4 spatial resolution
        s5_up = F.interpolate(s5_tilde, size=s4_tilde.shape[-2:], mode="nearest")
        p4_td = self.grds_p4_td(self.fuse_p4_td([s4_tilde, s5_up]))

        # P4_td upsampled to match S3 spatial resolution
        p4_up = F.interpolate(p4_td, size=s3_tilde.shape[-2:], mode="nearest")
        p3_out = self.grds_p3_out(self.fuse_p3_out([s3_tilde, p4_up]))

        # 2. Bottom-Up Pathway (with residual cross-scale shortcuts)
        p3_down = self.down_p3_to_p4(p3_out)
        p4_out = self.grds_p4_out(self.fuse_p4_out([s4_tilde, p4_td, p3_down]))

        p4_down = self.down_p4_to_p5(p4_out)
        p5_out = self.grds_p5_out(self.fuse_p5_out([s5_tilde, p4_down]))

        return p3_out, p4_out, p5_out

    def fuse_for_inference(self, fuse_bn: bool = True):
        """Fuses all GRDS blocks, lateral Conv+BN layers, and downsamplers in the BiFPN neck."""
        self.grds_p4_td.fuse_reparam(fuse_bn=fuse_bn)
        self.grds_p3_out.fuse_reparam(fuse_bn=fuse_bn)
        self.grds_p4_out.fuse_reparam(fuse_bn=fuse_bn)
        self.grds_p5_out.fuse_reparam(fuse_bn=fuse_bn)
        if fuse_bn:
            self.down_p3_to_p4.fuse_reparam()
            self.down_p4_to_p5.fuse_reparam()
            with torch.no_grad():
                for lat_name, bn_name in [("lat_s3", "bn_s3"), ("lat_s4", "bn_s4"), ("lat_s5", "bn_s5")]:
                    conv = getattr(self, lat_name, None)
                    bn = getattr(self, bn_name, None)
                    if conv is not None and bn is not None:
                        w_f, b_f = _fuse_dw_conv_bn(conv, bn)
                        fused = nn.Conv2d(
                            conv.in_channels, conv.out_channels, kernel_size=1, bias=True
                        ).to(device=w_f.device, dtype=w_f.dtype)
                        fused.weight.copy_(w_f)
                        fused.bias.copy_(b_f)
                        setattr(self, lat_name, fused)
                        setattr(self, bn_name, None)
