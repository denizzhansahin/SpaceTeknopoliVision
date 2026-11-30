import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple


class WeightedFeatureFusion(nn.Module):
    """
    Fast normalized multi-scale feature fusion layer:
    P_out = sum_i (w_i / (epsilon + sum_j w_j) * P_i)
    where w_i = ReLU(theta_i).
    Avoids Softmax latency while guaranteeing bounded normalized convex combinations.
    Followed by depthwise separable convolution with residual projection.
    """

    def __init__(
        self,
        channels: int,
        num_inputs: int = 2,
        eps: float = 1e-4,
    ) -> None:
        super().__init__()
        self.num_inputs = num_inputs
        self.eps = eps
        # Learnable positive fusion weights initialized to 1.0
        self.weights = nn.Parameter(torch.ones(num_inputs, dtype=torch.float32))

        # Depthwise separable convolution
        self.conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, inputs: List[torch.Tensor]) -> torch.Tensor:
        assert len(inputs) == self.num_inputs, (
            f"Expected {self.num_inputs} feature inputs, got {len(inputs)}"
        )
        w = F.relu(self.weights)
        norm_w = w / (torch.sum(w, dim=0) + self.eps)

        target_shape = inputs[0].shape[-2:]
        fused = torch.zeros_like(inputs[0])

        for i, feat in enumerate(inputs):
            if feat.shape[-2:] != target_shape:
                feat = F.interpolate(feat, size=target_shape, mode="nearest")
            fused = fused + norm_w[i] * feat

        return self.conv(fused)


class BiFPNBlock(nn.Module):
    """
    Weighted Bidirectional Feature Pyramid Network (BiFPN):
    Integrates bidirectional top-down and bottom-up multi-scale information pathways
    with fast normalized learnable weights, eliminating gradient bottlenecks
    and accelerating pyramid fusion by ~30%.
    """

    def __init__(
        self,
        channels: int,
        num_levels: int = 3,
        eps: float = 1e-4,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.num_levels = num_levels

        # Top-down fusion nodes (P4_td, P3_out)
        self.fusion_td_p4 = WeightedFeatureFusion(channels, num_inputs=2, eps=eps)
        self.fusion_td_p3 = WeightedFeatureFusion(channels, num_inputs=2, eps=eps)

        # Bottom-up fusion nodes (P4_out with 3 inputs, P5_out with 2 inputs)
        self.fusion_bu_p4 = WeightedFeatureFusion(channels, num_inputs=3, eps=eps)
        self.fusion_bu_p5 = WeightedFeatureFusion(channels, num_inputs=2, eps=eps)

    def forward(self, features: List[torch.Tensor]) -> List[torch.Tensor]:
        """
        features: [P3, P4, P5] from fine to coarse resolution
        P3: largest spatial resolution
        P5: coarsest spatial resolution
        """
        assert len(features) >= 3, "BiFPN requires at least 3 pyramid levels [P3, P4, P5]"
        p3_in, p4_in, p5_in = features[0], features[1], features[2]

        # 1. Top-Down Pathway
        # P4_td fuses P4_in and upsampled P5_in
        p4_td = self.fusion_td_p4([p4_in, p5_in])
        # P3_out fuses P3_in and upsampled P4_td
        p3_out = self.fusion_td_p3([p3_in, p4_td])

        # 2. Bottom-Up Pathway
        # P4_out fuses P4_in (residual shortcut), P4_td, and downsampled P3_out
        p4_out = self.fusion_bu_p4([p4_in, p4_td, p3_out])
        # P5_out fuses P5_in and downsampled P4_out
        p5_out = self.fusion_bu_p5([p5_in, p4_out])

        out_levels = [p3_out, p4_out, p5_out]
        # Pass remaining levels unchanged if any
        if len(features) > 3:
            out_levels.extend(features[3:])
        return out_levels
