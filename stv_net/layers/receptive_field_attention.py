import torch
import torch.nn as nn
import torch.nn.functional as F


class CoordinateAttention2d(nn.Module):
    """
    2D Coordinate Attention (CA):
    Captures long-range dependencies along one spatial direction while preserving
    precise positional information along the other.
    
    Replaces 2D Global Average Pooling with two 1D direction-aware strip poolings:
    Horizontal pooling: Z^h(h) = (1 / W) * sum_w X(h, w)
    Vertical pooling:   Z^w(w) = (1 / H) * sum_h X(h, w)
    
    Applies shared non-linear transformation and produces channel-position modulation:
    Y = X * Sigmoid(F_h) * Sigmoid(F_w)
    """

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        reduced_channels = max(8, channels // reduction)

        self.conv1 = nn.Conv2d(channels, reduced_channels, kernel_size=1, stride=1, bias=False)
        self.bn1 = nn.BatchNorm2d(reduced_channels)
        self.act = nn.SiLU(inplace=True)

        self.conv_h = nn.Conv2d(reduced_channels, channels, kernel_size=1, stride=1, bias=True)
        self.conv_w = nn.Conv2d(reduced_channels, channels, kernel_size=1, stride=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape

        # 1. 1D directional strip pooling
        # x_h: (B, C, H, 1)
        x_h = F.adaptive_avg_pool2d(x, (H, 1))
        # x_w: (B, C, 1, W) -> permute to (B, C, W, 1) for concatenation
        x_w = F.adaptive_avg_pool2d(x, (1, W)).permute(0, 1, 3, 2)

        # 2. Joint spatial coordinate encoding
        # y: (B, C, H + W, 1)
        y = torch.cat([x_h, x_w], dim=2)
        y = self.act(self.bn1(self.conv1(y)))

        # 3. Split back along H and W
        f_h, f_w = torch.split(y, [H, W], dim=2)
        f_w = f_w.permute(0, 1, 3, 2) # (B, C_reduced, 1, W)

        # 4. Generate attention weights
        a_h = torch.sigmoid(self.conv_h(f_h)) # (B, C, H, 1)
        a_w = torch.sigmoid(self.conv_w(f_w)) # (B, C, 1, W)

        return x * a_h * a_w


class ReceptiveFieldBlock(nn.Module):
    """
    Receptive Field Block (RFB):
    Mimics human visual cortex receptive field eccentricity (expanding from fovea to periphery)
    using multi-branch dilated convolutions with varying rates (r = 1, 3, 5).
    Enhances multi-scale feature discriminability for small, medium, and large targets.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        scale: float = 0.1,
    ) -> None:
        super().__init__()
        self.scale = scale
        inter_channels = max(1, in_channels // 4)

        # Branch 0: 1x1 conv
        self.branch0 = nn.Sequential(
            nn.Conv2d(in_channels, inter_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(inter_channels),
            nn.SiLU(inplace=True),
        )

        # Branch 1: 1x1 conv -> 3x3 conv (dilation rate 1)
        self.branch1 = nn.Sequential(
            nn.Conv2d(in_channels, inter_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(inter_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(inter_channels, inter_channels, kernel_size=3, padding=1, dilation=1, bias=False),
            nn.BatchNorm2d(inter_channels),
            nn.SiLU(inplace=True),
        )

        # Branch 2: 1x1 conv -> 3x3 conv (dilation rate 3)
        self.branch2 = nn.Sequential(
            nn.Conv2d(in_channels, inter_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(inter_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(inter_channels, inter_channels, kernel_size=3, padding=3, dilation=3, bias=False),
            nn.BatchNorm2d(inter_channels),
            nn.SiLU(inplace=True),
        )

        # Branch 3: 1x1 conv -> 3x3 conv (dilation rate 5)
        self.branch3 = nn.Sequential(
            nn.Conv2d(in_channels, inter_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(inter_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(inter_channels, inter_channels, kernel_size=3, padding=5, dilation=5, bias=False),
            nn.BatchNorm2d(inter_channels),
            nn.SiLU(inplace=True),
        )

        self.conv_concat = nn.Sequential(
            nn.Conv2d(inter_channels * 4, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )

        # Shortcut projection if in_channels != out_channels
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b0 = self.branch0(x)
        b1 = self.branch1(x)
        b2 = self.branch2(x)
        b3 = self.branch3(x)

        concat_features = torch.cat([b0, b1, b2, b3], dim=1)
        out = self.conv_concat(concat_features)
        residual = self.shortcut(x)

        return self.act(residual + self.scale * out)
