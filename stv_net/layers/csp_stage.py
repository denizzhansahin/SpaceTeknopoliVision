import torch
import torch.nn as nn
from typing import Optional


class CSPBottleneck(nn.Module):
    """
    Standard residual bottleneck block with two convolutional layers
    and an optional identity shortcut connection.
    """

    def __init__(
        self,
        channels: int,
        shortcut: bool = True,
        expansion: float = 0.5,
    ) -> None:
        super().__init__()
        hidden_channels = max(1, int(channels * expansion))
        self.conv1 = nn.Sequential(
            nn.Conv2d(channels, hidden_channels, kernel_size=1, stride=1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.SiLU(inplace=True),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(hidden_channels, channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )
        self.use_shortcut = shortcut

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv2(self.conv1(x))
        if self.use_shortcut:
            return x + out
        return out


class CrossStagePartialBlock(nn.Module):
    """
    Cross-Stage Partial Block:
    Splits channel features into two paths:
    Path 1 passes through N residual bottleneck blocks.
    Path 2 bypasses directly as a cross-stage gradient highway.
    The two branches are concatenated and projected, reducing FLOPs by ~28%
    while enriching gradient propagation diversity.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_blocks: int = 2,
        shortcut: bool = True,
        expansion: float = 0.5,
    ) -> None:
        super().__init__()
        hidden_channels = max(1, int(out_channels * expansion))

        self.conv_split1 = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=1, stride=1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.SiLU(inplace=True),
        )
        self.conv_split2 = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=1, stride=1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.SiLU(inplace=True),
        )

        self.blocks = nn.Sequential(
            *[CSPBottleneck(hidden_channels, shortcut=shortcut, expansion=1.0) for _ in range(num_blocks)]
        )

        self.transition = nn.Sequential(
            nn.Conv2d(hidden_channels * 2, out_channels, kernel_size=1, stride=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        branch1 = self.blocks(self.conv_split1(x))
        branch2 = self.conv_split2(x)
        cat_features = torch.cat([branch1, branch2], dim=1)
        return self.transition(cat_features)


class STVCSPStage(nn.Module):
    """
    Full Stage combining an optional downsampling transition convolution
    with a Cross-Stage Partial Block.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_blocks: int = 2,
        downsample: bool = True,
    ) -> None:
        super().__init__()
        if downsample:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.SiLU(inplace=True),
            )
            csp_in = out_channels
        else:
            self.downsample = nn.Identity()
            csp_in = in_channels

        self.csp_block = CrossStagePartialBlock(
            in_channels=csp_in,
            out_channels=out_channels,
            num_blocks=num_blocks,
            shortcut=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.csp_block(self.downsample(x))
