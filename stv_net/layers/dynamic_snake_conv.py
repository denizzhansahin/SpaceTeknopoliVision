import torch
import torch.nn as nn
import torch.nn.functional as F


class DynamicSnakeConv2d(nn.Module):
    """
    Dynamic Snake Convolution (DSConv2d):
    Extracts elongated, curvilinear, and tubular structures (veins, cracks, roots)
    by adaptively deforming convolutional kernel coordinates along continuous serpentine paths.
    
    The offset field is constrained via tanh within [-1, 1] relative step increments,
    accumulated cumulatively along the kernel axis, and sampled using differentiable
    bilinear grid sampling.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 9,
        stride: int = 1,
        dilation: int = 1,
    ) -> None:
        super().__init__()
        assert kernel_size % 2 == 1, "Kernel size must be odd for symmetric snake convolution"
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.dilation = dilation

        # Offset predictor producing (x, y) relative differential steps for each kernel point
        self.offset_conv = nn.Conv2d(
            in_channels,
            2 * kernel_size,
            kernel_size=3,
            padding=1,
            bias=True,
        )
        # Initialize offsets to zero so initial behavior is standard 1D linear kernel
        nn.init.zeros_(self.offset_conv.weight)
        nn.init.zeros_(self.offset_conv.bias)

        # Kernel weights for combining sampled points
        self.weight = nn.Parameter(
            torch.empty(out_channels, in_channels, kernel_size)
        )
        self.bias = nn.Parameter(torch.empty(out_channels))
        nn.init.kaiming_uniform_(self.weight, a=1.0)
        nn.init.zeros_(self.bias)

        self.norm = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        half_k = self.kernel_size // 2

        # 1. Predict differential offsets in [-1.0, 1.0]
        # Shape: (B, 2 * kernel_size, H, W)
        raw_offsets = torch.tanh(self.offset_conv(x))
        delta_x = raw_offsets[:, 0::2, :, :] # (B, K, H, W)
        delta_y = raw_offsets[:, 1::2, :, :] # (B, K, H, W)

        # 2. Build canonical base coordinate grid
        # Normalized coordinates [-1, 1] for grid_sample
        grid_y, grid_x = torch.meshgrid(
            torch.linspace(-1.0, 1.0, H, device=x.device, dtype=x.dtype),
            torch.linspace(-1.0, 1.0, W, device=x.device, dtype=x.dtype),
            indexing="ij",
        )
        # (1, 1, H, W)
        base_x = grid_x.unsqueeze(0).unsqueeze(0)
        base_y = grid_y.unsqueeze(0).unsqueeze(0)

        step_x = 2.0 / max(1, W - 1) * self.dilation
        step_y = 2.0 / max(1, H - 1) * self.dilation

        # 3. Compute serpentine cumulative positions along kernel axis
        # For each offset point i in [-half_k, ... 0 ... half_k]:
        sampled_features = []
        for i in range(self.kernel_size):
            offset_idx = i - half_k
            # Cumulative deflection along serpentine spine
            dx = delta_x[:, i : i + 1, :, :] * step_x + (offset_idx * step_x)
            dy = delta_y[:, i : i + 1, :, :] * step_y

            cur_grid_x = base_x + dx
            cur_grid_y = base_y + dy

            # Stack into (B, H, W, 2)
            cur_grid = torch.stack([cur_grid_x.squeeze(1), cur_grid_y.squeeze(1)], dim=-1)

            # Sample with bilinear interpolation
            sampled_pt = F.grid_sample(
                x, cur_grid, mode="bilinear", padding_mode="zeros", align_corners=True
            ) # (B, C, H, W)
            sampled_features.append(sampled_pt)

        # Stack sampled points: (B, C, K, H, W)
        stacked = torch.stack(sampled_features, dim=2)

        # 4. Convolutional combination with learned kernel weights
        # weight shape: (out_channels, in_channels, kernel_size)
        # We can perform einsum or permute + conv:
        # B, C, K, H, W -> B, H, W, C, K
        out = torch.einsum("bckhw,ock->bohw", stacked, self.weight)
        out = out + self.bias.view(1, -1, 1, 1)

        if self.stride > 1:
            out = F.avg_pool2d(out, kernel_size=self.stride, stride=self.stride)

        return self.act(self.norm(out))
