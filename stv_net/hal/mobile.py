# stv_net/hal/mobile.py
"""
SpaceTeknopoliVision - Mobile Hardware Abstraction & Tensor Layout Utilities.
Handles:
1. NC4HW4 [N, C/4, H, W, 4] tensor packing for mobile GPUs (Adreno & Mali).
2. Mobile GPU architecture queries (Texture Processor, Subgroup width).
3. Dynamic class zero-padding to 4-channel vector boundaries.
"""

from typing import Dict, Any, Tuple
import torch
import torch.nn.functional as F


def nchw_to_nc4hw4(tensor: torch.Tensor) -> torch.Tensor:
    """
    Transforms [N, C, H, W] tensor into [N, ceil(C/4), H, W, 4] mobile layout.
    Pads channels with zeros if C is not a multiple of 4.
    """
    assert tensor.dim() == 4, f"Expected 4D NCHW tensor, got {tensor.shape}"
    N, C, H, W = tensor.shape
    c_pad = (4 - (C % 4)) % 4
    if c_pad > 0:
        tensor = F.pad(tensor, (0, 0, 0, 0, 0, c_pad), value=0.0)

    C_padded = C + c_pad
    C4 = C_padded // 4

    # [N, C4, 4, H, W] -> [N, C4, H, W, 4]
    t = tensor.view(N, C4, 4, H, W).permute(0, 1, 3, 4, 2).contiguous()
    return t


def nc4hw4_to_nchw(tensor: torch.Tensor, orig_channels: int) -> torch.Tensor:
    """
    Transforms [N, C4, H, W, 4] mobile tensor back into planar [N, C, H, W].
    Trims any padding beyond orig_channels.
    """
    assert tensor.dim() == 5 and tensor.shape[-1] == 4, f"Expected 5D NC4HW4 tensor, got {tensor.shape}"
    N, C4, H, W, _ = tensor.shape

    # [N, C4, H, W, 4] -> [N, C4, 4, H, W] -> [N, C4*4, H, W]
    t = tensor.permute(0, 1, 4, 2, 3).contiguous().view(N, C4 * 4, H, W)
    return t[:, :orig_channels, :, :].contiguous()


def get_mobile_architecture_info() -> Dict[str, Any]:
    """
    Returns mobile GPU capability profile and layout parameters.
    """
    return {
        "vector_pack_width": 4,
        "supported_layouts": ["NCHW", "NHWC", "NC4HW4"],
        "adreno_optimal_format": "Qualcomm Adreno TP VkImage (VK_FORMAT_R16G16B16A16_SFLOAT)",
        "mali_optimal_format": "ARM Mali 16-wide Subgroup f16vec4 SSBO",
        "gles32_texture_format": "GL_RGBA16F",
        "cache_line_alignment": 64
    }
