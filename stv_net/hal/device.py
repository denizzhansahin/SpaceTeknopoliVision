# stv_net/hal/device.py
"""
SpaceTeknopoliVision - Python Hardware Abstraction Layer Device Query.
"""

from typing import Dict, Any
import platform
import torch


def select_optimal_device() -> torch.device:
    """
    Selects the optimal hardware device:
    1. CUDA (NVIDIA GPU)
    2. MPS (Apple Silicon Metal Performance Shaders)
    3. CPU (Host SIMD)
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")


def get_device_info() -> Dict[str, Any]:
    """
    Returns diagnostic information about host system hardware and available accelerators.
    """
    dev = select_optimal_device()
    info = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "optimal_device": str(dev),
        "cuda_available": torch.cuda.is_available(),
        "mps_available": torch.backends.mps.is_available()
    }

    if torch.cuda.is_available():
        info["cuda_device_name"] = torch.cuda.get_device_name(0)
        info["cuda_device_count"] = torch.cuda.device_count()
        info["cuda_capability"] = torch.cuda.get_device_capability(0)

    if torch.backends.mps.is_available():
        info["metal_backend"] = "Apple Silicon MPS (Metal Performance Shaders)"

    return info
