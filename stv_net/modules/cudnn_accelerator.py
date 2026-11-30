# stv_net/modules/cudnn_accelerator.py
"""
SpaceTeknopoliVision (STV) - Nvidia CUDA & CuDNN Acceleration Manager.
Controls TF32 Tensor Core precision, cuDNN auto-tuner benchmark modes,
and low-overhead execution optimizations.
"""

import os
from typing import Dict, Any, Optional
import torch


def enable_cudnn_benchmarking(
    deterministic: bool = False,
    allow_tf32: bool = True
) -> Dict[str, Any]:
    """
    Configures PyTorch CUDA & cuDNN backends for maximum hardware throughput.
    Enables TensorFloat-32 (TF32) for Ampere/Ada/Hopper GPUs and cuDNN heuristic search.
    """
    stats = {
        "cuda_available": torch.cuda.is_available(),
        "device_name": None,
        "cudnn_version": None,
        "cudnn_benchmark": False,
        "allow_tf32": False
    }

    if torch.cuda.is_available():
        stats["device_name"] = torch.cuda.get_device_name(0)
        stats["cudnn_version"] = torch.backends.cudnn.version()

        # 1. cuDNN Benchmark Mode: Finds optimal convolution algorithm per input resolution
        torch.backends.cudnn.benchmark = not deterministic
        torch.backends.cudnn.deterministic = deterministic
        stats["cudnn_benchmark"] = torch.backends.cudnn.benchmark

        # 2. Tensor Core Precision (TF32 on Ampere+ architectures)
        if hasattr(torch.backends.cuda.matmul, "allow_tf32"):
            torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        if hasattr(torch.backends.cudnn, "allow_tf32"):
            torch.backends.cudnn.allow_tf32 = allow_tf32
        stats["allow_tf32"] = allow_tf32

    return stats


class STVCuDNNAccelerator:
    """
    Context manager and configuration facilitator for Nvidia CUDA & CuDNN execution.
    """

    def __init__(
        self,
        deterministic: bool = False,
        allow_tf32: bool = True,
        enable_cudnn_benchmark: bool = True
    ):
        self.deterministic = deterministic
        self.allow_tf32 = allow_tf32
        self.enable_cudnn_benchmark = enable_cudnn_benchmark
        self._prev_benchmark = None
        self._prev_deterministic = None
        self._prev_tf32_matmul = None
        self._prev_tf32_cudnn = None

    def __enter__(self):
        if torch.cuda.is_available():
            self._prev_benchmark = torch.backends.cudnn.benchmark
            self._prev_deterministic = torch.backends.cudnn.deterministic
            torch.backends.cudnn.benchmark = self.enable_cudnn_benchmark
            torch.backends.cudnn.deterministic = self.deterministic

            if hasattr(torch.backends.cuda.matmul, "allow_tf32"):
                self._prev_tf32_matmul = torch.backends.cuda.matmul.allow_tf32
                torch.backends.cuda.matmul.allow_tf32 = self.allow_tf32
            if hasattr(torch.backends.cudnn, "allow_tf32"):
                self._prev_tf32_cudnn = torch.backends.cudnn.allow_tf32
                torch.backends.cudnn.allow_tf32 = self.allow_tf32
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if torch.cuda.is_available():
            if self._prev_benchmark is not None:
                torch.backends.cudnn.benchmark = self._prev_benchmark
            if self._prev_deterministic is not None:
                torch.backends.cudnn.deterministic = self._prev_deterministic
            if self._prev_tf32_matmul is not None and hasattr(torch.backends.cuda.matmul, "allow_tf32"):
                torch.backends.cuda.matmul.allow_tf32 = self._prev_tf32_matmul
            if self._prev_tf32_cudnn is not None and hasattr(torch.backends.cudnn, "allow_tf32"):
                torch.backends.cudnn.allow_tf32 = self._prev_tf32_cudnn

    @staticmethod
    def get_acceleration_profile() -> Dict[str, Any]:
        """
        Returns hardware acceleration status across CUDA, MPS (Apple Silicon), or CPU.
        """
        if torch.cuda.is_available():
            device_prop = torch.cuda.get_device_properties(0)
            return {
                "backend": "CUDA",
                "device": device_prop.name,
                "compute_capability": f"{device_prop.major}.{device_prop.minor}",
                "total_memory_gb": device_prop.total_memory / (1024 ** 3),
                "cudnn_version": torch.backends.cudnn.version(),
                "cudnn_benchmark": torch.backends.cudnn.benchmark,
                "tf32_enabled": getattr(torch.backends.cuda.matmul, "allow_tf32", False)
            }
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return {
                "backend": "MPS",
                "device": "Apple Silicon Unified Memory",
                "metal_acceleration": True
            }
        else:
            return {
                "backend": "CPU",
                "simd_threads": torch.get_num_threads()
            }
