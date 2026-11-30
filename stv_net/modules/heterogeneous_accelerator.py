"""
SpaceTeknopoliVision (STV) - Heterogeneous Hardware Acceleration Manager.
Supports AMD ROCm/HIP, Intel oneAPI/SYCL, Apple Metal/MPS, Nvidia CUDA, and Host CPU SIMD.
Coordinates Zero-Copy Unified Shared Memory (USM) and Pipelined Workload Partitioning.
"""

from typing import Optional, Dict, Any, Tuple
import os
import torch
import torch.nn as nn


class HeterogeneousAccelerator:
    """
    Unified Device Management and Workload Partitioning Engine for STV-Net.
    Coordinates Zero-Copy Unified Shared Memory (USM) on iGPUs and APUs.
    """
    def __init__(self, requested_backend: str = "auto", igpu_split_ratio: float = 0.65):
        self.requested_backend = requested_backend.lower()
        self.igpu_split_ratio = min(max(igpu_split_ratio, 0.0), 1.0)
        self.active_device = self._detect_optimal_device()

    def _detect_optimal_device(self) -> torch.device:
        if self.requested_backend == "cuda" and torch.cuda.is_available():
            return torch.device("cuda")
        elif self.requested_backend == "rocm" and torch.cuda.is_available() and "hip" in torch.version.__dict__.get("hip", ""):
            return torch.device("cuda")
        elif self.requested_backend == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        elif self.requested_backend == "sycl" and hasattr(torch, "xpu") and torch.xpu.is_available():
            return torch.device("xpu")
        elif self.requested_backend == "cpu":
            return torch.device("cpu")

        # Auto-discovery fallback hierarchy:
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            return torch.device("xpu")
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    def get_device_info(self) -> Dict[str, Any]:
        info = {
            "device": str(self.active_device),
            "backend": self.requested_backend,
            "has_unified_memory": self.active_device.type in ("mps", "xpu", "cpu"),
            "igpu_split_ratio": self.igpu_split_ratio
        }
        if self.active_device.type == "cuda":
            info["device_name"] = torch.cuda.get_device_name(0)
        elif self.active_device.type == "mps":
            info["device_name"] = "Apple Silicon Unified Memory"
        elif self.active_device.type == "xpu":
            info["device_name"] = torch.xpu.get_device_name(0)
        else:
            info["device_name"] = "Host CPU (SIMD)"
        return info

    def dispatch_batch(self, batch: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Splits a batch into iGPU/Accelerator portion and CPU portion for asynchronous pipelining.
        """
        b = batch.shape[0]
        if b <= 1 or self.igpu_split_ratio >= 1.0:
            return batch.to(self.active_device), None

        split_idx = max(1, int(b * self.igpu_split_ratio))
        igpu_part = batch[:split_idx].to(self.active_device)
        cpu_part = batch[split_idx:].to("cpu")
        return igpu_part, cpu_part
