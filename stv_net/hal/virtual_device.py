"""
SpaceTeknopoliVision - Virtual Device Sandbox (VirtualBox-Style OS PID & Metal Hardware Limiter)

Simulates a dedicated embedded hardware device with fixed physical memory (e.g. 3.0 GB).
Hides host RAM from Python and PyTorch runtimes, enforcing VirtualBox-like hardware boundaries.
"""

import os
import sys
from typing import Optional
from collections import namedtuple

svmem = namedtuple('svmem', ['total', 'available', 'percent', 'used', 'free'])


class VirtualDeviceSandbox:
    _instance: Optional["VirtualDeviceSandbox"] = None
    _orig_vmem = None
    _orig_sysconf = None

    def __init__(self, capacity_gb: float = 3.0):
        self.capacity_gb = float(capacity_gb)
        self.capacity_bytes = int(self.capacity_gb * (1024**3))
        self.pid = os.getpid()
        self.active = False

    @classmethod
    def preload_environment(cls, capacity_gb: float = 3.0) -> None:
        """
        Called at the very top of CLI execution before 'import torch' to ensure
        C++ MPS and runtime allocators boot with strict memory bounds.

        NOTE: PYTORCH_MPS_HIGH_WATERMARK_RATIO is deliberately left at PyTorch's
        default (1.7). Forcing it to 0.0 disables the allocator's reuse policy,
        so every step re-requests fresh Metal buffers from the driver. On Apple
        Silicon the unified heap then fragments and phys_footprint (RAM) creeps
        upward epoch after epoch — the exact leak signature observed in training.
        """
        os.environ["STV_VIRTUAL_DEVICE_CAPACITY_GB"] = f"{capacity_gb:.2f}"

        cap_bytes = int(capacity_gb * (1024**3))

        # 1. POSIX PID-Level Resource Limits
        try:
            import resource
            if hasattr(resource, "RLIMIT_DATA"):
                resource.setrlimit(resource.RLIMIT_DATA, (cap_bytes, cap_bytes))
            if hasattr(resource, "RLIMIT_RSS"):
                resource.setrlimit(resource.RLIMIT_RSS, (cap_bytes, cap_bytes))
        except Exception:
            pass

        # 2. Intercept psutil.virtual_memory
        try:
            import psutil
            if cls._orig_vmem is None:
                cls._orig_vmem = psutil.virtual_memory

            def virtual_vmem():
                proc = psutil.Process()
                used = proc.memory_info().rss
                available = max(0, cap_bytes - used)
                percent = round((used / cap_bytes) * 100.0, 1)
                return svmem(cap_bytes, available, percent, used, available)

            psutil.virtual_memory = virtual_vmem
        except Exception:
            pass

        # 3. Intercept os.sysconf
        if hasattr(os, "sysconf"):
            if cls._orig_sysconf is None:
                cls._orig_sysconf = os.sysconf
            page_size = cls._orig_sysconf("SC_PAGE_SIZE") if "SC_PAGE_SIZE" in os.sysconf_names else 4096

            def virtual_sysconf(name):
                if name == "SC_PHYS_PAGES":
                    return int(cap_bytes // page_size)
                return cls._orig_sysconf(name)

            os.sysconf = virtual_sysconf

    def activate(self) -> None:
        if self.active:
            return
        self.preload_environment(self.capacity_gb)
        self.active = True
        print(
            f"[Virtual Device] OS PID Virtualization Active (PID: {self.pid})\n"
            f" -> Emulated Hardware RAM: {self.capacity_gb:.2f} GB (Host RAM hidden)\n"
            f" -> Hardware Sandbox Boundary Enforced."
        )

    def apply_hardware_fraction(self, torch_module) -> None:
        """
        Called once PyTorch is imported to strictly bind Apple Silicon Metal/MPS memory allocator.
        The MPS allocator gets its hardware budget scaled dynamically with device capacity.
        Reserves adequate headroom for host memory (Python, DataLoader, runtime structures),
        and scales MPS allocation limit proportionally to prevent artificial OOM on larger ceilings.
        """
        self.activate()
        if hasattr(torch_module, "mps") and hasattr(torch_module.mps, "set_per_process_memory_fraction"):
            try:
                # Dynamic MPS scaling based on device capacity
                if self.capacity_gb <= 3.2:
                    mps_ratio = 0.55
                elif self.capacity_gb <= 5.0:
                    mps_ratio = 0.70
                else:
                    mps_ratio = 0.75

                mps_cap_bytes = int(self.capacity_bytes * mps_ratio)

                # Denominator: PyTorch's own recommended max, else host total memory
                real_total_bytes = 16 * (1024**3)
                if hasattr(torch_module.mps, "recommended_max_memory"):
                    try:
                        rec = torch_module.mps.recommended_max_memory()
                        if rec and rec > 0:
                            real_total_bytes = int(rec)
                    except Exception:
                        pass
                elif self._orig_vmem is not None:
                    try:
                        real_total_bytes = self._orig_vmem().total
                    except Exception:
                        pass

                fraction = min(1.0, max(0.05, mps_cap_bytes / float(max(real_total_bytes, mps_cap_bytes))))
                torch_module.mps.set_per_process_memory_fraction(fraction)
                print(
                    f"[Virtual Device] Metal/MPS Hardware Fraction Locked to: {fraction:.4f} "
                    f"(allocator cap {mps_cap_bytes / (1024**3):.2f} GB / device {self.capacity_gb:.2f} GB)"
                )
            except Exception as e:
                print(f"[Virtual Device Notice] MPS fraction set notice: {e}")

    @classmethod
    def get_or_create(cls, capacity_gb: float = 3.0) -> "VirtualDeviceSandbox":
        if cls._instance is None:
            cls._instance = cls(capacity_gb=capacity_gb)
            cls._instance.activate()
        else:
            cls._instance.capacity_gb = float(capacity_gb)
            cls._instance.capacity_bytes = int(capacity_gb * (1024**3))
        return cls._instance
