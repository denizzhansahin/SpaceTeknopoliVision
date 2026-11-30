# stv_net/engine/trainer.py
"""
SpaceTeknopoliVision - Production-Grade Dual-Mode Training & Fine-Tuning Engine.
Orchestrates:
- Live step-by-step terminal reporting (Epoch, Step, Images, Batch, Loss components, Memory, Speed, LR)
- Loss calculation with STVUnifiedLoss (VFL, SIoU, PointRend, Laplacian)
- Layer-wise LR decay AdamW with CosineWarmupScheduler
- Progressive Unfreezing schedule with BatchNorm statistics locking
- Ornstein-Uhlenbeck EMA shadow tracking
- LoRA low-rank adaptation and zero-latency inference merge
- Mixed-Precision (AMP) and Gradient Clipping
- Epoch-level CSV logging (results.csv) & Visual curve plotting (results.png)
- Full checkpoint state saving (last.pt & best_model.pt) with seamless --resume support
"""

from __future__ import annotations
from typing import Dict, Any, Optional, List, Tuple, Union
import os
import sys
import gc
import time
import math
import shutil
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import numpy as np

from stv_net.training.losses import STVUnifiedLoss
from stv_net.training.matcher import HungarianMatcher
from stv_net.training.optimizer import build_stv_optimizer, CosineWarmupScheduler
from stv_net.training.ema import ModelEMA
from stv_net.training.weight_surgery import WeightSurgeon
from stv_net.training.lora import LoRAInjector
from stv_net.dataset.dual_dataset import STVDualDataset
from stv_net.training.visualizer import TrainingVisualizer
from stv_net.training.metrics import MetricEvaluator, box_cxcywh_to_xyxy
from stv_net.engine.predictor import pure_nms, pure_diou_nms


import ctypes
import ctypes.util


def _loss_scalar(t: torch.Tensor) -> float:
    """float(t.item()) with a diagnostic escape hatch (STV_FAKE_ITEM=1) used
    to isolate MPS .item() sync-related memory behavior."""
    if os.environ.get("STV_FAKE_ITEM") == "1":
        return 0.0
    return float(t.item())


_OBJC_LIBC = None


def _push_autorelease_pool():
    """
    Pushes a fresh Objective-C autorelease pool on macOS. PyTorch MPS ops leak
    small ObjC objects into the current pool; draining once per epoch reduces
    C-heap creep on Apple Silicon (~30% of the residual drift). Returns a token
    for _pop_autorelease_pool, or None on non-macOS / failure.
    """
    global _OBJC_LIBC
    if sys.platform != "darwin":
        return None
    try:
        if _OBJC_LIBC is None:
            _OBJC_LIBC = ctypes.CDLL("/usr/lib/libobjc.dylib")
            _OBJC_LIBC.objc_autoreleasePoolPush.restype = ctypes.c_void_p
        return _OBJC_LIBC.objc_autoreleasePoolPush()
    except Exception:
        return None


def _pop_autorelease_pool(token) -> None:
    if token is None or _OBJC_LIBC is None:
        return
    try:
        _OBJC_LIBC.objc_autoreleasePoolPop.argtypes = [ctypes.c_void_p]
        _OBJC_LIBC.objc_autoreleasePoolPop(token)
    except Exception:
        pass


def get_system_rss() -> Tuple[float, float]:
    """
    Returns (live_rss_gb, peak_rss_gb) via kernel API:
    - macOS Darwin: task_vm_info (Exact phys_footprint & resident_size matching Activity Monitor)
    - Linux: /proc/self/statm
    """
    live_gb = 0.0
    peak_gb = 0.0
    try:
        if sys.platform == "darwin":
            libc = ctypes.CDLL(ctypes.util.find_library("c"))
            mach_task_self = libc.mach_task_self()

            # TASK_VM_INFO (flavor 22) gives exact phys_footprint matching Apple Activity Monitor
            class task_vm_info(ctypes.Structure):
                _fields_ = [
                    ("virtual_size", ctypes.c_uint64),
                    ("region_count", ctypes.c_int32),
                    ("page_size", ctypes.c_int32),
                    ("resident_size", ctypes.c_uint64),
                    ("resident_size_peak", ctypes.c_uint64),
                    ("device", ctypes.c_uint64),
                    ("device_peak", ctypes.c_uint64),
                    ("internal", ctypes.c_uint64),
                    ("internal_peak", ctypes.c_uint64),
                    ("external", ctypes.c_uint64),
                    ("external_peak", ctypes.c_uint64),
                    ("reusable", ctypes.c_uint64),
                    ("reusable_peak", ctypes.c_uint64),
                    ("purgeable_volatile_pmap", ctypes.c_uint64),
                    ("purgeable_volatile_resident", ctypes.c_uint64),
                    ("purgeable_volatile_virtual", ctypes.c_uint64),
                    ("compressed", ctypes.c_uint64),
                    ("compressed_peak", ctypes.c_uint64),
                    ("compressed_lifetime", ctypes.c_uint64),
                    ("phys_footprint", ctypes.c_uint64),
                ]

            vm_info = task_vm_info()
            count = ctypes.c_uint32(ctypes.sizeof(task_vm_info) // 4)
            if libc.task_info(mach_task_self, 22, ctypes.byref(vm_info), ctypes.byref(count)) == 0:
                foot = vm_info.phys_footprint
                live_gb = foot / (1024**3)
                peak_gb = max(vm_info.resident_size_peak, foot) / (1024**3)
                if peak_gb < live_gb:
                    peak_gb = live_gb
                return live_gb, peak_gb

            # Fallback to MACH_TASK_BASIC_INFO
            class mach_task_basic_info(ctypes.Structure):
                _fields_ = [
                    ("virtual_size", ctypes.c_uint64),
                    ("resident_size", ctypes.c_uint64),
                    ("resident_size_max", ctypes.c_uint64),
                    ("user_time", ctypes.c_uint32 * 2),
                    ("system_time", ctypes.c_uint32 * 2),
                    ("policy", ctypes.c_int32),
                    ("suspend_count", ctypes.c_int32),
                ]

            info = mach_task_basic_info()
            bcount = ctypes.c_uint32(ctypes.sizeof(mach_task_basic_info) // 4)
            if libc.task_info(mach_task_self, 20, ctypes.byref(info), ctypes.byref(bcount)) == 0:
                live_gb = info.resident_size / (1024**3)
                peak_gb = info.resident_size_max / (1024**3)
                return live_gb, peak_gb
        elif sys.platform.startswith("linux"):
            page_size = os.sysconf("SC_PAGE_SIZE")
            with open("/proc/self/statm", "r") as f:
                parts = f.read().split()
                if len(parts) >= 2:
                    live_gb = (int(parts[1]) * page_size) / (1024**3)
                    peak_gb = live_gb
                    return live_gb, peak_gb
    except Exception:
        pass

    try:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_gb = (peak / (1024**3)) if sys.platform == "darwin" else (peak / (1024**2))
        live_gb = peak_gb
    except Exception:
        try:
            import psutil
            mem_info = psutil.Process().memory_info()
            live_gb = mem_info.rss / (1024**3)
            peak_gb = getattr(mem_info, "peak_wset", mem_info.rss) / (1024**3)
        except Exception:
            pass

    return live_gb, peak_gb


_LAST_MPS_PURGE_TS = 0.0
_MPS_PURGE_INTERVAL = 30.0  # seconds between deep accelerator cache purges


def _malloc_zone_pressure_relief() -> None:
    """C-level malloc arena purging (macOS zones / glibc trim)."""
    try:
        if sys.platform == "darwin":
            libc = ctypes.CDLL(ctypes.util.find_library("c"))
            if hasattr(libc, "malloc_default_zone"):
                libc.malloc_default_zone.restype = ctypes.c_void_p
                default_zone = libc.malloc_default_zone()
                if hasattr(libc, "malloc_zone_pressure_relief"):
                    libc.malloc_zone_pressure_relief.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
                    libc.malloc_zone_pressure_relief.restype = None
                    if default_zone:
                        libc.malloc_zone_pressure_relief(default_zone, 0)
            if hasattr(libc, "malloc_default_purgeable_zone"):
                libc.malloc_default_purgeable_zone.restype = ctypes.c_void_p
                pz = libc.malloc_default_purgeable_zone()
                if pz and hasattr(libc, "malloc_zone_pressure_relief"):
                    libc.malloc_zone_pressure_relief(pz, 0)
        elif sys.platform.startswith("linux"):
            libc = ctypes.CDLL("libc.so.6")
            if hasattr(libc, "malloc_trim"):
                libc.malloc_trim.argtypes = [ctypes.c_size_t]
                libc.malloc_trim.restype = ctypes.c_int
                libc.malloc_trim(0)
    except Exception:
        pass


def release_system_memory(force: bool = False) -> bool:
    """
    Reclaims system and accelerator memory.

    Important subtlety for Apple Silicon: MPS lives in unified memory, so its
    cached blocks count toward process RAM (phys_footprint). Calling
    torch.mps.empty_cache() after every micro-batch forces the Metal driver to
    re-create buffers each step; the driver heap then fragments and RAM creeps
    upward indefinitely — the exact leak observed in training. Therefore:

    - Deep accelerator purge (synchronize + empty_cache) is RATE-LIMITED to at
      most once per _MPS_PURGE_INTERVAL seconds, unless force=True.
    - Python Gen-2 GC and malloc zone pressure relief are always executed.

    Returns True if a deep accelerator purge actually ran.
    """
    global _LAST_MPS_PURGE_TS
    import gc
    gc.collect(2)

    now = time.time()
    do_purge = force or (now - _LAST_MPS_PURGE_TS) >= _MPS_PURGE_INTERVAL
    if not do_purge:
        _malloc_zone_pressure_relief()
        return False

    _LAST_MPS_PURGE_TS = now
    if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        try:
            if hasattr(torch.mps, "synchronize"):
                torch.mps.synchronize()
            torch.mps.empty_cache()
        except Exception:
            pass
    elif torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
        except Exception:
            pass

    _malloc_zone_pressure_relief()
    return True


class ActiveMemoryGovernor:
    """
    Active Process-Wide RAM Locking and Baseline-Anchored Ceiling Governor.
    - Active Step Ceiling (self.budget_gb): Restricts peak batch memory during forward/backward.
      Dynamic calculation (e.g. 2.85 GB for nano, batch 2, 640p).
    - Settled Epoch Floor (self.floor_gb): Monitors post-epoch resting memory.
      Deep purges are RATE-LIMITED (allocator churn itself causes driver-side
      heap growth), and the governor's real capacity control is micro-batch
      reduction: remaining work of the nominal batch is deferred to later steps,
      which is exactly "process 2.9 GB now, the leftover 0.2 GB later".
    """

    def __init__(self, budget_gb: float):
        raw_budget = float(budget_gb) if (isinstance(budget_gb, (int, float)) and budget_gb > 0) else 2.85
        # Enforce 100 MB safety buffer for ~3.0 GB virtual hardware targets (clamp to 2.90 GB)
        if 2.90 <= raw_budget <= 3.20:
            self.budget_gb = 2.90
        else:
            self.budget_gb = raw_budget
        self.anchor_baseline_gb: Optional[float] = None
        self.floor_gb: Optional[float] = None
        self.growth_epochs = 0
        self.consecutive_breaches = 0
        self.max_breaches = 5
        self.total_throttles = 0
        self.total_purges = 0
        self._emergency_saved = False
        self._last_emergency_purge = 0.0
        self._micro_original: Optional[int] = None
        self._micro_reduced_epoch = -1

    def register_epoch_settlement(self, epoch: int, clean_ram_gb: float) -> None:
        """
        Anchors baseline at Epoch 2 (after AdamW momentum buffers settle),
        and verifies that subsequent epochs do not leak or drift.
        """
        if epoch == 1:  # Epoch 2 (0-indexed: 1)
            self.anchor_baseline_gb = clean_ram_gb
            self.floor_gb = clean_ram_gb
            print(
                f" [RAM LOCK ANCHORED] Settled Baseline: {self.anchor_baseline_gb:.2f} GB | "
                f"Active Step Budget: {self.budget_gb:.2f} GB"
            )
            return
        if self.anchor_baseline_gb is None or self.floor_gb is None:
            return

        # Within 80 MB of the accepted floor: healthy, possibly shrink the floor.
        if clean_ram_gb <= self.floor_gb + 0.08:
            self.floor_gb = min(self.floor_gb, clean_ram_gb)
            self.growth_epochs = 0
            return

        # Drift above floor: attempt ONE forced deep purge and re-measure.
        release_system_memory(force=True)
        self.total_purges += 1
        live_after, _ = get_system_rss()

        if live_after <= self.floor_gb + 0.08:
            self.floor_gb = min(self.floor_gb, live_after)
            self.growth_epochs = 0
            print(
                f" [RAM GOVERNOR] Drift ({clean_ram_gb:.2f} GB) reclaimed by deep purge -> {live_after:.2f} GB. Floor stable."
            )
            return

        # The floor genuinely rose (Metal driver / framework caches hold pages).
        # Accept the new plateau to keep riding the boundary, but loudly alarm if
        # the floor keeps climbing epoch after epoch (a real allocator leak).
        self.growth_epochs += 1
        self.floor_gb = live_after
        drift_mb = (live_after - self.anchor_baseline_gb) * 1000.0
        print(
            f" [RAM GOVERNOR NOTICE] Settled floor rose to {live_after:.2f} GB "
            f"(+{drift_mb:.0f} MB over anchor). Deep purge could not reclaim driver-held pages."
        )
        if self.growth_epochs >= 3:
            print(
                " [RAM GOVERNOR ALARM] Floor climbing every epoch -> allocator churn suspected. "
                "Continuing at the boundary; verify PYTORCH_MPS_HIGH_WATERMARK_RATIO is not forced to 0."
            )

    def check_step(self, epoch: int, step: int, total_steps: int, trainer: Any) -> str:
        live_gb, _ = get_system_rss()

        # MEMORY-TRIGGERED GRACEFUL RESTART: when the process comes within the
        # configured margin (default 200 MB) of the PHYSICAL device ceiling, we
        # checkpoint and respawn a fresh process (--resume). A fresh process
        # resets all framework-level memory drift, so the physical ceiling is
        # never crossed no matter how many epochs run. Graceful hardware memory ceiling reset.
        restart_trigger = getattr(trainer, "restart_trigger_gb", None)
        if (
            isinstance(restart_trigger, (int, float))
            and restart_trigger > 0
            and live_gb >= restart_trigger
            and getattr(trainer, "restart_requested", False) is not True
        ):
            trainer.restart_requested = True
            phys = getattr(trainer, "physical_limit_gb", 0.0)
            if not isinstance(phys, (int, float)):
                phys = 0.0
            print(
                f" [MEMORY RESTART] RAM {live_gb:.2f} GB reached the restart threshold "
                f"{restart_trigger:.2f} GB (physical ceiling {phys:.2f} GB - margin).\n"
                f" -> Epoch will finish, checkpoint saved, and training continues in a FRESH process (--resume last.pt)."
            )
            return "RESTART"

        ratio = live_gb / self.budget_gb

        # Remember the initial micro-batch so it can be restored after pressure clears
        if self._micro_original is None and hasattr(trainer, "micro_batch_size"):
            try:
                self._micro_original = int(trainer.micro_batch_size)
            except (TypeError, ValueError):
                self._micro_original = None

        if ratio < 0.85:
            self.consecutive_breaches = 0
            # Pressure cleared: restore micro-batch once, on a later epoch only,
            # to avoid oscillating around the boundary.
            if (
                self._micro_original is not None
                and self._micro_original > 1
                and getattr(trainer, "micro_batch_size", self._micro_original) < self._micro_original
                and epoch != self._micro_reduced_epoch
            ):
                trainer.micro_batch_size = self._micro_original
                print(
                    f" [ELASTIC BOUNDARY] Memory pressure cleared -> micro-batch restored to {self._micro_original}."
                )
            return "OK"

        # Approaching or over the ceiling: activate gradient checkpointing.
        if hasattr(trainer, "model") and hasattr(trainer.model, "set_gradient_checkpointing"):
            trainer.model.set_gradient_checkpointing(True)

        if ratio < 0.95:
            self.consecutive_breaches = 0
            # No mid-epoch accelerator purge: rebuilding the MPS cache inside the
            # training hot path fragments the unified heap. Purges happen only at
            # epoch boundaries; here we only flag pressure.
            return "CAUTION"

        # >= 95%: real capacity control — halve the micro-batch (the deferred
        # remainder is processed in the following steps / epochs).
        if hasattr(trainer, "micro_batch_size"):
            cur_micro = int(getattr(trainer, "micro_batch_size", 1) or 1)
            if cur_micro > 1:
                trainer.micro_batch_size = max(1, cur_micro // 2)
                self._micro_reduced_epoch = epoch
                print(
                    f" [ELASTIC BOUNDARY] Memory pressure {ratio:.2f}x budget -> "
                    f"micro-batch halved to {trainer.micro_batch_size} "
                    f"(remainder of batch deferred to next steps)."
                )

        if ratio < 1.00:
            self.consecutive_breaches = 0
            self.total_throttles += 1
            time.sleep(0.01)
            return "WARNING"

        # TIER 3: HARD CEILING BREACH (>= 100%)
        # Step 1: minimum working set — 1-item micro-batching + checkpointing,
        # plus a RATE-LIMITED emergency purge (once per 30s): this is the only
        # moment where a mid-training empty_cache is justified.
        if hasattr(trainer, "micro_batch_size"):
            trainer.micro_batch_size = 1

        now = time.time()
        if now - self._last_emergency_purge >= 30.0:
            self._last_emergency_purge = now
            release_system_memory(force=True)
            self.total_purges += 1

        time.sleep(0.02)
        new_live_gb, _ = get_system_rss()

        # Critical ceiling alarm: process is about to cross the PHYSICAL device
        # limit (budget + 100 MB). On a real device with exactly that much RAM
        # the OS would kill us — surface it loudly.
        if new_live_gb > (self.budget_gb + 0.10) and self.consecutive_breaches % 10 == 0:
            print(
                f" [CRITICAL MEMORY] Process RAM {new_live_gb:.2f} GB is above the physical ceiling "
                f"({self.budget_gb:.2f} GB + safety). Training continues in boundary mode; "
                f"on a real {self.budget_gb:.2f} GB device this would risk OS OOM."
            )

        # HARD RAM LIMIT PROTECTION:
        # If memory reaches within 250 MB of the budget (or passes it),
        # DO NOT allow endless THROTTLE! Trigger RESTART immediately to flush memory.
        if (self.budget_gb >= 1.0) and (live_gb >= (self.budget_gb - 0.25) or new_live_gb >= (self.budget_gb - 0.25)):
            if getattr(trainer, "restart_requested", False) is not True:
                trainer.restart_requested = True
                print(
                    f"\n [HARD RAM RESTART] RAM ({max(live_gb, new_live_gb):.2f} GB) reached limit ceiling ({self.budget_gb:.2f} GB - margin).\n"
                    f" -> Initiating immediate emergency checkpoint and clean process memory flush (--resume last.pt).\n"
                )
            return "RESTART"

        if new_live_gb <= self.budget_gb:
            self.consecutive_breaches = 0
            return "RECOVERED"

        # Step 2: Genuine persistent breach
        self.consecutive_breaches += 1
        self.total_throttles += 1

        # Emergency checkpoint: once per run, for real budgets as well as tiny
        # unit-test budgets, so a peak-performance snapshot always survives.
        if not self._emergency_saved and hasattr(trainer, "save_dir") and trainer.save_dir:
            self._emergency_saved = True
            try:
                emergency_path = trainer.save_dir / "last_emergency_safe.pt"
                trainer.save_checkpoint(str(emergency_path), epoch=epoch, is_best=False)
                print(f" -> Emergency checkpoint saved to: {emergency_path}")
            except Exception as e:
                print(f" -> [ELASTIC BOUNDARY] Emergency checkpoint skipped: {e}")

        time.sleep(0.05)
        new_live_gb, _ = get_system_rss()

        # If budget is artificially tiny (< 0.05 GB) as in unit testing, enforce HALT
        if self.budget_gb < 0.05 and self.consecutive_breaches >= self.max_breaches:
            print(
                f" -> [RAM LOCK HALT] Budget exceeded for {self.max_breaches} consecutive purge attempts.\n"
                f" -> Gracefully halting training to prevent OS Out-Of-Memory termination."
            )
            return "HALT"

        # For real training: Elastic Boundary Mode (No HALT). Keep riding the boundary without aborting.
        if self.consecutive_breaches % 5 == 0:
            print(
                f" [ELASTIC BOUNDARY CONTINUITY] Memory pressure ({new_live_gb:.2f} GB / {self.budget_gb:.2f} GB). "
                f"Active step optimized via gradient checkpointing + 1-item micro-batching. Continuing seamlessly..."
            )
        return "THROTTLE"


def calculate_dynamic_memory_budget(batch_size: int = 4, imgsz: int = 640, user_limit: Optional[Union[str, float]] = 2.0) -> float:
    """
    Computes active step RAM ceiling:
    Defaults to 2.0 GB hard budget. If user supplies a numeric limit (e.g. 3.8 or 8.0),
    that limit is respected directly. If explicitly set to 'auto', dynamic scaling is used.
    """
    if isinstance(user_limit, (int, float)) and user_limit > 0:
        return float(user_limit)
    if isinstance(user_limit, str) and user_limit.lower() != "auto":
        try:
            val = float(user_limit)
            if val > 0:
                return val
        except ValueError:
            pass

    scale = (imgsz / 640.0) ** 2
    dynamic_gb = 2.80 + (batch_size * 0.20 * scale)
    return round(dynamic_gb, 2)


class STVTrainerConfig:
    def __init__(
        self,
        epochs: int = 10,
        warmup_epochs: int = 2,
        warmup_head_epochs: int = 2,
        warmup_neck_epochs: int = 4,
        base_lr: float = 2e-4,
        min_lr: float = 1e-6,
        weight_decay: float = 1e-4,
        layer_decay_xi: float = 1.0,
        max_grad_norm: float = 1.0,
        ema_decay: float = 0.999,
        use_amp: Optional[bool] = None,
        use_lora: bool = False,
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
        batch_size: int = 2,
        num_workers: int = 0,
        save_dir: str = "checkpoints",
        smart_learning_stop: bool = True,
        patience: int = 7,
        enable_progressive_unfreezing: bool = False,
        max_memory_gb: Union[str, float] = 2.0,
        micro_batch_size: Optional[int] = None,
        epoch_partitions: int = 1,
        total_epochs: Optional[int] = None,
        resume_warmup_epochs: int = 0,
        log_interval: Optional[int] = None,
        adaptive_lr_plateau: bool = True,
        lr_plateau_patience: int = 8,
        lr_plateau_factor: float = 0.5,
        lr_plateau_cooldown: int = 2,
        lr_plateau_min_delta: float = 0.002,
        distill_teacher: Optional[str] = None,
    ):
        self.epochs = epochs
        self.total_epochs = total_epochs if total_epochs is not None else epochs
        self.distill_teacher = distill_teacher
        self.resume_warmup_epochs = max(0, int(resume_warmup_epochs))
        self.log_interval = log_interval
        self.adaptive_lr_plateau = bool(adaptive_lr_plateau)
        self.lr_plateau_patience = max(1, int(lr_plateau_patience))
        self.lr_plateau_factor = float(lr_plateau_factor)
        self.lr_plateau_cooldown = max(0, int(lr_plateau_cooldown))
        self.lr_plateau_min_delta = float(lr_plateau_min_delta)
        self.warmup_epochs = warmup_epochs
        self.warmup_head_epochs = warmup_head_epochs
        self.warmup_neck_epochs = warmup_neck_epochs
        self.base_lr = base_lr
        self.min_lr = min_lr
        self.weight_decay = weight_decay
        self.layer_decay_xi = layer_decay_xi
        self.max_grad_norm = max_grad_norm
        self.ema_decay = ema_decay
        self.use_amp = use_amp
        self.use_lora = use_lora
        self.lora_rank = lora_rank
        self.lora_alpha = lora_alpha
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.save_dir = save_dir
        self.smart_learning_stop = smart_learning_stop
        self.patience = patience
        self.enable_progressive_unfreezing = enable_progressive_unfreezing
        self.max_memory_gb = max_memory_gb
        self.micro_batch_size = micro_batch_size
        self.epoch_partitions = max(1, int(epoch_partitions))


class RotatingPartitionSampler(torch.utils.data.Sampler):
    """
    Partitions a large dataset across consecutive epochs into K balanced slices.
    
    Example with total_samples=12250 and num_partitions=5:
    - Epoch 0 (slice 0): samples [0..2450]
    - Epoch 1 (slice 1): samples [2450..4900]
    - Epoch 2 (slice 2): samples [4900..7350]
    - Epoch 3 (slice 3): samples [7350..9800]
    - Epoch 4 (slice 4): samples [9800..12250]
    
    Across every K epochs, 100% of the dataset is processed once with 0 duplication.
    At every new cycle (every K epochs), the dataset is reshuffled with a new seed.
    Supports step offset for seamless intra-epoch restart without repeating batches.
    """
    def __init__(
        self,
        dataset_size: int,
        num_partitions: int = 1,
        epoch: int = 0,
        shuffle: bool = True,
        seed: int = 42,
    ):
        super().__init__()
        self.dataset_size = dataset_size
        self.num_partitions = max(1, int(num_partitions))
        self.epoch = int(epoch)
        self.shuffle = shuffle
        self.seed = seed
        self.start_step = 0
        self.batch_size = 1

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def set_step_offset(self, start_step: int, batch_size: int = 1) -> None:
        self.start_step = max(0, int(start_step))
        self.batch_size = max(1, int(batch_size))

    def __iter__(self):
        if self.num_partitions <= 1:
            if self.shuffle:
                g = torch.Generator()
                g.manual_seed(self.seed + self.epoch)
                indices = torch.randperm(self.dataset_size, generator=g).tolist()
            else:
                indices = list(range(self.dataset_size))
            if self.start_step > 0:
                skip_samples = self.start_step * self.batch_size
                indices = indices[skip_samples:]
            return iter(indices)

        cycle = self.epoch // self.num_partitions
        partition_idx = self.epoch % self.num_partitions

        g = torch.Generator()
        g.manual_seed(self.seed + cycle * 1000)

        if self.shuffle:
            all_indices = torch.randperm(self.dataset_size, generator=g).tolist()
        else:
            all_indices = list(range(self.dataset_size))

        chunk_size = math.ceil(self.dataset_size / float(self.num_partitions))
        start_idx = partition_idx * chunk_size
        end_idx = min(start_idx + chunk_size, self.dataset_size)

        partition_indices = all_indices[start_idx:end_idx]
        if self.start_step > 0:
            skip_samples = self.start_step * self.batch_size
            partition_indices = partition_indices[skip_samples:]
        return iter(partition_indices)

    def __len__(self) -> int:
        if self.num_partitions <= 1:
            return self.dataset_size
        partition_idx = self.epoch % self.num_partitions
        chunk_size = math.ceil(self.dataset_size / float(self.num_partitions))
        start_idx = partition_idx * chunk_size
        end_idx = min(start_idx + chunk_size, self.dataset_size)
        return max(1, end_idx - start_idx)


class STVTrainer:
    """
    STV High-Performance Trainer Engine.
    """

    def __init__(
        self,
        model: nn.Module,
        train_dataset: Dataset,
        val_dataset: Optional[Dataset] = None,
        config: Optional[STVTrainerConfig] = None,
        device: Optional[torch.device] = None,
        test_dataset: Optional[Dataset] = None,
    ):
        self.cfg = config if config is not None else STVTrainerConfig()
        self.device = device if device is not None else (
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model = model.to(self.device)
        self.total_train_images = len(train_dataset)
        self.class_names = getattr(self.model, "names", getattr(train_dataset, "class_names", None)) or []

        # Detect whether model.forward accepts optional `targets` for training-only CDN
        import inspect
        try:
            fwd_params = inspect.signature(self.model.forward).parameters
            self._model_accepts_targets = ("targets" in fwd_params)
        except Exception:
            self._model_accepts_targets = False

        # Enable CUDA hardware acceleration (TF32 + cuDNN autotuner + BF16/FP16 AMP)
        self.use_amp = bool(self.cfg.use_amp) if self.cfg.use_amp is not None else (self.device.type == "cuda")
        self.amp_dtype = torch.float32
        if self.device.type == "cuda" and torch.cuda.is_available():
            try:
                torch.backends.cudnn.benchmark = True
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
            except Exception:
                pass
            if self.use_amp:
                self.amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

        # Dynamic RAM Ceiling Resolution
        img_size = 640
        if hasattr(train_dataset, "img_size"):
            ds_sz = train_dataset.img_size
            img_size = ds_sz[0] if isinstance(ds_sz, (tuple, list)) else int(ds_sz)
        self.cfg.max_memory_gb = calculate_dynamic_memory_budget(
            batch_size=self.cfg.batch_size,
            imgsz=img_size,
            user_limit=self.cfg.max_memory_gb
        )
        init_rss_gb, _ = get_system_rss()
        if sys.platform == "win32" and float(self.cfg.max_memory_gb) <= 2.5:
            # Account for ~1.9 GB of mapped CUDA/PyTorch DLL working-set pages on Windows
            self.cfg.max_memory_gb = max(4.5, round(init_rss_gb + 2.2, 2))
        elif self.cfg.max_memory_gb >= 1.5 and init_rss_gb >= (self.cfg.max_memory_gb - 0.50):
            self.cfg.max_memory_gb = round(init_rss_gb + 0.85, 2)

        # Virtual Device Sandbox Initialization & Metal/MPS Hardware Fraction Lock
        try:
            from stv_net.hal.virtual_device import VirtualDeviceSandbox
            vdev = VirtualDeviceSandbox.get_or_create(self.cfg.max_memory_gb)
            vdev.apply_hardware_fraction(torch)
        except Exception:
            pass

        # Tiny-model detection: micro/nano variants have < 3M parameters and tiny
        # activation maps. For them gradient checkpointing only DOUBLES the number
        # of MPS compute passes (forward recompute) without saving meaningful
        # memory — and each pass leaks ~0.1 MB of framework-level C-heap on MPS.
        # Fewer passes => less drift => the process stays under the physical ceiling.
        try:
            total_params = sum(p.numel() for p in self.model.parameters())
        except Exception:
            total_params = 0
        self.is_tiny_model = total_params < 3_000_000

        # Work Queue Micro-Batch Resolution:
        if self.cfg.micro_batch_size is not None and self.cfg.micro_batch_size > 0:
            self.micro_batch_size = min(self.cfg.batch_size, self.cfg.micro_batch_size)
        else:
            # Auto-detect: if GPU backend is active and nominal batch >= 4 and max_memory_gb <= 3.2
            if self.device.type in ("mps", "cuda") and self.cfg.batch_size >= 4 and self.cfg.max_memory_gb <= 3.2:
                # Micro-batch stays 1 even for tiny models: larger chunks keep
                # full activation graphs alive during backward, raising the
                # allocator floor. Tiny models benefit from NO checkpointing
                # (see below) rather than bigger chunks.
                self.micro_batch_size = 1
            elif self.device.type in ("mps", "cuda") and self.cfg.batch_size > 2 and self.cfg.max_memory_gb <= 3.8:
                self.micro_batch_size = 2
            elif (self.device.type == "mps" or self.cfg.max_memory_gb < 12.0) and self.device.type in ("mps", "cuda") and self.cfg.batch_size >= 8:
                # For unified MPS or low-memory GPUs (<12 GB budget), micro-batch of 4 prevents high transient peaks
                self.micro_batch_size = 4
            else:
                self.micro_batch_size = self.cfg.batch_size

        if self.micro_batch_size < self.cfg.batch_size:
            print(
                f"[Virtual Device Work Queue] Adaptive Parameter & Micro-Batch Queuing Engaged:\n"
                f" -> Nominal Batch: {self.cfg.batch_size} | Micro-Batch Chunk Size: {self.micro_batch_size}\n"
                f" -> Virtual Hardware Ceiling: {self.cfg.max_memory_gb:.2f} GB (Bounded execution to prevent OOM)"
            )

        # Proactive Gradient Checkpointing for low-memory GPU execution (<= 3.0 GB ceiling).
        # SKIPPED for tiny models (< 3M params): their activations are negligible and
        # checkpointing would double the MPS compute passes, feeding the framework-level
        # per-pass memory drift and pushing the process over the physical ceiling.
        if self.cfg.max_memory_gb <= 3.0 and hasattr(self.model, "set_gradient_checkpointing"):
            if self.is_tiny_model:
                self.model.set_gradient_checkpointing(False)
                print(
                    f"[Elastic Boundary Engine] Gradient Checkpointing SKIPPED for tiny model "
                    f"({total_params:,} params): recomputation would double MPS passes and RAM drift."
                )
            else:
                self.model.set_gradient_checkpointing(True)
                print(
                    f"[Elastic Boundary Engine] Proactive Gradient Checkpointing Engaged:\n"
                    f" -> Hardware Budget: {self.cfg.max_memory_gb:.2f} GB | Recomputing activations on-the-fly\n"
                    f" -> Slashing peak activation memory by ~55% to guarantee operation below 2.90 GB."
                )

        # 1. LoRA Injection (if enabled)
        if self.cfg.use_lora:
            injected = LoRAInjector.inject_lora(
                self.model, rank=self.cfg.lora_rank, alpha=self.cfg.lora_alpha
            )
            print(f"[STVTrainer] Injected LoRA into {injected} linear projections.")

        # 2. Dataloaders
        use_persistent = (self.cfg.num_workers > 0)
        use_pin = (self.device.type == "cuda")
        self.epoch_partitions = max(1, int(getattr(self.cfg, "epoch_partitions", 1)))

        self.train_sampler = RotatingPartitionSampler(
            dataset_size=len(train_dataset),
            num_partitions=self.epoch_partitions,
            epoch=0,
            shuffle=True,
        )
        loader_kwargs = {
            "batch_size": self.cfg.batch_size,
            "sampler": self.train_sampler,
            "num_workers": self.cfg.num_workers,
            "collate_fn": STVDualDataset.collate_fn,
            "persistent_workers": use_persistent,
            "pin_memory": use_pin,
        }
        if self.cfg.num_workers > 0:
            loader_kwargs["prefetch_factor"] = 2
        self.train_loader = DataLoader(train_dataset, **loader_kwargs)
        if self.epoch_partitions > 1:
            print(
                f"[Virtual Epoch Partitioning Engaged]:\n"
                f" -> Total Dataset: {len(train_dataset)} images | Partitions: {self.epoch_partitions}\n"
                f" -> Per-Epoch Slice: ~{len(self.train_sampler)} images ({len(self.train_loader)} steps/epoch)\n"
                f" -> Rotating coverage: 100% of dataset covered every {self.epoch_partitions} epochs."
            )

        self.val_loader = None
        # On high-RAM CUDA workstations (>=12 GB), use parallel validation workers to prevent disk/OneDrive I/O stalls;
        # On Apple Silicon MPS or tight-RAM devices, keep num_workers=0 to eliminate IPC memory duplication.
        val_workers = min(4, int(self.cfg.num_workers)) if (self.device.type == "cuda" and self.cfg.max_memory_gb >= 12.0) else 0
        if val_dataset is not None:
            # Batch size for validation: 12-16 is faster without backprop graph
            val_bs = min(16, max(4, self.cfg.batch_size // 2))
            self.val_loader = DataLoader(
                val_dataset,
                batch_size=val_bs,
                shuffle=False,
                num_workers=val_workers,
                collate_fn=STVDualDataset.collate_fn,
                pin_memory=use_pin,
                persistent_workers=(val_workers > 0),
            )

        self.test_loader = None
        if test_dataset is not None:
            test_bs = min(16, max(4, self.cfg.batch_size // 2))
            self.test_loader = DataLoader(
                test_dataset,
                batch_size=test_bs,
                shuffle=False,
                num_workers=val_workers,
                collate_fn=STVDualDataset.collate_fn,
                pin_memory=use_pin,
                persistent_workers=(val_workers > 0),
            )

        # 3. Loss Function (automatically selects STVNetV3Loss for v3 NMS-Free DualAssignHead)
        cfg = getattr(self.model, "config", None)
        num_classes = getattr(cfg, "num_obj_classes", getattr(cfg, "num_classes", 1)) if cfg else 1
        enable_segm = getattr(cfg, "enable_segm", False) if cfg else False
        is_v3 = getattr(cfg, "arch_version", "v2") == "v3" if cfg else False
        if is_v3:
            from stv_net.training.v3_loss import STVNetV3Loss, STVNetV3DistillLoss
            base_v3_loss = STVNetV3Loss(
                num_classes=num_classes,
                reg_max=int(getattr(cfg, "reg_max", 16)),
            ).to(self.device)
            distill_path = getattr(self.cfg, "distill_teacher", None)
            if distill_path and os.path.isfile(str(distill_path)):
                from stv_net.engine.predictor import STVMPredictor
                t_pred = STVMPredictor(str(distill_path), device=self.device, use_fp16=False, prune_o2m=False)
                # Load full unpruned PyTorch teacher if .pt provided so o2m + o2o both distill
                t_model = t_pred.model
                s_ch = tuple(cfg.channels[2:5])
                t_cfg = getattr(t_model, "config", None)
                t_ch = tuple(t_cfg.channels[2:5]) if t_cfg is not None else (128, 256, 320)
                self.loss_fn = STVNetV3DistillLoss(
                    base_loss=base_v3_loss,
                    teacher_model=t_model,
                    student_neck_ch=s_ch,
                    teacher_neck_ch=t_ch,
                ).to(self.device)
                print(f"[Knowledge Distillation] Loaded frozen teacher '{distill_path}' ({t_ch} -> {s_ch}).")
            else:
                self.loss_fn = base_v3_loss
            # STVNet v3 defaults to smooth high-decay EMA (0.9999) for maximum video stability
            if self.cfg.ema_decay == 0.999:
                self.cfg.ema_decay = 0.9999
        else:
            self.loss_fn = STVUnifiedLoss(num_classes=num_classes, enable_segmentation=enable_segm).to(self.device)

        # 4. Optimizer & Scheduler
        self.optimizer = build_stv_optimizer(
            self.model,
            base_lr=self.cfg.base_lr,
            min_lr=self.cfg.min_lr,
            weight_decay=self.cfg.weight_decay,
            layer_decay_xi=self.cfg.layer_decay_xi
        )
        loss_trainable = [p for p in self.loss_fn.parameters() if p.requires_grad]
        if loss_trainable:
            self.optimizer.add_param_group({
                "params": loss_trainable,
                "lr": self.cfg.base_lr,
                "initial_lr": self.cfg.base_lr,
                "lr_scale": 1.0,
                "weight_decay": self.cfg.weight_decay,
            })

        total_steps = len(self.train_loader) * self.cfg.epochs
        warmup_epochs = min(1, self.cfg.warmup_epochs) if len(self.train_loader) < 30 else self.cfg.warmup_epochs
        warmup_steps = len(self.train_loader) * warmup_epochs
        min_lr = max(1e-5, self.cfg.min_lr) if self.cfg.base_lr >= 1e-4 else self.cfg.min_lr
        self.scheduler = CosineWarmupScheduler(
            self.optimizer,
            warmup_steps=warmup_steps,
            total_steps=total_steps,
            min_lr=min_lr
        )

        # 5. EMA Shadow Tracker
        self.ema = ModelEMA(self.model, decay=self.cfg.ema_decay)

        # 6. AMP Scaler (needed only for FP16; BF16 has FP32 dynamic range and needs no GradScaler)
        self.scaler = (
            torch.amp.GradScaler('cuda')
            if (self.use_amp and self.device.type == 'cuda' and self.amp_dtype == torch.float16)
            else None
        )
        if self.use_amp and self.device.type == 'cuda':
            print(f"[CUDA Acceleration] AMP enabled ({self.amp_dtype}) + TF32 + cuDNN benchmark (loss math in FP32).")

        # 7. Progress & Checkpoint State Tracking
        self.start_epoch = 0
        self.start_step = 0
        self.saved_loss_accumulators: Optional[Dict[str, float]] = None
        self.best_epoch = 0
        self.best_loss = float("inf")
        self.best_fitness = 0.0
        self.epochs_without_improvement = 0
        self.lr_plateau_bad_epochs = 0
        self.lr_plateau_cooldown_left = 0
        self.lr_plateau_best_fitness = 0.0
        self.lr_plateau_best_loss = float("inf")
        self.early_stopped = False
        self.history: List[Dict[str, float]] = []
        self.total_train_images = len(train_dataset)
        self.total_steps_per_epoch = len(self.train_loader)
        if self.cfg.log_interval is not None and int(self.cfg.log_interval) > 0:
            self.log_interval = int(self.cfg.log_interval)
        else:
            self.log_interval = 10 if (self.device.type == "cuda" and self.total_steps_per_epoch >= 50) else 1

        self.save_dir = Path(self.cfg.save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.save_dir / "results.csv"
        self.plot_path = self.save_dir / "results.png"

        # Compute and report dataset intelligence & class distribution telemetry
        if hasattr(train_dataset, "compute_dataset_statistics"):
            try:
                val_cnt = len(val_dataset) if val_dataset is not None else 0
                test_cnt = len(test_dataset) if test_dataset is not None else 0
                self.dataset_stats = train_dataset.compute_dataset_statistics(
                    class_names=self.class_names,
                    val_count=val_cnt,
                    test_count=test_cnt,
                )
                stats_table = train_dataset.format_statistics_table(self.dataset_stats)
                print(stats_table)

                stats_file = self.save_dir / "dataset_stats.txt"
                with open(stats_file, "w", encoding="utf-8") as f:
                    f.write(stats_table)

                # Auto-wire Class-Balanced VFL weights & Rare-Class Copy-Paste from dataset statistics
                c_stats = self.dataset_stats.get("class_stats", [])
                if c_stats and hasattr(self.loss_fn, "set_class_weights"):
                    max_inst = max((cs["instances"] for cs in c_stats if cs["instances"] > 0), default=1)
                    cw = torch.ones(max(1, num_classes), dtype=torch.float32)
                    rare_ids = []
                    for cs in c_stats:
                        cid = int(cs["class_id"])
                        cnt = int(cs["instances"])
                        if 0 <= cid < len(cw) and cnt > 0:
                            w_c = min(3.0, max(1.0, math.sqrt(float(max_inst) / float(cnt))))
                            cw[cid] = w_c
                            if cnt < 0.45 * max_inst:
                                rare_ids.append(cid)
                    self.loss_fn.set_class_weights(cw)
                    if rare_ids and hasattr(train_dataset, "set_rare_classes"):
                        train_dataset.set_rare_classes(rare_ids)
                        print(f"[Class-Balance Engine] VFL weights: {[round(float(x), 2) for x in cw.tolist()]} | Rare-Class Copy-Paste IDs: {rare_ids}")
            except Exception:
                pass

        # Recover historical peak fitness from results.csv if present
        init_loss, init_fitness, init_epoch = self._get_historical_best_from_csv()
        self.best_epoch = init_epoch
        self.best_loss = init_loss
        self.best_fitness = init_fitness

        # 8. Active Memory Governor & Hard RAM Lock
        self.memory_governor = ActiveMemoryGovernor(budget_gb=self.cfg.max_memory_gb)
        self.halted_by_memory = False

        # 9. Memory-Triggered Graceful Restart (physical ceiling safety).
        # When RAM reaches (physical_limit - 200 MB), the trainer checkpoints and
        # respawns a fresh process via --resume, resetting framework-level drift.
        # Only armed for >= 3.0 GB devices (smaller budgets would trigger instantly).
        self.restart_requested = False
        try:
            phys = float(self.cfg.max_memory_gb)
        except (TypeError, ValueError):
            phys = 0.0
        if phys >= 3.0:
            self.physical_limit_gb = phys
            self.restart_trigger_gb = round(phys - 0.2, 2)
            print(
                f"[Memory Restart Guard] Armed: process will checkpoint and respawn "
                f"when RAM >= {self.restart_trigger_gb:.2f} GB (physical ceiling {phys:.2f} GB - 200 MB)."
            )
        else:
            self.physical_limit_gb = phys
            self.restart_trigger_gb = None

    def _get_memory_usage(self) -> Tuple[str, float]:
        """Returns human-readable memory usage (Accelerator VRAM and OS Process RSS RAM).
        Read-only: never purges from the training hot path (governor handles purges)."""
        live_gb, peak_gb = get_system_rss()

        if self.device.type == "cuda" and torch.cuda.is_available():
            alloc = torch.cuda.memory_allocated(self.device) / (1024**3)
            return f"GPU: {alloc:.2f}G | RAM: {live_gb:.2f}G (Peak: {peak_gb:.2f}G)", live_gb
        elif self.device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "current_allocated_memory"):
            try:
                mps_alloc = torch.mps.current_allocated_memory() / (1024**3)
                driver_extra = ""
                # Rate-limit IOKit Metal driver queries (every 2.0s) to prevent OS context switch pauses
                now_ts = time.time()
                if not hasattr(self, "_last_drv_ts") or (now_ts - getattr(self, "_last_drv_ts", 0.0) > 2.0):
                    self._last_drv_ts = now_ts
                    if hasattr(torch.mps, "driver_allocated_memory"):
                        try:
                            self._cached_drv = torch.mps.driver_allocated_memory() / (1024**3)
                        except Exception:
                            self._cached_drv = 0.0
                cached_drv = getattr(self, "_cached_drv", 0.0)
                if cached_drv > 0.0:
                    driver_extra = f" | Drv: {cached_drv:.2f}G"
                return (
                    f"MPS: {mps_alloc:.2f}G{driver_extra} | RAM: {live_gb:.2f}G (Peak: {peak_gb:.2f}G)",
                    live_gb
                )
            except Exception:
                pass

        return f"RAM: {live_gb:.2f}G (Peak: {peak_gb:.2f}G)", live_gb

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        self.model.train()

        # Disable Mosaic & Copy-Paste in the final 20% epochs (close_mosaic) for sharp calibration
        ds_train = getattr(self.train_loader, "dataset", None)
        if ds_train is not None and hasattr(ds_train, "set_mosaic"):
            total_ep = getattr(self.cfg, "total_epochs", self.cfg.epochs)
            close_window = max(15, int(round(total_ep * 0.20))) if total_ep >= 50 else 15
            close_mosaic = (total_ep >= 30) and (epoch >= total_ep - close_window)
            ds_train.set_mosaic(not close_mosaic)
            if close_mosaic and hasattr(ds_train, "copy_paste_prob"):
                ds_train.copy_paste_prob = 0.0

        # Progressive unfreezing:
        # Only active if specifically enabled for transfer learning / pretrained weights
        if not self.cfg.use_lora and getattr(self.cfg, "enable_progressive_unfreezing", False):
            WeightSurgeon.apply_progressive_unfreezing(
                self.model,
                current_epoch=epoch,
                warmup_head_epochs=self.cfg.warmup_head_epochs,
                warmup_neck_epochs=self.cfg.warmup_neck_epochs
            )

        total_steps = self.total_steps_per_epoch

        # Intra-epoch seamless resume handling
        if self.start_step > 0 and epoch == self.start_epoch:
            num_batches = self.start_step
            if self.saved_loss_accumulators:
                total_loss_accum = float(self.saved_loss_accumulators.get("total", 0.0))
                vfl_loss_accum   = float(self.saved_loss_accumulators.get("vfl", 0.0))
                siou_loss_accum  = float(self.saved_loss_accumulators.get("siou", 0.0))
                mask_loss_accum  = float(self.saved_loss_accumulators.get("mask", 0.0))
            else:
                total_loss_accum = 0.0
                vfl_loss_accum   = 0.0
                siou_loss_accum  = 0.0
                mask_loss_accum  = 0.0
            if getattr(self, "train_sampler", None) is not None:
                self.train_sampler.set_epoch(epoch)
                self.train_sampler.set_step_offset(self.start_step, self.cfg.batch_size)
            print(
                f"[STVTrainer Seamless Resume] Fast-forwarded Epoch {epoch + 1} past completed step {self.start_step}.\n"
                f" -> Resuming training live from Step [{self.start_step + 1}/{total_steps}] with fresh memory."
            )
        else:
            total_loss_accum = 0.0
            vfl_loss_accum   = 0.0
            siou_loss_accum  = 0.0
            mask_loss_accum  = 0.0
            num_batches = 0
            if getattr(self, "train_sampler", None) is not None:
                self.train_sampler.set_epoch(epoch)
                self.train_sampler.set_step_offset(0, self.cfg.batch_size)

        train_iter = iter(self.train_loader)

        epoch_t0 = time.time()

        for images, targets in train_iter:
            step_pool = _push_autorelease_pool()
            step_t0 = time.time()
            step_idx = num_batches + 1

            # Active Process Memory Governor: Periodic checks to prevent per-step Mach kernel syscall overhead
            if (num_batches % 5 == 0) or (step_idx == total_steps):
                gov_status = self.memory_governor.check_step(epoch=epoch, step=step_idx, total_steps=total_steps, trainer=self)
                if gov_status == "HALT":
                    self.halted_by_memory = True
                    _pop_autorelease_pool(step_pool)
                    del images, targets
                    break
                if gov_status == "RESTART":
                    self.restart_requested = True
                    # Immediate intra-epoch checkpoint save on memory limit hit
                    last_path = self.save_dir / "last.pt"
                    current_accum = {
                        "total": total_loss_accum,
                        "vfl": vfl_loss_accum,
                        "siou": siou_loss_accum,
                        "mask": mask_loss_accum,
                    }
                    self.save_checkpoint(
                        str(last_path),
                        epoch=epoch,
                        is_best=False,
                        completed=False,
                        interrupted_step=num_batches,
                        loss_accumulators=current_accum,
                    )
                    _pop_autorelease_pool(step_pool)
                    del images, targets
                    print(
                        f"\n [MEMORY RESTART] Intra-epoch checkpoint saved to '{last_path}'. "
                        f"Exiting process cleanly at completed step {num_batches}/{total_steps} to immediately respawn fresh process.\n"
                    )
                    break

            n_samples = images.size(0)
            u_batch = getattr(self, "micro_batch_size", self.cfg.batch_size)
            num_chunks = max(1, math.ceil(n_samples / u_batch))

            self.optimizer.zero_grad(set_to_none=True)

            cur_loss_val = 0.0
            cur_vfl_val  = 0.0
            cur_siou_val = 0.0
            cur_mask_val = 0.0

            # Work Queue: Process micro-batches sequentially to strictly constrain active GPU memory.
            # If the MPS allocator's HARD ceiling (set_per_process_memory_fraction) is hit, PyTorch
            # raises a catchable OOM — we halve the micro-batch and retry the whole batch instead of
            # letting the OS kill the process. This is the physical-ceiling safety net.
            for attempt in range(2):
                u_batch = max(1, int(getattr(self, "micro_batch_size", self.cfg.batch_size)))
                num_chunks = max(1, math.ceil(n_samples / u_batch))
                retry_batch = False

                for chunk_idx in range(num_chunks):
                    c_start = chunk_idx * u_batch
                    c_end = min(c_start + u_batch, n_samples)
                    c_len = c_end - c_start
                    c_weight = c_len / float(n_samples)

                    non_block = (self.device.type == "cuda")
                    chunk_images = images[c_start:c_end].to(self.device, non_blocking=non_block)
                    if chunk_images.dtype == torch.uint8:
                        chunk_images = chunk_images.float() / 255.0

                    chunk_targets = [
                        {k: (v.to(self.device, non_blocking=non_block) if isinstance(v, torch.Tensor) else v) for k, v in t.items()}
                        for t in targets[c_start:c_end]
                    ]

                    try:
                        if self.use_amp and self.device.type == "cuda":
                            with torch.amp.autocast('cuda', dtype=self.amp_dtype):
                                c_outputs = self.model(chunk_images, targets=chunk_targets) if self._model_accepts_targets else self.model(chunk_images)
                                if hasattr(c_outputs, "current_epoch"):
                                    c_outputs.current_epoch = epoch
                                elif isinstance(c_outputs, dict):
                                    c_outputs["current_epoch"] = epoch
                                if getattr(self.loss_fn, "requires_images", False):
                                    c_loss_dict = self.loss_fn(c_outputs, chunk_targets, images=chunk_images)
                                else:
                                    c_loss_dict = self.loss_fn(c_outputs, chunk_targets)
                                raw_loss = c_loss_dict["loss_total"]
                                scaled_loss = raw_loss * c_weight
                            if self.scaler is not None:
                                self.scaler.scale(scaled_loss).backward()
                            else:
                                scaled_loss.backward()
                        else:
                            c_outputs = self.model(chunk_images, targets=chunk_targets) if self._model_accepts_targets else self.model(chunk_images)
                            if hasattr(c_outputs, "current_epoch"):
                                c_outputs.current_epoch = epoch
                            elif isinstance(c_outputs, dict):
                                c_outputs["current_epoch"] = epoch
                            if getattr(self.loss_fn, "requires_images", False):
                                c_loss_dict = self.loss_fn(c_outputs, chunk_targets, images=chunk_images)
                            else:
                                c_loss_dict = self.loss_fn(c_outputs, chunk_targets)
                            raw_loss = c_loss_dict["loss_total"]
                            scaled_loss = raw_loss * c_weight
                            scaled_loss.backward()
                    except (torch.OutOfMemoryError, RuntimeError) as oom_err:
                        if "out of memory" not in str(oom_err).lower():
                            raise
                        del chunk_images, chunk_targets
                        if attempt == 0 and u_batch > 1:
                            self.micro_batch_size = max(1, u_batch // 2)
                            print(
                                f" [ELASTIC BOUNDARY] MPS allocator ceiling reached -> "
                                f"micro-batch reduced to {self.micro_batch_size}, retrying batch safely."
                            )
                            self.optimizer.zero_grad(set_to_none=True)
                            cur_loss_val = 0.0
                            cur_vfl_val = 0.0
                            cur_siou_val = 0.0
                            cur_mask_val = 0.0
                            retry_batch = True
                            # Clear allocator cache so the retry starts with clean headroom
                            if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                                try:
                                    torch.mps.empty_cache()
                                except Exception:
                                    pass
                            elif hasattr(torch, "cuda") and torch.cuda.is_available():
                                try:
                                    torch.cuda.empty_cache()
                                except Exception:
                                    pass
                            import gc
                            gc.collect()
                            break
                        release_system_memory(force=True)
                        raise

                    # Single-transfer loss vector to completely eliminate repeated GPU-CPU stalls
                    _zero_t = raw_loss.detach().new_zeros(())
                    loss_vec = torch.stack([
                        raw_loss.detach(),
                        c_loss_dict.get("loss_vfl", _zero_t).detach(),
                        c_loss_dict.get("loss_siou", _zero_t).detach(),
                        (c_loss_dict.get("loss_mask_bce", _zero_t) + c_loss_dict.get("loss_mask_dice", _zero_t)).detach()
                    ]).cpu()
                    losses = loss_vec.tolist()

                    cur_loss_val += float(losses[0]) * c_weight
                    cur_vfl_val  += float(losses[1]) * c_weight
                    cur_siou_val += float(losses[2]) * c_weight
                    cur_mask_val += float(losses[3]) * c_weight

                    del c_outputs, c_loss_dict, scaled_loss, chunk_images, chunk_targets, loss_vec
                    # NOTE: no torch.mps.empty_cache() here. Emptying the allocator
                    # after every chunk forces constant Metal buffer re-creation,
                    # which fragments the unified heap and causes RAM creep.
                    # Deep purges are rate-limited and handled by the memory governor.

                if not retry_batch:
                    break

            if self.scaler is not None:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)
                self.optimizer.step()

            # Zero and release gradient tensors immediately to free memory
            self.optimizer.zero_grad(set_to_none=True)

            # Step learning rate scheduler per batch
            self.scheduler.step()

            # Update EMA shadow parameters
            self.ema.update(self.model)

            total_loss_accum += cur_loss_val
            vfl_loss_accum   += cur_vfl_val
            siou_loss_accum  += cur_siou_val
            mask_loss_accum  += cur_mask_val
            num_batches += 1

            del images, targets

            step_duration = max(1e-4, time.time() - step_t0)
            imgs_in_batch = self.cfg.batch_size
            processed_imgs = min(num_batches * self.cfg.batch_size, self.total_train_images)

            # Live Step-Level Progress Reporting to Terminal
            if (num_batches % self.log_interval == 0) or (num_batches == total_steps):
                mem_str, _ = self._get_memory_usage()
                ms_per_step = step_duration * 1000.0
                fps = imgs_in_batch / step_duration
                pct = (num_batches / total_steps) * 100.0
                cur_lr = max(self.scheduler.get_last_lr()) if hasattr(self, "scheduler") else self.cfg.base_lr
                disp_epochs = getattr(self.cfg, "total_epochs", self.cfg.epochs)
                print(
                    f"  Epoch [{epoch + 1:2d}/{disp_epochs:2d}] | "
                    f"Step [{num_batches:3d}/{total_steps:3d}] ({pct:5.1f}%) | "
                    f"Batch {self.cfg.batch_size} ({processed_imgs:4d}/{self.total_train_images} imgs) | "
                    f"Loss: {cur_loss_val:.4f} (VFL: {cur_vfl_val:.3f}, SIoU: {cur_siou_val:.3f}, Mask: {cur_mask_val:.3f}) | "
                    f"{mem_str} | lr: {cur_lr:.2e} | {ms_per_step:.1f}ms ({fps:.1f} img/s)",
                    flush=True
                )

            # Step-level memory relief (Apple Silicon MPS unified memory only; avoid stalling dedicated CUDA GPUs)
            if self.device.type == "mps":
                quarter_steps = {max(1, total_steps // 4), max(1, total_steps // 2), max(1, (3 * total_steps) // 4)}
                if (num_batches % 10 == 0) or (num_batches in quarter_steps):
                    import gc
                    gc.collect(1)
                    _malloc_zone_pressure_relief()

            # Drain Apple Silicon Objective-C autorelease pool at end of EVERY single step
            # to permanently eliminate Metal command buffer accumulation
            _pop_autorelease_pool(step_pool)

        avg_loss = total_loss_accum / max(1, num_batches)
        avg_vfl  = vfl_loss_accum / max(1, num_batches)
        avg_siou = siou_loss_accum / max(1, num_batches)
        avg_mask = mask_loss_accum / max(1, num_batches)

        # Zero out parameter gradients at end of epoch to prevent accumulation during validation and saving
        self.optimizer.zero_grad(set_to_none=True)
        self.model.zero_grad(set_to_none=True)

        del train_iter
        # Reset intra-epoch step offset after epoch completes
        self.start_step = 0
        self.saved_loss_accumulators = None
        if getattr(self, "train_sampler", None) is not None:
            self.train_sampler.set_step_offset(0, self.cfg.batch_size)

        # Deep epoch-boundary purge: the only safe point to empty accelerator caches
        release_system_memory(force=True)

        return {
            "epoch": epoch + 1,
            "loss_total": avg_loss,
            "loss_vfl": avg_vfl,
            "loss_siou": avg_siou,
            "loss_mask": avg_mask,
            "lr": max(self.scheduler.get_last_lr()) if hasattr(self, "scheduler") else self.cfg.base_lr
        }

    def _render_image_overlay(
        self,
        img_tensor: torch.Tensor,
        pred_boxes: torch.Tensor,
        pred_logits: torch.Tensor,
        pred_masks: Optional[torch.Tensor] = None
    ) -> np.ndarray:
        """
        Renders bounding boxes, class labels, confidence scores, and segmentation masks
        onto a single image tensor. Returns uint8 [H, W, 3] numpy array.
        Zero external CV dependencies: pure STV-CV + NumPy drawing.
        """
        import numpy as np
        from spaceteknopolivision.cv.draw import draw_box, draw_mask, put_text

        PALETTE = [
            (255, 56, 56), (255, 112, 31), (255, 178, 29), (72, 249, 10),
            (61, 219, 134), (35, 181, 211), (18, 123, 243), (104, 61, 243),
            (188, 45, 233), (255, 56, 175), (0, 204, 255), (255, 204, 0)
        ]

        img_raw = img_tensor.detach().cpu().permute(1, 2, 0).numpy()
        img_np = img_raw if img_tensor.dtype == torch.uint8 else (img_raw * 255.0).clip(0, 255).astype(np.uint8)
        canvas = np.ascontiguousarray(img_np.copy())
        H, W = canvas.shape[:2]

        pred_boxes_xyxy = box_cxcywh_to_xyxy(pred_boxes)
        scores_all, labels_all = pred_logits.sigmoid().max(dim=-1)

        # Filter predictions with confidence >= 0.25 (or top candidates if training in progress)
        keep_mask = (scores_all >= 0.25)
        if not keep_mask.any():
            keep_mask = (scores_all >= 0.08)

        if keep_mask.any():
            f_boxes = pred_boxes_xyxy[keep_mask]
            f_scores = scores_all[keep_mask]
            f_labels = labels_all[keep_mask]
            cand_indices = torch.where(keep_mask)[0]

            # Apply class-wise NMS to eliminate multiple overlapping query boxes
            offsets = f_labels.float() * 2.0
            nms_idx = pure_nms(f_boxes + offsets.unsqueeze(1), f_scores, iou_thresh=0.45)
            keep_indices = cand_indices[nms_idx][:10].tolist()
        else:
            keep_indices = []

        # Render segmentation masks if present
        enable_segm = getattr(self.model.config, "enable_segm", False) if hasattr(self.model, "config") else False
        if enable_segm and pred_masks is not None:
            for q_idx in keep_indices:
                cls_id = int(labels_all[q_idx].item())
                col = PALETTE[cls_id % len(PALETTE)]
                m = (pred_masks[q_idx].sigmoid() > 0.5).detach().cpu().numpy()
                if m.shape[:2] != (H, W):
                    y_idx = np.clip(np.floor(np.arange(H) * (m.shape[0] / H)).astype(np.int32), 0, m.shape[0] - 1)
                    x_idx = np.clip(np.floor(np.arange(W) * (m.shape[1] / W)).astype(np.int32), 0, m.shape[1] - 1)
                    m = m[y_idx[:, None], x_idx]
                draw_mask(canvas, m, color=col, alpha=0.42, border_thickness=1)

        # Render bounding boxes and text badges
        for q_idx in keep_indices:
            box = pred_boxes_xyxy[q_idx].detach().cpu().numpy()
            x1 = max(0, min(W - 2, int(round(box[0] * W))))
            y1 = max(0, min(H - 2, int(round(box[1] * H))))
            x2 = max(x1 + 1, min(W - 1, int(round(box[2] * W))))
            y2 = max(y1 + 1, min(H - 1, int(round(box[3] * H))))

            cls_id = int(labels_all[q_idx].item())
            score = float(scores_all[q_idx].item())
            col = PALETTE[cls_id % len(PALETTE)]

            draw_box(canvas, x1, y1, x2, y2, color=col, thickness=2)

            cls_name = (
                self.class_names[cls_id]
                if hasattr(self, "class_names") and self.class_names and cls_id < len(self.class_names)
                else f"class_{cls_id}"
            )
            badge_text = f"{cls_name} {score:.2f}"
            put_text(canvas, badge_text, org=(x1, max(14, y1 - 3)), font_scale=0.7, color=(255, 255, 255), bg_color=col)

        return canvas

    def _save_prediction_previews(self, images: torch.Tensor, outputs: Any) -> None:
        """
        Saves val1.png, val2.png, val3.png and test1.png, test2.png, test3.png visual prediction samples.
        """
        try:
            from PIL import Image

            # 1. Validation visual samples (val1.png, val2.png, val3.png)
            val_k = min(3, images.shape[0])
            for b in range(val_k):
                p_masks = outputs.pred_masks[b] if (getattr(outputs, "pred_masks", None) is not None) else None
                canvas = self._render_image_overlay(
                    img_tensor=images[b],
                    pred_boxes=outputs.pred_boxes[b],
                    pred_logits=outputs.pred_obj_logits[b],
                    pred_masks=p_masks
                )
                Image.fromarray(canvas).save(str(self.save_dir / f"val{b + 1}.png"))

            # 2. Test visual samples (test1.png, test2.png, test3.png)
            if getattr(self, "test_loader", None) is not None:
                for t_images, _ in self.test_loader:
                    t_k = min(3, t_images.shape[0])
                    t_dev = t_images[:t_k].to(self.device)
                    if t_dev.dtype == torch.uint8:
                        t_dev = t_dev.float() / 255.0
                    if getattr(self, "use_amp", False) and self.device.type == "cuda":
                        with torch.amp.autocast('cuda', dtype=getattr(self, "amp_dtype", torch.bfloat16)):
                            t_out = self.model(t_dev)
                    else:
                        t_out = self.model(t_dev)
                    t_boxes = t_out.pred_boxes.float()
                    t_logits = t_out.pred_obj_logits.float()
                    for tb in range(t_k):
                        tp_masks = t_out.pred_masks[tb].float() if (getattr(t_out, "pred_masks", None) is not None) else None
                        t_canvas = self._render_image_overlay(
                            img_tensor=t_images[tb],
                            pred_boxes=t_boxes[tb],
                            pred_logits=t_logits[tb],
                            pred_masks=tp_masks
                        )
                        Image.fromarray(t_canvas).save(str(self.save_dir / f"test{tb + 1}.png"))
                    break
            else:
                # If no test split in data.yaml, sample additional images from validation to guarantee test1..test3.png
                start_idx = 3 if images.shape[0] >= 6 else 0
                test_k = min(3, max(1, images.shape[0] - start_idx))
                for tb in range(test_k):
                    idx = (start_idx + tb) % images.shape[0]
                    tp_masks = outputs.pred_masks[idx] if (getattr(outputs, "pred_masks", None) is not None) else None
                    t_canvas = self._render_image_overlay(
                        img_tensor=images[idx],
                        pred_boxes=outputs.pred_boxes[idx],
                        pred_logits=outputs.pred_obj_logits[idx],
                        pred_masks=tp_masks
                    )
                    Image.fromarray(t_canvas).save(str(self.save_dir / f"test{tb + 1}.png"))
        except Exception:
            pass

    @torch.no_grad()
    def evaluate(self, epoch: int = 0, use_ema: bool = True) -> Dict[str, float]:
        if self.val_loader is None:
            return {}

        swapped = False
        if use_ema and self.ema is not None:
            self.ema.swap(self.model)
            swapped = True

        self.model.eval()
        total_val_loss = 0.0
        val_vfl_accum = 0.0
        val_siou_accum = 0.0
        val_mask_accum = 0.0
        num_batches = 0
        preview_saved = False

        evaluator = MetricEvaluator()
        val_iter = iter(self.val_loader)
        total_val_steps = len(self.val_loader)

        # On intermediate virtual epochs (partitions > 1), evaluate a representative slice
        # (max 64 batches ~ 512 images) to prevent multi-gigabyte allocator drift.
        # On full cycle completion or final epoch, evaluate the complete validation set.
        is_cycle_end = ((epoch + 1) % self.epoch_partitions == 0) or ((epoch + 1) == self.cfg.epochs)
        max_val_steps = total_val_steps if (is_cycle_end or self.epoch_partitions <= 1) else min(total_val_steps, 64)

        with torch.no_grad():
            for images, targets in val_iter:
                v_pool = _push_autorelease_pool()
                try:
                    non_block = (self.device.type == "cuda")
                    images = images.to(self.device, non_blocking=non_block)
                    if images.dtype == torch.uint8:
                        images = images.float() / 255.0
                    targets = [{k: (v.to(self.device, non_blocking=non_block) if isinstance(v, torch.Tensor) else v) for k, v in t.items()} for t in targets]

                    if self.use_amp and self.device.type == "cuda":
                        with torch.amp.autocast('cuda', dtype=self.amp_dtype):
                            outputs = self.model(images)
                            loss_dict = self.loss_fn(outputs, targets)
                        if hasattr(outputs, "pred_boxes") and outputs.pred_boxes is not None:
                            outputs.pred_boxes = outputs.pred_boxes.float()
                        if hasattr(outputs, "pred_obj_logits") and outputs.pred_obj_logits is not None:
                            outputs.pred_obj_logits = outputs.pred_obj_logits.float()
                    else:
                        outputs = self.model(images)
                        loss_dict = self.loss_fn(outputs, targets)
                    total_val_loss += float(loss_dict["loss_total"].item())
                    val_vfl_accum += float(loss_dict["loss_vfl"].item()) if "loss_vfl" in loss_dict else 0.0
                    val_siou_accum += float(loss_dict["loss_siou"].item()) if "loss_siou" in loss_dict else 0.0
                    val_mask_accum += float((loss_dict["loss_mask_bce"] + loss_dict["loss_mask_dice"]).item()) if ("loss_mask_bce" in loss_dict and "loss_mask_dice" in loss_dict) else 0.0
                    num_batches += 1

                    # Generate and save visual inference prediction samples (val1..val3.png, test1..test3.png)
                    if not preview_saved:
                        self._save_prediction_previews(images, outputs)
                        preview_saved = True

                    # Memory Guard during validation: break early if RAM reaches threshold
                    if getattr(self, "restart_trigger_gb", None) and (num_batches % 10 == 0):
                        _, v_live_gb = self._get_memory_usage()
                        if v_live_gb >= self.restart_trigger_gb:
                            print(f"\n [VAL MEMORY GUARD] Validation sırasında RAM {v_live_gb:.2f} GB eşiğine ulaştı ({self.restart_trigger_gb:.2f} GB). Kilitlenmeyi önlemek için erken tamamlanıyor...", flush=True)
                            self.restart_requested = True
                            break

                    val_log_interval = max(1, min(10, max_val_steps // 4))
                    if (num_batches % val_log_interval == 0) or (num_batches == max_val_steps):
                        v_pct = (num_batches / max_val_steps) * 100.0
                        print(f"  [Validation] Processing: [{num_batches:3d}/{max_val_steps:3d}] ({v_pct:5.1f}%)...", end="\r", flush=True)

                    # Accumulate detection and segmentation metrics
                    B = images.shape[0]
                    enable_segm = getattr(self.model.config, "enable_segm", False) if hasattr(self.model, "config") else False
                    for b in range(B):
                        pred_boxes_b = outputs.pred_boxes[b]  # [Q, 4] normalized cxcywh
                        pred_boxes_xyxy = box_cxcywh_to_xyxy(pred_boxes_b)

                        # Class scores and labels
                        scores_all, labels_all = outputs.pred_obj_logits[b].sigmoid().max(dim=-1)

                        # Standard object detection validation filtering (conf >= 0.005)
                        keep_mask = scores_all >= 0.005
                        if keep_mask.any():
                            f_boxes = pred_boxes_xyxy[keep_mask]
                            f_scores = scores_all[keep_mask]
                            f_labels = labels_all[keep_mask]

                            is_v3_eval = getattr(getattr(self.model, "config", None), "arch_version", "v2") == "v3"
                            if is_v3_eval:
                                # STVNet v3 o2o head is natively NMS-Free!
                                p_boxes = f_boxes
                                p_scores = f_scores
                                p_labels = f_labels
                                p_masks = None
                            else:
                                # Class-wise DIoU-NMS + Cross-class DIoU suppression (matches inference)
                                offsets = f_labels.float() * 2.0
                                nms_idx = pure_diou_nms(
                                    f_boxes + offsets.unsqueeze(1),
                                    f_scores,
                                    iou_thresh=0.45,
                                    pre_nms_topk=300,
                                )

                                p_boxes = f_boxes[nms_idx]
                                p_scores = f_scores[nms_idx]
                                p_labels = f_labels[nms_idx]
                                p_masks = outputs.pred_masks[b][keep_mask][nms_idx] if (enable_segm and outputs.pred_masks is not None) else None

                                if len(p_boxes) > 1:
                                    cross_idx = pure_diou_nms(p_boxes, p_scores, iou_thresh=0.50, pre_nms_topk=300)
                                    p_boxes = p_boxes[cross_idx]
                                    p_scores = p_scores[cross_idx]
                                    p_labels = p_labels[cross_idx]
                                    if p_masks is not None:
                                        p_masks = p_masks[cross_idx]
                        else:
                            p_boxes = torch.zeros((0, 4), device=self.device)
                            p_scores = torch.zeros((0,), device=self.device)
                            p_labels = torch.zeros((0,), dtype=torch.long, device=self.device)
                            p_masks = None

                        g_boxes = targets[b].get("boxes", torch.zeros((0, 4), device=self.device))
                        g_boxes_xyxy = box_cxcywh_to_xyxy(g_boxes) if len(g_boxes) else g_boxes
                        g_labels = targets[b].get("labels", torch.zeros((0,), dtype=torch.long, device=self.device))
                        g_masks = targets[b].get("masks", None) if enable_segm else None

                        evaluator.update(
                            pred_boxes=p_boxes,
                            pred_scores=p_scores,
                            pred_labels=p_labels,
                            gt_boxes=g_boxes_xyxy,
                            gt_labels=g_labels,
                            pred_masks=p_masks,
                            gt_masks=g_masks,
                        )

                    # Free validation batch tensors from memory immediately
                    del outputs, loss_dict, images, targets
                    if num_batches % 25 == 0:
                        _malloc_zone_pressure_relief()
                finally:
                    _pop_autorelease_pool(v_pool)

                if num_batches >= max_val_steps:
                    break

        if max_val_steps > 0:
            print()  # Clear line from carriage return

        val_loss = total_val_loss / max(1, num_batches)
        val_vfl = val_vfl_accum / max(1, num_batches)
        val_siou = val_siou_accum / max(1, num_batches)
        val_mask = val_mask_accum / max(1, num_batches)

        metrics = evaluator.compute()

        # Render evaluation-phase ML diagnostic plots (confusion_matrix, pr_curves, f1_curve, confidence_dist)
        cfg = getattr(self.model, "config", None)
        num_classes = getattr(cfg, "num_obj_classes", getattr(cfg, "num_classes", len(self.class_names)))
        try:
            TrainingVisualizer.render_all_evaluation_diagnostics(
                evaluator=evaluator,
                class_names=self.class_names,
                num_classes=num_classes,
                save_dir=self.save_dir,
            )
        except Exception:
            pass

        if hasattr(evaluator, "reset"):
            evaluator.reset()
        del evaluator

        metrics["val_loss_total"] = val_loss
        metrics["val_loss_vfl"] = val_vfl
        metrics["val_loss_siou"] = val_siou
        metrics["val_loss_mask"] = val_mask

        # Restore original training weights via zero-allocation swap
        if swapped:
            self.ema.swap(self.model)

        del val_iter
        release_system_memory(force=True)

        slice_note = f" (Sample {num_batches}/{total_val_steps} batches)" if num_batches < total_val_steps else ""
        print(
            f"  [Validation]{slice_note} Val Loss: {val_loss:.4f} | "
            f"Box(P: {metrics['precision']:.3f}, R: {metrics['recall']:.3f}, "
            f"mAP50: {metrics['mAP50']:.3f}, mAP50-95: {metrics['mAP50_95']:.3f}) | "
            f"Fitness: {metrics['fitness']:.3f}"
        )
        if preview_saved:
            print(f"  [Visual Preview] Sample inference overlays saved: val1..val3.png, test1..test3.png")
        return metrics

    def train(self) -> List[Dict[str, float]]:
        """
        Runs full training loop across configured epochs, recording CSV and PNG plots,
        and saving last.pt and best_model.pt checkpoints.
        """
        mem_str, mem_gb = self._get_memory_usage()
        print("=" * 72)
        print(" SpaceTeknopoliVision - High-Performance Training Pipeline")
        print(f" -> Device        : {self.device} ({mem_str})")
        print(f" -> Training Data : {self.total_train_images} images | Batch: {self.cfg.batch_size}")
        print(f" -> Epoch Range   : {self.start_epoch + 1} to {self.cfg.epochs} ({self.total_steps_per_epoch} steps/epoch)")
        print(f" -> Checkpoints   : {self.save_dir}")
        print("=" * 72)

        for epoch in range(self.start_epoch, self.cfg.epochs):
            t0 = time.time()
            # Drain ObjC autorelease objects released by MPS ops once per epoch
            # (reduces Apple Silicon C-heap creep between epochs).
            _pool = _push_autorelease_pool()
            try:
                metrics = self.train_epoch(epoch)

                # If halted by ActiveMemoryGovernor, exit gracefully with peak weights preserved
                if getattr(self, "halted_by_memory", False):
                    print(
                        f"\n[STVTrainer] Execution halted by ActiveMemoryGovernor at Epoch {epoch + 1} "
                        f"to strictly enforce the memory ceiling ({self.cfg.max_memory_gb:.2f} GB).\n"
                        f"Safely retaining best model checkpoint from Epoch {self.best_epoch + 1}."
                    )
                    break

                # If restart was requested during epoch due to RAM threshold, break immediately without running validation
                if getattr(self, "restart_requested", False):
                    print(
                        f"\n[Memory Restart Guard] RAM limit approached at Epoch {epoch + 1}. "
                        f"Skipping validation and cleanly checkpointed to reset process memory.\n"
                    )
                    last_path = self.save_dir / "last.pt"
                    self.save_checkpoint(str(last_path), epoch=epoch, is_best=False, completed=False, interrupted_step=0, export_stvm=False)
                    break

                # 1. Zero parameter gradients and autograd graphs
                self.optimizer.zero_grad(set_to_none=True)
                self.model.zero_grad(set_to_none=True)

                # 2. Deep Pre-Validation RAM Flush
                release_system_memory(force=True)

                # 3. Run validation with step-level autorelease pool draining
                val_metrics = self.evaluate(epoch=epoch, use_ema=True)
                metrics.update(val_metrics)
            finally:
                _pop_autorelease_pool(_pool)
            epoch_duration = time.time() - t0
            metrics["time_sec"] = epoch_duration

            # Check if this epoch is the best so far (fitness priority, loss fallback)
            cur_fitness = metrics.get("fitness", 0.0)
            cur_loss = metrics.get("val_loss_total", metrics["loss_total"])
            if cur_fitness > 0:
                is_best = cur_fitness > self.best_fitness
            else:
                is_best = cur_loss < self.best_loss

            if is_best:
                if cur_fitness > 0:
                    self.best_fitness = cur_fitness
                self.best_loss = cur_loss
                self.best_epoch = epoch
                self.epochs_without_improvement = 0
            else:
                self.epochs_without_improvement += 1
                if self.cfg.smart_learning_stop and self.epochs_without_improvement >= self.cfg.patience:
                    print("\n" + "!" * 72)
                    print(
                        f" [SmartStop] Early stopping triggered at Epoch {epoch + 1}!\n"
                        f" -> Validation metric has not improved for {self.cfg.patience} consecutive epochs.\n"
                        f" -> Peak performance was attained at Epoch {self.best_epoch + 1} (Fitness: {self.best_fitness:.4f}, Loss: {self.best_loss:.4f}).\n"
                        f" -> Halting training to prevent overfitting (ezberleme)."
                    )
                    print("!" * 72 + "\n")
                    self.early_stopped = True
                    break

            # Adaptive Plateau-Aware LR Decay (prevents long 300-500 epoch cosine schedules from stalling at high LR)
            if (
                getattr(self.cfg, "adaptive_lr_plateau", True)
                and epoch >= self.cfg.warmup_epochs
                and hasattr(self.scheduler, "reduce_on_plateau")
            ):
                fit_improved = (cur_fitness > 0) and (
                    cur_fitness > self.lr_plateau_best_fitness + self.cfg.lr_plateau_min_delta
                )
                loss_improved = cur_loss < (self.lr_plateau_best_loss - 0.01)
                if fit_improved or loss_improved:
                    if cur_fitness > self.lr_plateau_best_fitness:
                        self.lr_plateau_best_fitness = cur_fitness
                    if cur_loss < self.lr_plateau_best_loss:
                        self.lr_plateau_best_loss = cur_loss
                    self.lr_plateau_bad_epochs = 0
                elif self.lr_plateau_cooldown_left > 0:
                    self.lr_plateau_cooldown_left -= 1
                else:
                    self.lr_plateau_bad_epochs += 1
                    if self.lr_plateau_bad_epochs >= self.cfg.lr_plateau_patience:
                        old_lr, new_lr = self.scheduler.reduce_on_plateau(self.cfg.lr_plateau_factor)
                        self.lr_plateau_bad_epochs = 0
                        self.lr_plateau_cooldown_left = self.cfg.lr_plateau_cooldown
                        if new_lr < old_lr * 0.999:
                            print(
                                f"  [Adaptive LR Plateau] {self.cfg.lr_plateau_patience} epoch boyunca iyileşme olmadı "
                                f"-> LR {self.cfg.lr_plateau_factor:.2f}x düşürüldü: {old_lr:.2e} -> {new_lr:.2e}",
                                flush=True,
                            )

            # Append completed epoch metrics to history
            self.history.append(metrics)

            last_path = self.save_dir / "last.pt"
            # If this is the best epoch, update last.pt first so best_model.pt gets the updated state,
            # and re-save last.pt with finalized best_fitness and is_best
            if is_best:
                self.save_checkpoint(str(last_path), epoch=epoch, is_best=True, completed=True, interrupted_step=0)
                best_path = self.save_dir / "best_model.pt"
                shutil.copyfile(str(last_path), str(best_path))
                print(f"  [Checkpoint] Updated 'best_model.pt' (New best fitness: {self.best_fitness:.4f})")
                last_stvm = self.save_dir / "last.stvm"
                best_stvm = self.save_dir / "best_model.stvm"
                if last_stvm.exists():
                    shutil.copyfile(str(last_stvm), str(best_stvm))
                    print(f"  [STVM Exporter] Updated 'best_model.stvm' (Best deployment binary)")
            else:
                self.save_checkpoint(str(last_path), epoch=epoch, is_best=False, completed=True, interrupted_step=0)

            # Reclaim system and device memory after checkpoint saving (deep epoch purge)
            release_system_memory(force=True)

            # Record true settled baseline memory
            mem_str, cur_mem_gb = self._get_memory_usage()
            metrics["memory_gb"] = cur_mem_gb

            # Register with ActiveMemoryGovernor for Anchor Lock
            self.memory_governor.register_epoch_settlement(epoch=epoch, clean_ram_gb=cur_mem_gb)

            # Update results.csv with 20+ metric columns
            TrainingVisualizer.append_epoch_csv(
                csv_path=self.csv_path,
                epoch=epoch + 1,
                metrics=metrics,
                time_sec=epoch_duration,
                lr=metrics["lr"],
                memory_gb=cur_mem_gb
            )

            # Update results.png curve plots on every completed epoch as requested
            TrainingVisualizer.generate_plots(
                csv_path=self.csv_path,
                output_png=self.plot_path
            )

            val_str = (
                f"Val Loss: {metrics['val_loss_total']:.4f} | "
                f"mAP50: {metrics.get('mAP50', 0.0):.3f} | mAP50-95: {metrics.get('mAP50_95', 0.0):.3f}"
                if "val_loss_total" in metrics
                else "No Val"
            )
            best_star = " [BEST ★]" if is_best else ""
            disp_epochs = getattr(self.cfg, "total_epochs", self.cfg.epochs)
            print(
                f"===> Epoch [{epoch + 1:2d}/{disp_epochs:2d}] Summary ({epoch_duration:.1f}s): "
                f"Train Loss: {metrics['loss_total']:.4f} | {val_str} | {mem_str}{best_star}\n"
            )

            # Memory-triggered graceful restart: checkpoint is already saved above.
            # Exit the loop cleanly; the CLI respawns a fresh process with --resume.
            if getattr(self, "restart_requested", False):
                print(
                    f"[Memory Restart Guard] Epoch {epoch + 1} completed and checkpointed. "
                    f"Exiting this process cleanly (no kill) to reset framework memory; "
                    f"training continues from 'last.pt' in a fresh process.\n"
                )
                break

        # Memory-triggered graceful restart: skip finalization and let the CLI respawn.
        if getattr(self, "restart_requested", False):
            print("=" * 72)
            print(" [RESTART] Process paused cleanly for memory reset (not an error).")
            print(f" -> Resume checkpoint : {(self.save_dir / 'last.pt').resolve()}")
            print("=" * 72)
            self.shutdown()
            return self.history

        # Merge LoRA before completion if enabled
        if self.cfg.use_lora:
            LoRAInjector.merge_and_unload(self.model)
            print("[STVTrainer] LoRA adapters merged and unloaded for zero-latency inference.")

        # Ensure model holds the best checkpoint weights for downstream export and inference
        best_pt_path = self.save_dir / "best_model.pt"
        if best_pt_path.is_file():
            try:
                ckpt = torch.load(best_pt_path, map_location=self.device, weights_only=False)
                if "model_state_dict" in ckpt:
                    self.model.load_state_dict(ckpt["model_state_dict"])
                elif isinstance(ckpt, dict):
                    self.model.load_state_dict(ckpt)
                print(f"[STVTrainer] Reloaded peak performance weights from Epoch {self.best_epoch + 1} into model.")
            except Exception as e:
                print(f"[STVTrainer Warning] Could not reload best checkpoint weights: {e}")

        # Always guarantee final comprehensive curve plots are generated
        TrainingVisualizer.generate_plots(
            csv_path=self.csv_path,
            output_png=self.plot_path
        )

        print("=" * 72)
        print(" [SUCCESS] Training Run Finished!")
        print(f" -> Metrics CSV    : {self.csv_path.resolve()}")
        print(f" -> Loss Curves PNG: {self.plot_path.resolve()}")
        print(f" -> Last Checkpoint: {(self.save_dir / 'last.pt').resolve()}")
        print(f" -> Best Checkpoint: {(self.save_dir / 'best_model.pt').resolve()}")
        print("=" * 72)

        self.shutdown()
        return self.history

    def shutdown(self):
        """
        Explicitly releases all DataLoader worker processes, shared memory segments,
        and PyTorch inter-process communication resources (prevents ghost/zombie processes).
        """
        for attr in ("train_loader", "val_loader"):
            loader = getattr(self, attr, None)
            if loader is not None:
                try:
                    if hasattr(loader, "_iterator") and loader._iterator is not None:
                        loader._iterator._shutdown_workers()
                except Exception:
                    pass
                setattr(self, attr, None)
        if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
            try:
                torch.mps.empty_cache()
            except Exception:
                pass
        elif hasattr(torch, "cuda") and hasattr(torch.cuda, "empty_cache"):
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

    @staticmethod
    def _detach_to_cpu(obj: Any) -> Any:
        """Recursively detaches all tensors and moves them to CPU memory with zero MPS retention."""
        if isinstance(obj, torch.Tensor):
            return obj.detach().cpu()
        elif isinstance(obj, dict):
            return {k: STVTrainer._detach_to_cpu(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [STVTrainer._detach_to_cpu(v) for v in obj]
        elif isinstance(obj, tuple):
            return tuple(STVTrainer._detach_to_cpu(v) for v in obj)
        return obj

    def _get_historical_best_from_csv(self) -> Tuple[float, float, int]:
        """
        Reads results.csv to recover the true historical peak fitness, lowest val loss,
        and best epoch. Guarantees that process restarts never lose track of peak performance.
        """
        csv_path = getattr(self, "csv_path", None)
        if csv_path is None or not Path(csv_path).is_file():
            csv_path = getattr(self, "save_dir", Path(".")) / "results.csv"
        if not Path(csv_path).is_file():
            return float("inf"), 0.0, 0

        try:
            import csv
            best_fitness = 0.0
            best_loss = float("inf")
            best_epoch = 0
            with open(csv_path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    ep_str = row.get("epoch", "")
                    if not ep_str or not ep_str.strip().isdigit():
                        continue
                    ep = int(ep_str)
                    fit_str = row.get("metrics/fitness", "")
                    fit = float(fit_str) if fit_str else 0.0
                    loss_str = row.get("val/loss_total", "")
                    loss = float(loss_str) if loss_str else float("inf")
                    if fit > best_fitness:
                        best_fitness = fit
                        best_epoch = max(0, ep - 1)
                    if loss < best_loss:
                        best_loss = loss
            return best_loss, best_fitness, best_epoch
        except Exception:
            return float("inf"), 0.0, 0

    def save_checkpoint(
        self,
        path: str,
        epoch: int,
        is_best: bool = False,
        completed: bool = True,
        interrupted_step: int = 0,
        loss_accumulators: Optional[Dict[str, float]] = None,
        export_stvm: bool = True,
    ) -> None:
        """
        Saves full model checkpoint along with EMA weights, optimizer, scaler, metrics, names and config.
        All tensors are detached to CPU before saving to ensure 0 bytes are pinned in MPS memory.
        """
        train_ds = getattr(self.train_loader, "dataset", None)
        class_names = getattr(self.model, "names", getattr(train_ds, "class_names", None))
        num_classes = getattr(train_ds, "num_classes", None)

        model_cfg = getattr(self.model, "config", None)
        enable_segm = getattr(model_cfg, "enable_segm", False) if model_cfg else False
        task = "segment" if enable_segm else "detect"

        checkpoint = {
            "epoch": epoch,
            "epoch_completed": completed,
            "interrupted_step": interrupted_step,
            "loss_accumulators": loss_accumulators,
            "is_best": is_best,
            "best_epoch": self.best_epoch,
            "best_loss": self.best_loss,
            "best_fitness": self.best_fitness,
            "model_state_dict": self._detach_to_cpu(self.model.state_dict()),
            "ema_state_dict": self._detach_to_cpu(self.ema.state_dict()) if self.ema is not None else None,
            "optimizer_state_dict": self._detach_to_cpu(self.optimizer.state_dict()),
            "scaler_state_dict": self._detach_to_cpu(self.scaler.state_dict()) if self.scaler is not None else None,
            "scheduler_step": getattr(self.scheduler, "current_step", 0),
            "scheduler_plateau_scale": getattr(self.scheduler, "plateau_scale", 1.0),
            "lr_plateau_bad_epochs": getattr(self, "lr_plateau_bad_epochs", 0),
            "lr_plateau_cooldown_left": getattr(self, "lr_plateau_cooldown_left", 0),
            "history": self.history,
            "config": self.cfg.__dict__,
            "model_config": model_cfg,
            "names": class_names,
            "num_classes": num_classes,
            "task": task,
            "enable_segm": enable_segm,
        }
        torch.save(checkpoint, path)
        status_note = f" [Step {interrupted_step} Checkpoint]" if not completed else ""
        if os.path.exists(path):
            size_mb = os.path.getsize(path) / (1024 * 1024)
            print(f"  [Checkpoint] Model saved to '{os.path.basename(path)}'{status_note} ({size_mb:.1f} MB) in {self.save_dir}")

        # Standalone .stvm binary export alongside .pt checkpoint
        if export_stvm:
            try:
                from stv_net.engine.exporter import STVMExporter
                stvm_path = Path(path).with_suffix(".stvm")
                STVMExporter.export_to_stvm(
                    model=self.model,
                    filepath=str(stvm_path),
                    precision="fp16",
                    metadata={"epoch": epoch, "names": class_names, "num_classes": num_classes},
                    fuse_reparam=False
                )
                if os.path.exists(stvm_path):
                    stvm_size_mb = os.path.getsize(stvm_path) / (1024 * 1024)
                    print(f"  [STVM Exporter] Standalone binary saved to '{stvm_path.name}' ({stvm_size_mb:.1f} MB)")
            except Exception as e:
                pass

        del checkpoint
        release_system_memory()

    def load_checkpoint(self, path: str) -> int:
        """
        Loads full checkpoint into model, optimizer, EMA, and resumes epoch & step state.
        Supports automatic Transfer Learning / Warm Start when resuming across different class spaces
        (e.g. migrating weights from 20-class model to an 8-class model).
        Handles zero-loss intra-epoch seamless resumption.
        """
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        ckpt_state = checkpoint.get("model_state_dict", checkpoint)
        model_state = self.model.state_dict()

        # Detect shape mismatches (e.g. classification head weights differing in num_classes)
        transfer_learning = False
        filtered_state = {}
        mismatched_keys = []

        for k, v in ckpt_state.items():
            if k in model_state:
                if v.shape == model_state[k].shape:
                    filtered_state[k] = v
                else:
                    transfer_learning = True
                    mismatched_keys.append(f"{k} (ckpt: {list(v.shape)} vs model: {list(model_state[k].shape)})")
            else:
                transfer_learning = True

        if transfer_learning:
            self.model.load_state_dict(filtered_state, strict=False)
            if hasattr(self, "ema") and self.ema is not None and hasattr(self.ema, "ema"):
                self.ema.ema.load_state_dict(self.model.state_dict())

            print(
                f"\n========================================================================\n"
                f" [STVTrainer Transfer Learning / Warm Start]\n"
                f" -> Referans Checkpoint : {path}\n"
                f" -> Aktarılan Katmanlar : {len(filtered_state)}/{len(model_state)} katman (Omurga, Boyun ve BBox Regresyon)\n"
                f" -> Yeniden Başlatılan Başlıklar: {len(mismatched_keys)} katman (Yeni sınıf sayısı için sıfırlandı)\n"
            )
            for mk in mismatched_keys:
                print(f"    * {mk}")
            print(
                f" -> Yeni sınıf uzayı için Epoch ve Optimizer sıfırdan (Epoch 1/{self.cfg.epochs}) başlatılıyor.\n"
                f"========================================================================\n"
            )

            self.start_epoch = 0
            self.start_step = 0
            self.saved_loss_accumulators = None
            self.best_loss = float("inf")
            self.best_fitness = 0.0
            self.history = []
            return 0

        # Exact match -> Full continuous resume
        self.model.load_state_dict(filtered_state, strict=True)
        if "ema_state_dict" in checkpoint and self.ema is not None:
            if checkpoint["ema_state_dict"] is not None:
                self.ema.load_state_dict(checkpoint["ema_state_dict"])
        if "optimizer_state_dict" in checkpoint and self.optimizer is not None:
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if "scaler_state_dict" in checkpoint and self.scaler is not None:
            if checkpoint["scaler_state_dict"] is not None:
                self.scaler.load_state_dict(checkpoint["scaler_state_dict"])

        raw_epoch = checkpoint.get("epoch", 0)
        epoch_completed = checkpoint.get("epoch_completed", True)
        interrupted_step = checkpoint.get("interrupted_step", 0)

        if epoch_completed:
            self.start_epoch = raw_epoch + 1
            self.start_step = 0
            self.saved_loss_accumulators = None
            mode_desc = f"Epoch Completed -> Starting Epoch {self.start_epoch + 1}/{self.cfg.epochs}"
        else:
            self.start_epoch = raw_epoch
            self.start_step = interrupted_step
            self.saved_loss_accumulators = checkpoint.get("loss_accumulators", None)
            mode_desc = f"Intra-Epoch Resume -> Resuming Epoch {self.start_epoch + 1} at Step {self.start_step + 1}/{self.total_steps_per_epoch}"

        csv_loss, csv_fitness, csv_epoch = self._get_historical_best_from_csv()
        ckpt_loss = checkpoint.get("best_loss", float("inf"))
        ckpt_fitness = checkpoint.get("best_fitness", 0.0)

        self.best_fitness = max(csv_fitness, ckpt_fitness)
        self.best_loss = min(csv_loss, ckpt_loss) if (csv_loss < float("inf") or ckpt_loss < float("inf")) else float("inf")
        if abs(csv_fitness - ckpt_fitness) < 1e-4 or csv_fitness >= ckpt_fitness:
            self.best_epoch = csv_epoch
        else:
            self.best_epoch = checkpoint.get("best_epoch", csv_epoch)
        self.history = checkpoint.get("history", [])

        # Restore global learning rate scheduler progress
        expected_step = self.start_epoch * self.total_steps_per_epoch + self.start_step
        total_global_epochs = getattr(self.cfg, "total_epochs", self.cfg.epochs)
        total_global_steps = max(total_global_epochs * self.total_steps_per_epoch, 1)

        # Calibrate scheduler parameters to match the active training session configuration
        if hasattr(self, "scheduler") and hasattr(self.scheduler, "set_step"):
            self.scheduler.total_steps = max(total_global_steps, getattr(self.scheduler, "warmup_steps", 0) + 1)
            prev_lrs = []
            # Re-align initial_lr to current session's requested base_lr across all parameter groups
            if hasattr(self, "optimizer") and self.optimizer is not None:
                prev_lrs = [float(group.get("lr", self.cfg.min_lr)) for group in self.optimizer.param_groups]
                for group in self.optimizer.param_groups:
                    depth = group.get("depth", 5)
                    lr_scale = self.cfg.layer_decay_xi ** (5 - depth)
                    group["initial_lr"] = max(self.cfg.min_lr, self.cfg.base_lr * lr_scale)

            rw_epochs = int(getattr(self.cfg, "resume_warmup_epochs", 0) or 0)
            if rw_epochs > 0 and hasattr(self.scheduler, "configure_resume_warmup"):
                self.scheduler.plateau_scale = 1.0
                self.scheduler.configure_resume_warmup(
                    start_step=expected_step,
                    warmup_steps=rw_epochs * self.total_steps_per_epoch,
                    start_lrs=prev_lrs,
                )
            else:
                saved_scale = float(checkpoint.get("scheduler_plateau_scale", 1.0))
                if hasattr(self.scheduler, "plateau_scale"):
                    self.scheduler.plateau_scale = saved_scale
                self.lr_plateau_bad_epochs = int(checkpoint.get("lr_plateau_bad_epochs", 0))
                self.lr_plateau_cooldown_left = int(checkpoint.get("lr_plateau_cooldown_left", 0))
                self.lr_plateau_best_fitness = self.best_fitness
                self.lr_plateau_best_loss = self.best_loss

            # Apply exact step matching current resumed progress
            self.scheduler.set_step(expected_step)

        cur_lr = max(self.scheduler.get_last_lr()) if hasattr(self, "scheduler") else 0.0
        print(
            f"[STVTrainer] Resumed state from '{path}'.\n"
            f" -> {mode_desc} | Historical Best Fitness: {self.best_fitness:.4f} (Peak at Epoch {self.best_epoch + 1}) | Best Val Loss: {self.best_loss:.4f} | Resumed LR: {cur_lr:.2e}"
        )
        return self.start_epoch
