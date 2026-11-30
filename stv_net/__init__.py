"""
SpaceTeknopoliVision-Net (STV-Net) Python Package.
Pure PyTorch compliant hybrid neuro-transformer architecture.
"""

import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
# NOTE: PYTORCH_MPS_HIGH_WATERMARK_RATIO is intentionally left at PyTorch's
# default (1.7). Forcing 0.0 disables MPS allocator reuse and caused RAM creep
# during training on Apple Silicon.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "garbage_collection_threshold:0.6,max_split_size_mb:128")

from stv_net.config import STVNetConfig
from stv_net.model import STVNet
from stv_net.model_v3 import STVNetV3, build_stvnet
from stv_net.modules.heads import STVNetOutput
from stv_net.training.losses import STVUnifiedLoss, VarifocalLoss
from stv_net.training.matcher import HungarianMatcher
from stv_net.training.weight_surgery import WeightSurgeon
from stv_net.training.lora import LoRAInjector, LoRALinear
from stv_net.training.ema import ModelEMA
from stv_net.dataset.dual_dataset import STVDualDataset
from stv_net.engine.trainer import STVTrainer, STVTrainerConfig
from stv_net.engine.exporter import STVMExporter
from stv_net.engine.predictor import STVMPredictor
from stv_net.engine.onnx_predictor import STVONNXPredictor
from stv_net.hal.device import get_device_info, select_optimal_device
from stv_net.hal.quantizer import PyTorchINT8Quantizer

__version__ = "3.1.0"

__all__ = [
    "STVNetConfig",
    "STVNet",
    "STVNetV3",
    "build_stvnet",
    "STVNetOutput",
    "STVUnifiedLoss",
    "VarifocalLoss",
    "HungarianMatcher",
    "WeightSurgeon",
    "LoRAInjector",
    "LoRALinear",
    "ModelEMA",
    "STVDualDataset",
    "STVTrainer",
    "STVTrainerConfig",
    "STVMExporter",
    "STVMPredictor",
    "STVONNXPredictor",
    "get_device_info",
    "select_optimal_device",
    "PyTorchINT8Quantizer",
    "__version__",
]
