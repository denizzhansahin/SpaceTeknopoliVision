# stv_net/engine/exporter.py
"""
SpaceTeknopoliVision - Model Exporter & .stvm Binary Packager.
Implements:
1. Structural Reparameterization Fusion (Multi-branch Stem + GRDS -> Single 3x3 Conv)
2. LoRA Zero-Latency Adapter Folding
3. INT8 / FP16 Precision Packing
4. 64-Byte Aligned .stvm File Serialization (STVMHeader: 0x5354564D)
"""

from typing import Dict, Any, Optional
import os
import json
import struct
import copy
import torch
import torch.nn as nn

from stv_net.training.lora import LoRAInjector
from stv_net.hal.quantizer import PyTorchINT8Quantizer
from cryptography.hazmat.primitives.ciphers.aead import AESGCM


class STVMExporter:
    """
    Serializes an STV-Net model into the high-performance .stvm binary format.
    """

    MAGIC_NUMBER = 0x5354564D  # "STVM"
    HEADER_SIZE = 128          # 128 bytes cache-line aligned

    @classmethod
    def fuse_model_reparam(cls, model: nn.Module) -> nn.Module:
        """
        Creates a copy of model and runs fuse_for_inference() on Stem, GRDS blocks, and BiFPN neck.
        """
        model_fused = copy.deepcopy(model)
        model_fused.eval()

        # 1. Unload LoRA if present
        LoRAInjector.merge_and_unload(model_fused)

        # 2. Fuse model
        if hasattr(model_fused, "fuse_for_inference"):
            model_fused.fuse_for_inference()
        else:
            if hasattr(model_fused, "stem"):
                if hasattr(model_fused.stem, "fuse_for_inference"):
                    model_fused.stem.fuse_for_inference()
                elif hasattr(model_fused.stem, "fuse_reparam"):
                    model_fused.stem.fuse_reparam()

            if hasattr(model_fused, "stage2a"):
                for blk in model_fused.stage2a:
                    if hasattr(blk, "fuse_reparam"):
                        blk.fuse_reparam()

            if hasattr(model_fused, "stage2b"):
                for blk in model_fused.stage2b:
                    if hasattr(blk, "fuse_reparam"):
                        blk.fuse_reparam()

            if hasattr(model_fused, "neck") and hasattr(model_fused.neck, "fuse_for_inference"):
                model_fused.neck.fuse_for_inference()

        return model_fused

    @classmethod
    def export_to_stvm(
        cls,
        model: nn.Module,
        filepath: str,
        precision: str = "fp16",
        metadata: Optional[Dict[str, Any]] = None,
        fuse_reparam: bool = True,
        encrypt: bool = False,
        aes_key: Optional[bytes] = None,
        target_mobile_arch: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Exports model to .stvm file format.
        Args:
            model: PyTorch STVNet instance
            filepath: Destination .stvm path
            precision: 'fp32', 'fp16', or 'int8'
            metadata: Additional metadata dictionary (class names, resolution, etc.)
            fuse_reparam: Whether to fuse multi-branch convolutions before export
            encrypt: Whether to encrypt weights with AES-256-GCM
            aes_key: 32-byte key for encryption (auto-generated if None)
            target_mobile_arch: 'adreno', 'mali', or None
        """
        export_model = cls.fuse_model_reparam(model) if fuse_reparam else model
        export_model.eval()

        # Determine task flag
        cfg = getattr(export_model, "config", None)
        enable_segm = getattr(cfg, "enable_segm", True) if cfg else True
        task_flag = 3 if enable_segm else 1

        prec_lower = precision.lower()
        if prec_lower == "fp32":
            precision_flag = 0
            dtype = torch.float32
        elif prec_lower == "int8":
            precision_flag = 2
            dtype = torch.int8
        else:
            precision_flag = 1
            dtype = torch.float16

        # Build metadata dictionary
        names_meta = getattr(model, "names", metadata.get("names") if metadata else None)
        meta_dict = {
            "model_variant": getattr(cfg, "variant", "custom") if cfg else "custom",
            "num_obj_classes": getattr(cfg, "num_obj_classes", 2) if cfg else 2,
            "num_segm_classes": getattr(cfg, "num_segm_classes", 2) if cfg else 2,
            "num_queries": getattr(cfg, "num_queries", 100) if cfg else 100,
            "p2_spd": getattr(cfg, "p2_spd", None) if cfg else None,
            "lite_neck": getattr(cfg, "lite_neck", None) if cfg else None,
            "dw_cls_head": getattr(cfg, "dw_cls_head", None) if cfg else None,
            "head_channels": getattr(cfg, "head_channels", None) if cfg else None,
            "precision": prec_lower,
            "fused_reparam": fuse_reparam,
            "target_mobile_arch": target_mobile_arch,
            "names": names_meta,
            "custom": metadata if metadata else {}
        }

        # Build tensor binary blob and graph table
        graph_nodes = []
        weight_bytes_list = []
        quant_scales = {}
        curr_offset = 0

        state_dict = export_model.state_dict()
        for name, tensor in state_dict.items():
            t_data = tensor.detach().cpu()

            if precision_flag == 1:
                # FP16
                if t_data.is_floating_point():
                    t_data = t_data.to(torch.float16)
            elif precision_flag == 2:
                # INT8
                if t_data.is_floating_point():
                    q_params = PyTorchINT8Quantizer.calibrate_kl_divergence(t_data)
                    quant_scales[name] = q_params.scale
                    t_data = PyTorchINT8Quantizer.quantize(t_data, q_params.scale)

            raw_bytes = t_data.numpy().tobytes()
            size_bytes = len(raw_bytes)

            graph_nodes.append({
                "name": name,
                "shape": list(t_data.shape),
                "dtype": str(t_data.dtype),
                "offset": curr_offset,
                "size_bytes": size_bytes
            })

            weight_bytes_list.append(raw_bytes)
            # Align each tensor to 16 bytes inside blob
            pad_len = (16 - (size_bytes % 16)) % 16
            if pad_len > 0:
                weight_bytes_list.append(b'\x00' * pad_len)
            curr_offset += size_bytes + pad_len

        meta_dict["quant_scales"] = quant_scales
        metadata_json_str = json.dumps(meta_dict, indent=2)
        graph_json_str = json.dumps(graph_nodes, indent=2)

        meta_bytes = metadata_json_str.encode("utf-8")
        graph_bytes = graph_json_str.encode("utf-8")
        weights_blob = b"".join(weight_bytes_list)

        # AES-256-GCM encryption if requested
        is_encrypted = 1 if encrypt else 0
        gcm_iv = b'\x00' * 12
        gcm_tag = b'\x00' * 16

        if encrypt:
            if aes_key is None:
                aes_key = os.urandom(32)
            gcm_iv = os.urandom(12)
            aesgcm = AESGCM(aes_key)
            enc = aesgcm.encrypt(gcm_iv, weights_blob, None)
            weights_blob = enc[:-16]
            gcm_tag = enc[-16:]

        # 64-byte alignment offsets
        metadata_offset = cls.HEADER_SIZE  # 128
        metadata_size = len(meta_bytes)

        graph_offset = (metadata_offset + metadata_size + 63) & ~63
        graph_size = len(graph_bytes)

        weights_offset = (graph_offset + graph_size + 63) & ~63
        weights_size = len(weights_blob)

        # Pack 128-byte header:
        # uint32 magic (0x5354564D)
        # uint16 v_major, uint16 v_minor
        # uint32 task_flag, uint32 prec_flag, uint32 is_enc
        # uint64 meta_off, uint64 meta_size
        # uint64 graph_off, uint64 graph_size
        # uint64 weights_off, uint64 weights_size
        # 12s iv, 16s tag, 32s reserved
        header_bytes = struct.pack(
            "<IHHIIIQQQQQQ12s16s32s",
            cls.MAGIC_NUMBER,
            1, 0,
            task_flag,
            precision_flag,
            is_encrypted,
            metadata_offset, metadata_size,
            graph_offset, graph_size,
            weights_offset, weights_size,
            gcm_iv,
            gcm_tag,
            b'\x00' * 32
        )
        assert len(header_bytes) == cls.HEADER_SIZE, f"Header size must be {cls.HEADER_SIZE}"

        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        with open(filepath, "wb") as f:
            f.write(header_bytes)
            f.write(meta_bytes)
            # Pad to graph_offset
            pad1 = graph_offset - (metadata_offset + metadata_size)
            if pad1 > 0:
                f.write(b'\x00' * pad1)

            f.write(graph_bytes)
            # Pad to weights_offset
            pad2 = weights_offset - (graph_offset + graph_size)
            if pad2 > 0:
                f.write(b'\x00' * pad2)

            f.write(weights_blob)

        file_size = os.path.getsize(filepath)
        res = {
            "filepath": filepath,
            "file_size_mb": file_size / (1024.0 * 1024.0),
            "num_tensors": len(graph_nodes),
            "precision": prec_lower,
            "weights_size_mb": weights_size / (1024.0 * 1024.0),
            "is_encrypted": bool(is_encrypted)
        }
        if encrypt:
            res["aes_key"] = aes_key
            res["gcm_iv"] = gcm_iv
            res["gcm_tag"] = gcm_tag
        return res

    @classmethod
    def export_to_onnx(
        cls,
        model: nn.Module,
        filepath: str,
        imgsz: int = 1024,
        opset: int = 17,
        fp16: bool = False,
        dynamic_axes: bool = False,
        fuse_reparam: bool = True,
        quantize_int8: bool = False,
    ) -> Dict[str, Any]:
        """
        Exports a fused STV-Net (v2 or v3) model to standard ONNX format for ONNX Runtime,
        TensorRT, CoreML, or NCNN edge deployment (e.g. Raspberry Pi 5 / Jetson / Apple M4).
        Defaults to static shape [1, 3, imgsz, imgsz] (opset 17, constant folding) for
        optimal graph memory planning; optionally produces a dynamic INT8 quantized ONNX copy.
        """
        export_model = cls.fuse_model_reparam(model) if fuse_reparam else copy.deepcopy(model)
        export_model = export_model.cpu().eval()

        class _STVOnnxWrapper(nn.Module):
            def __init__(self, net: nn.Module):
                super().__init__()
                self.net = net

            def forward(self, x: torch.Tensor):
                out = self.net(x)
                return out.pred_obj_logits, out.pred_boxes

        wrapper = _STVOnnxWrapper(export_model).eval()
        dummy = torch.randn(1, 3, imgsz, imgsz, dtype=torch.float32)
        if fp16:
            wrapper = wrapper.half()
            dummy = dummy.half()

        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        dyn = (
            {
                "images": {0: "batch", 2: "height", 3: "width"},
                "pred_obj_logits": {0: "batch"},
                "pred_boxes": {0: "batch"},
            }
            if dynamic_axes
            else None
        )
        with torch.no_grad():
            export_kwargs = dict(
                opset_version=opset,
                input_names=["images"],
                output_names=["pred_obj_logits", "pred_boxes"],
                dynamic_axes=dyn,
                do_constant_folding=True,
            )
            try:
                torch.onnx.export(wrapper, dummy, filepath, dynamo=False, **export_kwargs)
            except TypeError:
                torch.onnx.export(wrapper, dummy, filepath, **export_kwargs)

        file_size = os.path.getsize(filepath)
        res = {
            "filepath": filepath,
            "format": "onnx",
            "opset": opset,
            "imgsz": imgsz,
            "fp16": fp16,
            "static_shape": not dynamic_axes,
            "file_size_mb": file_size / (1024.0 * 1024.0),
        }

        if quantize_int8:
            int8_path = filepath[:-5] + "_int8.onnx" if filepath.endswith(".onnx") else filepath + "_int8.onnx"
            q_info = cls.quantize_onnx_int8(filepath, int8_path)
            res["int8_filepath"] = q_info["filepath"]
            res["int8_size_mb"] = q_info["file_size_mb"]

        return res

    @classmethod
    def quantize_onnx_int8(cls, onnx_fp32_path: str, onnx_int8_path: str) -> Dict[str, Any]:
        """Quantizes an exported ONNX model's Conv/MatMul/Gemm weights to INT8 while keeping DFL Softmax/TopK in FP32."""
        from onnxruntime.quantization import quantize_dynamic, QuantType
        os.makedirs(os.path.dirname(os.path.abspath(onnx_int8_path)), exist_ok=True)
        prep_path = onnx_int8_path + ".prep.onnx"
        src_for_quant = onnx_fp32_path
        try:
            from onnxruntime.quantization.shape_inference import quant_pre_process
            quant_pre_process(onnx_fp32_path, prep_path, skip_symbolic_shape=False)
            if os.path.isfile(prep_path):
                src_for_quant = prep_path
        except Exception:
            pass
        try:
            quantize_dynamic(
                model_input=src_for_quant,
                model_output=onnx_int8_path,
                weight_type=QuantType.QUInt8,
                op_types_to_quantize=["Conv", "MatMul", "Gemm"],
                per_channel=False,
            )
        finally:
            if os.path.isfile(prep_path):
                try:
                    os.remove(prep_path)
                except OSError:
                    pass
        return {
            "filepath": onnx_int8_path,
            "file_size_mb": os.path.getsize(onnx_int8_path) / (1024.0 * 1024.0),
        }
