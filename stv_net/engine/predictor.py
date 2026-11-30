# stv_net/engine/predictor.py
"""
SpaceTeknopoliVision - High-Performance Predictor & Inference Engine.
Handles:
1. Loading from .stvm or PyTorch checkpoint
2. Zero-Copy dynamic resolution inference
3. Confidence thresholding and box decoding
4. Dynamic instance segmentation mask decoding
"""

from typing import Dict, Any, List, Optional, Union, Tuple
import os
import json
import struct
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from stv_net.config import STVNetConfig
from stv_net.model import STVNet
from stv_net.model_v3 import (
    build_stvnet,
    remap_v3_key,
    remap_v3_state_dict,
    infer_v3_config_from_keys,
)
from stv_net.hal.device import select_optimal_device
from cryptography.hazmat.primitives.ciphers.aead import AESGCM


def pure_diou_nms(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    iou_thresh: float = 0.45,
    beta: float = 1.0,
    pre_nms_topk: int = 300,
) -> torch.Tensor:
    """
    High-Performance Zero-Stall Distance-IoU Non-Maximum Suppression (DIoU-NMS).
    DIoU = IoU - (rho^2(center_i, center_j) / c^2)^beta
    Penalizes shifted duplicate boxes centered on the same object while preserving
    distinct adjacent objects in dense scenes (e.g. clustered berries).
    Executes in vectorized CPU NumPy to eliminate GPU-CPU pipeline stalls.
    """
    if boxes.numel() == 0:
        return torch.empty((0,), dtype=torch.int64, device=boxes.device)

    device = boxes.device
    b_np = boxes.detach().to("cpu", dtype=torch.float32).numpy()
    s_np = scores.detach().to("cpu", dtype=torch.float32).numpy()

    order = s_np.argsort()[::-1]
    if pre_nms_topk is not None and pre_nms_topk > 0 and order.size > pre_nms_topk:
        order = order[:pre_nms_topk]

    x1 = b_np[:, 0]
    y1 = b_np[:, 1]
    x2 = b_np[:, 2]
    y2 = b_np[:, 3]
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break

        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])

        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        iou = inter / (areas[i] + areas[rest] - inter + 1e-7)

        # Enclosing box diagonal squared (c^2) and center distance squared (rho^2)
        enc_x1 = np.minimum(x1[i], x1[rest])
        enc_y1 = np.minimum(y1[i], y1[rest])
        enc_x2 = np.maximum(x2[i], x2[rest])
        enc_y2 = np.maximum(y2[i], y2[rest])
        c_sq = (enc_x2 - enc_x1) ** 2 + (enc_y2 - enc_y1) ** 2 + 1e-7
        rho_sq = (cx[i] - cx[rest]) ** 2 + (cy[i] - cy[rest]) ** 2
        dist_penalty = (rho_sq / c_sq) if beta == 1.0 else ((rho_sq / c_sq) ** beta)

        diou = iou - dist_penalty
        inds = np.where(diou <= iou_thresh)[0]
        order = rest[inds]

    return torch.tensor(keep, dtype=torch.int64, device=device)


def pure_nms(boxes: torch.Tensor, scores: torch.Tensor, iou_thresh: float = 0.45) -> torch.Tensor:
    """
    High-Performance Zero-Stall Non-Maximum Suppression (delegates to vectorized DIoU-NMS).
    """
    return pure_diou_nms(boxes, scores, iou_thresh=iou_thresh, beta=1.0, pre_nms_topk=300)


class STVMPredictor:
    """
    Inference predictor running on optimal hardware accelerator with Pre-NMS Top-K,
    class-wise & cross-class DIoU-NMS, full Conv+BN layer fusion, and native CUDA FP16 / CPU INT8.
    """

    def __init__(
        self,
        model_source: Union[str, nn.Module],
        device: Optional[torch.device] = None,
        conf_thresh: float = 0.22,
        iou_thresh: float = 0.55,
        aes_key: Optional[bytes] = None,
        enable_segm: Optional[bool] = None,
        cross_iou_thresh: float = 0.70,
        pre_nms_topk: int = 300,
        max_det: int = 300,
        use_fp16: Optional[bool] = None,
        quantize_cpu_int8: bool = False,
        prune_o2m: bool = True,
    ):
        self.device = torch.device(device) if device is not None else select_optimal_device()
        self.prune_o2m = bool(prune_o2m)
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        self.cross_iou_thresh = cross_iou_thresh
        self.pre_nms_topk = pre_nms_topk
        self.max_det = max_det
        self.enable_segm = enable_segm
        self._use_cuda_fp16 = (
            self.device.type == "cuda"
            and torch.cuda.is_available()
            and (bool(use_fp16) if use_fp16 is not None else True)
        )
        self.quantize_cpu_int8 = bool(quantize_cpu_int8)

        self._onnx_delegate = None
        self._temporal_tracker = None

        if isinstance(model_source, str) and model_source.lower().endswith(".onnx"):
            from stv_net.engine.onnx_predictor import STVONNXPredictor
            self._onnx_delegate = STVONNXPredictor(
                onnx_path=model_source,
                device=self.device,
                conf_thresh=self.conf_thresh,
                iou_thresh=self.iou_thresh,
                cross_iou_thresh=self.cross_iou_thresh,
                pre_nms_topk=self.pre_nms_topk,
                max_det=self.max_det,
            )
            self.model = None
            self.metadata = {"format": "onnx", "filepath": model_source}
            return

        # Guard against external libraries (e.g. external runtime libraries) throttling global CPU threads to 4 on multi-core hosts
        if self.device.type == "cpu" and torch.get_num_threads() <= 4 and (os.cpu_count() or 1) >= 8:
            torch.set_num_threads(min(16, os.cpu_count() or 16))

        if isinstance(model_source, nn.Module):
            self.model = model_source.eval()
            if hasattr(self.model, "fuse_for_inference"):
                self.model.fuse_for_inference(fuse_bn=True)
            self.model = self.model.to(self.device).eval()
            self.metadata = getattr(self.model, "metadata", {})
            if self.enable_segm is not None and hasattr(self.model, "config"):
                self.model.config.enable_segm = self.enable_segm
        elif isinstance(model_source, str) and model_source.endswith(".stvm"):
            self.model, self.metadata = self._load_from_stvm(model_source, aes_key=aes_key)
            if self.enable_segm is not None and hasattr(self.model, "config"):
                self.model.config.enable_segm = self.enable_segm
        elif isinstance(model_source, str) and (model_source.endswith(".pt") or model_source.endswith(".pth")):
            self.model, self.metadata = self._load_from_pytorch(model_source)
            if self.enable_segm is not None and hasattr(self.model, "config"):
                self.model.config.enable_segm = self.enable_segm
        else:
            raise ValueError(f"Unsupported model source: {model_source}")

        if self.quantize_cpu_int8 and self.device.type == "cpu":
            try:
                self.model = torch.ao.quantization.quantize_dynamic(
                    self.model, {nn.Linear}, dtype=torch.qint8
                )
            except Exception:
                pass

    def _load_from_stvm(
        self,
        stvm_path: str,
        aes_key: Optional[bytes] = None
    ) -> Tuple[nn.Module, Dict[str, Any]]:
        with open(stvm_path, "rb") as f:
            header_bytes = f.read(128)
            (
                magic, v_maj, v_min, task_flag, prec_flag, is_enc,
                meta_off, meta_sz, graph_off, graph_sz, weights_off, weights_sz,
                gcm_iv, gcm_tag, _
            ) = struct.unpack("<IHHIIIQQQQQQ12s16s32s", header_bytes)

            assert magic == 0x5354564D, "Invalid STVM file format magic!"

            # Read metadata
            f.seek(meta_off)
            meta_json = json.loads(f.read(meta_sz).decode("utf-8"))

            # Read graph
            f.seek(graph_off)
            graph_nodes = json.loads(f.read(graph_sz).decode("utf-8"))

            # Read weights blob
            f.seek(weights_off)
            weights_blob = f.read(weights_sz)

        # Decrypt weights if AES-256-GCM is active
        if is_enc == 1:
            if aes_key is None:
                raise ValueError("Model is AES-256-GCM encrypted! Please supply aes_key to STVMPredictor.")
            aesgcm = AESGCM(aes_key)
            weights_blob = aesgcm.decrypt(gcm_iv, weights_blob + gcm_tag, None)

        # Reconstruct PyTorch model
        has_segm = (task_flag in [2, 3])
        if self.enable_segm is not None:
            has_segm = self.enable_segm

        cfg = STVNetConfig.get_variant(
            variant=meta_json.get("model_variant", "nano"),
            num_obj_classes=meta_json.get("num_obj_classes", 2),
            num_segm_classes=meta_json.get("num_segm_classes", 2),
            enable_segm=has_segm
        )
        node_names = {remap_v3_key(n["name"]) for n in graph_nodes}
        node_shapes = {remap_v3_key(n["name"]): tuple(n["shape"]) for n in graph_nodes}
        cfg = infer_v3_config_from_keys(cfg, node_names, shapes=node_shapes, meta_json=meta_json)
        model = build_stvnet(cfg)
        if meta_json.get("fused_reparam", False):
            if getattr(cfg, "arch_version", "v2") == "v3":
                model.fuse_for_inference(fuse_bn=True, prune_o2m=True)
            else:
                already_bn_fused = ("down_2_to_3.bn.weight" not in node_names)
                model.fuse_for_inference(fuse_bn=already_bn_fused)

        # Load weights from blob
        state_dict = {}
        for node in graph_nodes:
            orig_name = node["name"]
            name = remap_v3_key(orig_name)
            shape = tuple(node["shape"])
            offset = node["offset"]
            size_bytes = node["size_bytes"]
            raw = weights_blob[offset:offset + size_bytes]
            node_dtype_str = node.get("dtype", "")

            if "int64" in node_dtype_str:
                arr = np.frombuffer(raw, dtype=np.int64).reshape(shape)
                tensor = torch.from_numpy(arr.copy())
            elif "int32" in node_dtype_str:
                arr = np.frombuffer(raw, dtype=np.int32).reshape(shape)
                tensor = torch.from_numpy(arr.copy())
            elif "bool" in node_dtype_str:
                arr = np.frombuffer(raw, dtype=np.bool_).reshape(shape)
                tensor = torch.from_numpy(arr.copy())
            elif prec_flag == 1:
                # FP16
                arr = np.frombuffer(raw, dtype=np.float16).reshape(shape)
                tensor = torch.from_numpy(arr.copy()).float()
            elif prec_flag == 2:
                # INT8
                arr = np.frombuffer(raw, dtype=np.int8).reshape(shape)
                scale = meta_json.get("quant_scales", {}).get(orig_name, meta_json.get("quant_scales", {}).get(name, 1.0))
                tensor = torch.from_numpy(arr.copy()).float() * scale
            else:
                # FP32
                arr = np.frombuffer(raw, dtype=np.float32).reshape(shape)
                tensor = torch.from_numpy(arr.copy())

            state_dict[name] = tensor

        model.load_state_dict(state_dict, strict=False)
        model.eval()
        # Post-load full Conv+BN fusion (also upgrades legacy v1 .stvm files in memory with zero accuracy loss)
        model.fuse_for_inference(fuse_bn=True)
        model = model.to(self.device).eval()
        if "names" in meta_json and meta_json["names"]:
            model.names = meta_json["names"]
        elif "names" in meta_json.get("custom", {}):
            model.names = meta_json["custom"]["names"]
        return model, meta_json

    def _load_from_pytorch(self, pt_path: str) -> Tuple[nn.Module, Dict[str, Any]]:
        ckpt = torch.load(pt_path, map_location=self.device, weights_only=False)
        state_dict = ckpt.get("model_state_dict", ckpt)
        saved_cfg = ckpt.get("config")
        model_cfg = ckpt.get("model_config")

        if isinstance(saved_cfg, STVNetConfig):
            cfg = saved_cfg
        elif isinstance(model_cfg, STVNetConfig):
            cfg = model_cfg
        elif isinstance(saved_cfg, dict):
            nc = ckpt.get("num_classes", 1)
            enable_seg = self.enable_segm if self.enable_segm is not None else ckpt.get("enable_segm", ckpt.get("task") == "segment")
            cfg = STVNetConfig.get_variant(
                variant=saved_cfg.get("model", "nano"),
                num_obj_classes=nc,
                num_segm_classes=nc,
                enable_segm=enable_seg
            )
        else:
            nc = ckpt.get("num_classes")
            if nc is None and "heads.obj_cls_head.weight" in state_dict:
                nc = state_dict["heads.obj_cls_head.weight"].shape[0]
            nc = nc if nc is not None else 1
            has_seg = self.enable_segm if self.enable_segm is not None else ckpt.get("enable_segm", ckpt.get("task") == "segment" or "heads.mask_feat_conv.weight" in state_dict)
            cfg = STVNetConfig.get_variant("nano", num_obj_classes=nc, num_segm_classes=nc, enable_segm=has_seg)

        if self.enable_segm is not None:
            cfg.enable_segm = self.enable_segm

        state_dict = remap_v3_state_dict(state_dict)
        sd_shapes = {k: tuple(v.shape) for k, v in state_dict.items() if hasattr(v, "shape")}
        cfg = infer_v3_config_from_keys(cfg, state_dict.keys(), shapes=sd_shapes)

        model = build_stvnet(cfg)
        model.load_state_dict(state_dict, strict=False)
        model.eval()
        if getattr(cfg, "arch_version", "v2") == "v3":
            model.fuse_for_inference(fuse_bn=True, prune_o2m=self.prune_o2m)
        else:
            model.fuse_for_inference(fuse_bn=True)
        model = model.to(self.device).eval()
        if "names" in ckpt and ckpt["names"]:
            model.names = ckpt["names"]
        return model, ckpt.get("metadata", {})

    @torch.inference_mode()
    def predict(
        self,
        image: Union[torch.Tensor, np.ndarray],
        orig_size: Optional[Tuple[int, int]] = None,
        iou_thresh: Optional[float] = None,
        tile_2x2: bool = False,
        tile_overlap: float = 0.15,
    ) -> Dict[str, Any]:
        """
        Runs inference on image and returns decoded bounding boxes, scores, labels, and masks.
        Uses native CUDA FP16/BF16 autocast when available, Pre-NMS Top-K filtering,
        and Class-Wise + Cross-Class DIoU-NMS to eliminate duplicate boxes while preserving clusters.
        Set tile_2x2=True for wide-angle / distant small-object yield counting mode.
        """
        if self._onnx_delegate is not None:
            self._onnx_delegate.conf_thresh = self.conf_thresh
            self._onnx_delegate.iou_thresh = self.iou_thresh
            return self._onnx_delegate.predict(image=image, orig_size=orig_size, iou_thresh=iou_thresh)

        if tile_2x2:
            return self.predict_tiled(
                image=image,
                orig_size=orig_size,
                overlap=tile_overlap,
                iou_thresh=iou_thresh,
            )
        if isinstance(image, np.ndarray):
            if orig_size is None:
                orig_size = (image.shape[0], image.shape[1])
            t = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)))
            x = t.unsqueeze(0).to(self.device, non_blocking=(self.device.type == "cuda")).float() / 255.0
        elif isinstance(image, torch.Tensor):
            if image.dim() == 3:
                x = image.unsqueeze(0).to(self.device)
            else:
                x = image.to(self.device)
            if x.dtype == torch.uint8:
                x = x.float() / 255.0
            if orig_size is None:
                orig_size = (x.shape[-2], x.shape[-1])
        else:
            raise TypeError("Unsupported image input type")

        # Forward pass (FP16 Tensor Cores for v3; BF16/FP32 for legacy v2 to prevent FP16 attention overflow)
        if self._use_cuda_fp16:
            is_v3_arch = getattr(getattr(self.model, "config", None), "arch_version", "v2") == "v3"
            amp_dtype = torch.float16 if is_v3_arch else (
                torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
            )
            if amp_dtype != torch.float32:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    outputs = self.model(x)
            else:
                outputs = self.model(x)
        else:
            outputs = self.model(x)

        # 1. Classification scores: [Q, num_classes]
        probs = outputs.pred_obj_logits[0].float().sigmoid()
        max_scores, labels = probs.max(dim=-1)

        # 2. Filter by confidence threshold + Pre-NMS Top-K cap (eliminates dense-frame latency spikes)
        keep_mask = (max_scores >= self.conf_thresh)
        cand_indices = torch.where(keep_mask)[0]
        if len(cand_indices) > self.pre_nms_topk:
            top_sub = torch.topk(max_scores[cand_indices], k=self.pre_nms_topk).indices
            cand_indices = cand_indices[top_sub]

        filtered_scores = max_scores[cand_indices]
        filtered_labels = labels[cand_indices]
        filtered_boxes  = outputs.pred_boxes[0].float()[cand_indices]  # [N_det, 4] in (cx, cy, w, h)

        # 3. Unnormalize boxes to (x1, y1, x2, y2) in pixel space
        h_orig, w_orig = orig_size
        if len(filtered_boxes) > 0:
            cx, cy, w, h = filtered_boxes.unbind(-1)
            x1 = ((cx - 0.5 * w) * w_orig).clamp(min=0, max=w_orig)
            y1 = ((cy - 0.5 * h) * h_orig).clamp(min=0, max=h_orig)
            x2 = ((cx + 0.5 * w) * w_orig).clamp(min=0, max=w_orig)
            y2 = ((cy + 0.5 * h) * h_orig).clamp(min=0, max=h_orig)
            xyxy_boxes = torch.stack([x1, y1, x2, y2], dim=-1)
        else:
            xyxy_boxes = torch.zeros(0, 4, device=self.device)

        # 4. NMS Handling:
        #    - Class-wise DIoU-NMS + Cross-Class Duplicate DIoU Suppression whenever effective_iou > 0.
        #    - For STVNet v3 raw NMS-Free mode, pass iou_thresh=0.0 explicitly.
        effective_iou = iou_thresh if iou_thresh is not None else self.iou_thresh
        keep_indices = None
        if self.conf_thresh > 0.0 and len(xyxy_boxes) > 0 and effective_iou is not None and effective_iou > 0:
            max_coord = max(w_orig, h_orig) * 2.0
            offsets = filtered_labels.float() * max_coord
            boxes_for_nms = xyxy_boxes + offsets.unsqueeze(1)
            keep_indices = pure_diou_nms(
                boxes_for_nms, filtered_scores, iou_thresh=effective_iou, pre_nms_topk=self.pre_nms_topk
            )

            xyxy_boxes = xyxy_boxes[keep_indices]
            filtered_scores = filtered_scores[keep_indices]
            filtered_labels = filtered_labels[keep_indices]

            # Cross-Class Duplicate Suppression (DIoU):
            # Suppresses conflicting multi-class predictions on the exact same object (e.g. Unripe + raspberry).
            if len(xyxy_boxes) > 1 and self.cross_iou_thresh > 0:
                cross_keep = pure_diou_nms(
                    xyxy_boxes, filtered_scores, iou_thresh=self.cross_iou_thresh, pre_nms_topk=self.pre_nms_topk
                )
                xyxy_boxes = xyxy_boxes[cross_keep]
                filtered_scores = filtered_scores[cross_keep]
                filtered_labels = filtered_labels[cross_keep]
                keep_indices = keep_indices[cross_keep]

            if self.max_det > 0 and len(xyxy_boxes) > self.max_det:
                xyxy_boxes = xyxy_boxes[:self.max_det]
                filtered_scores = filtered_scores[:self.max_det]
                filtered_labels = filtered_labels[:self.max_det]
                keep_indices = keep_indices[:self.max_det]

        # 5. Filter and resize masks (if segmentation enabled)
        decoded_masks = None
        is_segm_active = self.enable_segm if self.enable_segm is not None else getattr(self.model.config, "enable_segm", False)
        if is_segm_active and outputs.pred_masks is not None:
            kept_mask_logits = outputs.pred_masks[0].float()[cand_indices]
            if len(kept_mask_logits) > 0:
                if keep_indices is not None:
                    kept_mask_logits = kept_mask_logits[keep_indices]
                if len(kept_mask_logits) > 0:
                    mask_probs = F.interpolate(
                        kept_mask_logits.unsqueeze(1).sigmoid(),
                        size=(h_orig, w_orig),
                        mode='bilinear',
                        align_corners=False
                    ).squeeze(1)
                    decoded_masks = (mask_probs >= 0.5).to(torch.uint8)
                else:
                    decoded_masks = torch.zeros(0, h_orig, w_orig, dtype=torch.uint8, device=self.device)
            else:
                decoded_masks = torch.zeros(0, h_orig, w_orig, dtype=torch.uint8, device=self.device)

        res = {
            "boxes": xyxy_boxes.cpu(),
            "scores": filtered_scores.cpu(),
            "labels": filtered_labels.cpu(),
            "masks": decoded_masks.cpu() if decoded_masks is not None else None,
            "num_detections": len(filtered_scores)
        }
        del x, outputs, xyxy_boxes, filtered_scores, filtered_labels, decoded_masks
        return res

    @torch.inference_mode()
    def predict_tiled(
        self,
        image: Union[torch.Tensor, np.ndarray],
        orig_size: Optional[Tuple[int, int]] = None,
        imgsz: int = 1024,
        overlap: float = 0.15,
        conf_thresh: Optional[float] = None,
        iou_thresh: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Batched Global + 2x2 Overlap Tiled Inference (5 views in a single GPU batch!).
        Designed for wide-angle canopy / distant small-object (<32x32 px) yield counting:
          - View 0: Full image resized to (imgsz, imgsz) -> captures medium/large objects cleanly.
          - Views 1..4: 2x2 overlapping tiles resized to (imgsz, imgsz) -> 2x effective resolution on tiny objects.
          - All 5 views run in ONE batched forward pass [5, 3, imgsz, imgsz], followed by unified DIoU-NMS.
        """
        if isinstance(image, np.ndarray):
            t_full = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)))
            x_full = t_full.unsqueeze(0).to(self.device, non_blocking=(self.device.type == "cuda")).float() / 255.0
            h_in, w_in = image.shape[0], image.shape[1]
        elif isinstance(image, torch.Tensor):
            x_full = image.unsqueeze(0).to(self.device) if image.dim() == 3 else image.to(self.device)
            if x_full.dtype == torch.uint8:
                x_full = x_full.float() / 255.0
            h_in, w_in = x_full.shape[-2], x_full.shape[-1]
        else:
            raise TypeError("Unsupported image input type for predict_tiled")

        h_orig, w_orig = orig_size if orig_size is not None else (h_in, w_in)
        eff_conf = conf_thresh if conf_thresh is not None else max(self.conf_thresh, 0.30)
        eff_iou = iou_thresh if iou_thresh is not None else self.iou_thresh

        # Build 5-view batch on device: [Global, Top-Left, Top-Right, Bot-Left, Bot-Right]
        tw = max(1, int(round(w_in * (0.5 + 0.5 * overlap))))
        th = max(1, int(round(h_in * (0.5 + 0.5 * overlap))))
        xs = [0, max(0, w_in - tw)]
        ys = [0, max(0, h_in - th)]

        views = [F.interpolate(x_full, size=(imgsz, imgsz), mode="bilinear", align_corners=False)]
        tile_rects: List[Tuple[int, int, int, int]] = [(0, 0, w_in, h_in)]
        for y0 in ys:
            for x0 in xs:
                crop = x_full[:, :, y0:y0 + th, x0:x0 + tw]
                views.append(F.interpolate(crop, size=(imgsz, imgsz), mode="bilinear", align_corners=False))
                tile_rects.append((x0, y0, tw, th))

        batch_x = torch.cat(views, dim=0)  # [5, 3, imgsz, imgsz]

        if self._use_cuda_fp16:
            is_v3_arch = getattr(getattr(self.model, "config", None), "arch_version", "v2") == "v3"
            amp_dtype = torch.float16 if is_v3_arch else (
                torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
            )
            if amp_dtype != torch.float32:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    outputs = self.model(batch_x)
            else:
                outputs = self.model(batch_x)
        else:
            outputs = self.model(batch_x)

        scale_x = float(w_orig) / float(w_in)
        scale_y = float(h_orig) / float(h_in)
        all_boxes, all_scores, all_labels = [], [], []

        probs_all = outputs.pred_obj_logits.float().sigmoid()  # [5, Q, C]
        boxes_all = outputs.pred_boxes.float()                 # [5, Q, 4]

        for v_idx, (x0, y0, vw, vh) in enumerate(tile_rects):
            max_s, lbls = probs_all[v_idx].max(dim=-1)
            mask = max_s >= eff_conf
            if not mask.any():
                continue
            s_v = max_s[mask]
            l_v = lbls[mask]
            b_v = boxes_all[v_idx][mask]
            cx, cy, bw, bh = b_v.unbind(-1)
            x1 = ((cx - 0.5 * bw) * vw + x0) * scale_x
            y1 = ((cy - 0.5 * bh) * vh + y0) * scale_y
            x2 = ((cx + 0.5 * bw) * vw + x0) * scale_x
            y2 = ((cy + 0.5 * bh) * vh + y0) * scale_y
            xyxy = torch.stack([
                x1.clamp(0.0, float(w_orig)),
                y1.clamp(0.0, float(h_orig)),
                x2.clamp(0.0, float(w_orig)),
                y2.clamp(0.0, float(h_orig)),
            ], dim=-1)
            all_boxes.append(xyxy)
            all_scores.append(s_v)
            all_labels.append(l_v)

        if not all_boxes:
            empty_b = torch.zeros((0, 4), dtype=torch.float32)
            empty_s = torch.zeros((0,), dtype=torch.float32)
            empty_l = torch.zeros((0,), dtype=torch.int64)
            return {"boxes": empty_b, "scores": empty_s, "labels": empty_l, "masks": None, "num_detections": 0}

        merged_boxes = torch.cat(all_boxes, dim=0)
        merged_scores = torch.cat(all_scores, dim=0)
        merged_labels = torch.cat(all_labels, dim=0)

        if eff_iou is not None and eff_iou > 0 and len(merged_boxes) > 1:
            max_coord = max(w_orig, h_orig) * 2.0
            offsets = merged_labels.float() * max_coord
            keep = pure_diou_nms(merged_boxes + offsets.unsqueeze(1), merged_scores, iou_thresh=eff_iou, pre_nms_topk=1200)
            merged_boxes, merged_scores, merged_labels = merged_boxes[keep], merged_scores[keep], merged_labels[keep]

            if len(merged_boxes) > 1 and self.cross_iou_thresh > 0:
                ck = pure_diou_nms(merged_boxes, merged_scores, iou_thresh=self.cross_iou_thresh, pre_nms_topk=1200)
                merged_boxes, merged_scores, merged_labels = merged_boxes[ck], merged_scores[ck], merged_labels[ck]

        if self.max_det > 0 and len(merged_boxes) > self.max_det:
            merged_boxes = merged_boxes[:self.max_det]
            merged_scores = merged_scores[:self.max_det]
            merged_labels = merged_labels[:self.max_det]

        return {
            "boxes": merged_boxes.cpu(),
            "scores": merged_scores.cpu(),
            "labels": merged_labels.cpu(),
            "masks": None,
            "num_detections": len(merged_scores),
        }

    def enable_temporal_smoothing(
        self,
        ema_alpha: float = 0.65,
        min_hits: int = 2,
        max_age: int = 4,
        high_thresh: Optional[float] = None,
        low_thresh: float = 0.14,
    ) -> None:
        """Activates lightweight (<0.5 ms CPU) Kalman + Phase-Correlation + EMA video box stabilization."""
        from stv_net.tracker.temporal_tracker import STVTemporalTracker
        self._temporal_tracker = STVTemporalTracker(
            high_thresh=high_thresh if high_thresh is not None else max(0.25, self.conf_thresh),
            low_thresh=low_thresh,
            max_age=max_age,
            min_hits=min_hits,
            skip_interval=1,
            box_ema_alpha=ema_alpha,
        )

    def reset_temporal_smoothing(self) -> None:
        self._temporal_tracker = None

    def stabilize_detections(
        self,
        det_res: Dict[str, Any],
        frame_rgb: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Applies STVTemporalTracker 8D Kalman + EMA smoothing to a single frame's raw detection dict."""
        if self._temporal_tracker is None:
            self.enable_temporal_smoothing()
        boxes_np = det_res["boxes"].detach().cpu().numpy() if isinstance(det_res["boxes"], torch.Tensor) else np.asarray(det_res["boxes"])
        scores_np = det_res["scores"].detach().cpu().numpy() if isinstance(det_res["scores"], torch.Tensor) else np.asarray(det_res["scores"])
        labels_np = det_res["labels"].detach().cpu().numpy() if isinstance(det_res["labels"], torch.Tensor) else np.asarray(det_res["labels"])

        tracks = self._temporal_tracker.update(
            boxes=boxes_np,
            scores=scores_np,
            class_ids=labels_np,
            frame_rgb=frame_rgb,
        )
        if not tracks:
            return {
                "boxes": torch.zeros((0, 4), dtype=torch.float32),
                "scores": torch.zeros((0,), dtype=torch.float32),
                "labels": torch.zeros((0,), dtype=torch.int64),
                "track_ids": torch.zeros((0,), dtype=torch.int64),
                "masks": None,
                "num_detections": 0,
            }
        b_out = np.stack([t.box_xyxy for t in tracks], axis=0).astype(np.float32)
        s_out = np.array([t.score for t in tracks], dtype=np.float32)
        l_out = np.array([t.class_id for t in tracks], dtype=np.int64)
        id_out = np.array([t.track_id for t in tracks], dtype=np.int64)
        return {
            "boxes": torch.from_numpy(b_out),
            "scores": torch.from_numpy(s_out),
            "labels": torch.from_numpy(l_out),
            "track_ids": torch.from_numpy(id_out),
            "masks": None,
            "num_detections": len(tracks),
        }

