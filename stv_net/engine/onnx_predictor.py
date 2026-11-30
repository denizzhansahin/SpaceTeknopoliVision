"""
SpaceTeknopoliVision - High-Speed ONNX Runtime Edge Predictor (FP32 & INT8).
Designed for CPU / Edge deployments (Raspberry Pi 5 ARM64 Cortex-A76, x86 AVX512, Jetson)
with <220 MB standalone RAM, full graph fusion, and drop-in parity with STVMPredictor.
"""

import os
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import torch


class STVONNXPredictor:
    """
    Lightweight ONNX Runtime inference engine producing exact STVMPredictor-compatible outputs.
    """

    def __init__(
        self,
        onnx_path: str,
        device: Optional[Union[str, torch.device]] = None,
        conf_thresh: float = 0.22,
        iou_thresh: float = 0.55,
        cross_iou_thresh: float = 0.70,
        pre_nms_topk: int = 300,
        max_det: int = 300,
        intra_op_threads: Optional[int] = None,
    ):
        import onnxruntime as ort

        self.onnx_path = str(onnx_path)
        self.conf_thresh = float(conf_thresh)
        self.iou_thresh = float(iou_thresh)
        self.cross_iou_thresh = float(cross_iou_thresh)
        self.pre_nms_topk = int(pre_nms_topk)
        self.max_det = int(max_det)

        dev_str = str(device).lower() if device is not None else "cpu"
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_opts.enable_cpu_mem_arena = True
        sess_opts.enable_mem_pattern = True

        if intra_op_threads is not None and int(intra_op_threads) > 0:
            sess_opts.intra_op_num_threads = int(intra_op_threads)
            sess_opts.inter_op_num_threads = 1
        else:
            sess_opts.intra_op_num_threads = min(16, max(1, (os.cpu_count() or 4)))
            sess_opts.inter_op_num_threads = 1

        avail = ort.get_available_providers()
        if "cuda" in dev_str and "CUDAExecutionProvider" in avail:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            self.device = torch.device("cuda")
        else:
            providers = ["CPUExecutionProvider"]
            self.device = torch.device("cpu")

        self.session = ort.InferenceSession(self.onnx_path, sess_options=sess_opts, providers=providers)
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.input_dtype = np.float16 if "float16" in inp.type else np.float32
        shp = inp.shape
        self.static_hw: Optional[Tuple[int, int]] = (
            (int(shp[2]), int(shp[3]))
            if (len(shp) == 4 and isinstance(shp[2], int) and isinstance(shp[3], int))
            else None
        )

    def predict(
        self,
        image: Union[np.ndarray, torch.Tensor],
        orig_size: Optional[Tuple[int, int]] = None,
        iou_thresh: Optional[float] = None,
    ) -> Dict[str, Any]:
        from stv_net.engine.predictor import pure_diou_nms

        if isinstance(image, torch.Tensor):
            arr = image.detach().cpu().numpy()
            if arr.ndim == 4:
                arr = arr[0]
            if arr.shape[0] == 3:
                h_in, w_in = arr.shape[1], arr.shape[2]
                chw = arr.astype(self.input_dtype)
                if chw.max() > 1.5:
                    chw = chw * (1.0 / 255.0)
            else:
                h_in, w_in = arr.shape[0], arr.shape[1]
                chw = np.ascontiguousarray(arr.transpose(2, 0, 1), dtype=self.input_dtype) * (1.0 / 255.0)
        elif isinstance(image, np.ndarray):
            h_in, w_in = image.shape[0], image.shape[1]
            if self.static_hw is not None and (h_in, w_in) != self.static_hw:
                from spaceteknopolivision.cv import resize as stv_resize
                image_proc = stv_resize(image, (self.static_hw[1], self.static_hw[0]))
            else:
                image_proc = image
            chw = np.ascontiguousarray(image_proc.transpose(2, 0, 1), dtype=self.input_dtype) * np.dtype(self.input_dtype).type(1.0 / 255.0)
        else:
            raise TypeError("Unsupported image input type for STVONNXPredictor")

        h_orig, w_orig = orig_size if orig_size is not None else (h_in, w_in)
        inp_batch = np.expand_dims(chw, axis=0)

        logits_np, boxes_np = self.session.run(None, {self.input_name: inp_batch})
        logits = logits_np[0].astype(np.float32)  # [Q, C]
        boxes_norm = boxes_np[0].astype(np.float32)  # [Q, 4] cxcywh

        # Numerically stable sigmoid
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))
        max_scores = probs.max(axis=-1)
        labels = probs.argmax(axis=-1).astype(np.int64)

        keep_mask = max_scores >= self.conf_thresh
        cand_idx = np.where(keep_mask)[0]
        if cand_idx.size == 0:
            return {
                "boxes": torch.zeros((0, 4), dtype=torch.float32),
                "scores": torch.zeros((0,), dtype=torch.float32),
                "labels": torch.zeros((0,), dtype=torch.int64),
                "masks": None,
                "num_detections": 0,
            }

        if cand_idx.size > self.pre_nms_topk:
            top_sub = np.argpartition(-max_scores[cand_idx], self.pre_nms_topk)[: self.pre_nms_topk]
            cand_idx = cand_idx[top_sub]

        f_scores = torch.from_numpy(max_scores[cand_idx].copy())
        f_labels = torch.from_numpy(labels[cand_idx].copy())
        b_sel = boxes_norm[cand_idx]

        cx, cy, bw, bh = b_sel[:, 0], b_sel[:, 1], b_sel[:, 2], b_sel[:, 3]
        x1 = np.clip((cx - 0.5 * bw) * w_orig, 0.0, float(w_orig))
        y1 = np.clip((cy - 0.5 * bh) * h_orig, 0.0, float(h_orig))
        x2 = np.clip((cx + 0.5 * bw) * w_orig, 0.0, float(w_orig))
        y2 = np.clip((cy + 0.5 * bh) * h_orig, 0.0, float(h_orig))
        xyxy = torch.from_numpy(np.stack([x1, y1, x2, y2], axis=-1).astype(np.float32))

        eff_iou = iou_thresh if iou_thresh is not None else self.iou_thresh
        if self.conf_thresh > 0.0 and eff_iou is not None and eff_iou > 0.0 and len(xyxy) > 1:
            max_coord = max(w_orig, h_orig) * 2.0
            offsets = f_labels.float() * max_coord
            keep = pure_diou_nms(xyxy + offsets.unsqueeze(1), f_scores, iou_thresh=eff_iou, pre_nms_topk=self.pre_nms_topk)
            xyxy, f_scores, f_labels = xyxy[keep], f_scores[keep], f_labels[keep]

            if len(xyxy) > 1 and self.cross_iou_thresh > 0.0:
                ck = pure_diou_nms(xyxy, f_scores, iou_thresh=self.cross_iou_thresh, pre_nms_topk=self.pre_nms_topk)
                xyxy, f_scores, f_labels = xyxy[ck], f_scores[ck], f_labels[ck]

        if self.max_det > 0 and len(xyxy) > self.max_det:
            xyxy = xyxy[: self.max_det]
            f_scores = f_scores[: self.max_det]
            f_labels = f_labels[: self.max_det]

        return {
            "boxes": xyxy,
            "scores": f_scores,
            "labels": f_labels,
            "masks": None,
            "num_detections": len(f_scores),
        }
