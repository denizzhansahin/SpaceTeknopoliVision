"""
SpaceTeknopoliVision - Zero-Target Aware Dataset & Collate Architecture.
Handles positive multiple-object ground truths and zero-byte negative backgrounds
in the same batch without tensor dimension mismatch crashes.
"""

import os
import torch
import numpy as np
from torch.utils.data import Dataset
from typing import List, Tuple, Dict, Any, Optional


class STVZeroTargetDataset(Dataset):
    """
    Robust Dataset reader handling both multi-object ground truths and
    zero-byte negative background scenes.
    """

    def __init__(
        self,
        img_dir: str,
        label_dir: Optional[str] = None,
        img_size: Tuple[int, int] = (640, 640),
        samples: Optional[List[Tuple[str, str, bool]]] = None,
    ):
        self.img_dir = img_dir
        self.label_dir = label_dir if label_dir else img_dir
        self.img_size = img_size
        if samples is not None:
            self.samples = samples
        elif os.path.exists(self.img_dir):
            self.samples = self._scan_dataset()
        else:
            self.samples = []

    def _scan_dataset(self) -> List[Tuple[str, str, bool]]:
        valid_exts = ('.jpg', '.jpeg', '.png', '.webp', '.bmp', '.ppm')
        samples = []
        neg_count = 0
        pos_count = 0

        if not os.path.isdir(self.img_dir):
            return samples

        for fname in sorted(os.listdir(self.img_dir)):
            if not fname.lower().endswith(valid_exts):
                continue
            img_path = os.path.join(self.img_dir, fname)
            base_id = os.path.splitext(fname)[0]
            lbl_path = os.path.join(self.label_dir, f"{base_id}.txt")

            # Check if negative: file missing or 0 bytes
            is_negative = (not os.path.exists(lbl_path)) or (os.path.getsize(lbl_path) == 0)
            if is_negative:
                neg_count += 1
            else:
                pos_count += 1
            samples.append((img_path, lbl_path, is_negative))

        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        img_path, lbl_path, is_negative = self.samples[idx]
        image_tensor = self._read_and_letterbox(img_path)

        boxes_and_classes = []
        if not is_negative and os.path.isfile(lbl_path):
            with open(lbl_path, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    tokens = line.strip().split()
                    if len(tokens) >= 5:
                        try:
                            cls_id = float(tokens[0])
                            cx, cy, w, h = map(float, tokens[1:5])
                            if w > 1e-4 and h > 1e-4:
                                boxes_and_classes.append([cls_id, cx, cy, w, h])
                        except ValueError:
                            continue

        if len(boxes_and_classes) > 0:
            targets = torch.tensor(boxes_and_classes, dtype=torch.float32)
            is_neg_final = False
        else:
            # Mathematical Zero-Target Tensor: shape [0, 5]
            targets = torch.zeros((0, 5), dtype=torch.float32)
            is_neg_final = True

        meta = {"path": img_path, "is_negative": is_neg_final}
        return image_tensor, targets, meta

    def _read_and_letterbox(self, path: str) -> torch.Tensor:
        """Reads image and letterboxes to (3, H, W) normalized tensor using native STV-CV."""
        if not os.path.isfile(path):
            return torch.zeros((3, self.img_size[0], self.img_size[1]), dtype=torch.float32)

        try:
            import spaceteknopolivision.cv as stv_cv
            rgb = stv_cv.imread(path)
            boxed, _, _ = stv_cv.letterbox(rgb, (self.img_size[1], self.img_size[0]), color=(114, 114, 114), auto=False)
            t = torch.from_numpy(boxed.transpose(2, 0, 1)).float() / 255.0
            return t
        except Exception:
            return torch.zeros((3, self.img_size[0], self.img_size[1]), dtype=torch.float32)


def stv_collate_fn(
    batch: List[Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]]
) -> Tuple[torch.Tensor, List[torch.Tensor], List[Dict[str, Any]]]:
    """
    Collate function capable of packing variable-target samples (including [0, 5] negatives)
    without PyTorch equal-size tensor stack errors.
    """
    images = torch.stack([item[0] for item in batch], dim=0)
    targets = [item[1] for item in batch]  # List of [M_i, 5] tensors
    metas = [item[2] for item in batch]
    return images, targets, metas
