# stv_net/dataset/dual_dataset.py
"""
SpaceTeknopoliVision - Dual-Mode Dataset Pipeline.
Supports both object detection (labels_obj) bounding boxes
and instance segmentation (labels_segm) arbitrary polygons.
"""

from __future__ import annotations
from typing import List, Dict, Any, Tuple, Optional
import os
import glob
import json
import numpy as np
import torch
from torch.utils.data import Dataset


def rasterize_polygon_numpy(polygon: np.ndarray, height: int, width: int) -> np.ndarray:
    """
    Pure NumPy scanline polygon rasterizer into a binary mask of shape [height, width].
    polygon: [N, 2] array of normalized coordinates (x, y) in [0, 1].
    """
    mask = np.zeros((height, width), dtype=np.float32)
    num_pts = len(polygon)
    if num_pts < 3:
        return mask

    pts = np.clip(polygon * np.array([width - 1, height - 1], dtype=np.float32), 0, [width - 1, height - 1])
    min_y = int(np.floor(pts[:, 1].min()))
    max_y = int(np.ceil(pts[:, 1].max()))

    for y in range(max_y - min_y + 1):
        scan_y = min_y + y
        intersections = []
        for i in range(num_pts):
            p1 = pts[i]
            p2 = pts[(i + 1) % num_pts]

            if (p1[1] <= scan_y < p2[1]) or (p2[1] <= scan_y < p1[1]):
                if abs(p2[1] - p1[1]) > 1e-6:
                    x_int = p1[0] + (scan_y - p1[1]) * (p2[0] - p1[0]) / (p2[1] - p1[1])
                    intersections.append(x_int)

        intersections.sort()
        for k in range(0, len(intersections) - 1, 2):
            x_start = max(0, int(np.ceil(intersections[k])))
            x_end = min(width - 1, int(np.floor(intersections[k + 1])))
            if x_start <= x_end:
                mask[scan_y, x_start:x_end + 1] = 1.0

    return mask


class STVDualDataset(Dataset):
    """
    Dual-mode dataset reading both bounding boxes (labels_obj)
    and polygon masks (labels_segm).
    """

    def __init__(
        self,
        root_dir: Optional[str] = None,
        samples: Optional[List[Dict[str, Any]]] = None,
        img_size: Tuple[int, int] = (640, 640),
        mask_size: Tuple[int, int] = (160, 160),
        images_dir: Optional[str] = None,
        labels_dir: Optional[str] = None,
        num_classes: Optional[int] = None,
        enable_segm: bool = True,
        class_names: Optional[Dict[int, str]] = None,
        augment: bool = False,
        auto_pseudo_mask: bool = False,
        augment_inpaint: bool = False,
        mosaic_prob: float = 0.5,
        copy_paste_prob: float = 0.3,
    ):
        """
        Args:
            root_dir: Path to directory containing images/, labels_obj/, and labels_segm/
            samples: Direct in-memory list of sample dicts (useful for unit testing or streaming)
            img_size: (H, W) model input size
            mask_size: (H_m, W_m) mask output resolution (e.g. 1/4 of input)
            images_dir: Explicit path to images directory
            labels_dir: Explicit path to labels directory
            enable_segm: Whether to load and rasterize segmentation polygons (False for pure detection)
            class_names: Mapping from class ID to human-readable label
            auto_pseudo_mask: Synthesize masks for bbox-only datasets via Faz 17.3.C GrabCut
            augment_inpaint: Synthesize realistic occlusions via Faz 17.3.H Inpaint FMM
            mosaic_prob: Probability of 4-image Mosaic composition during training (detection mode)
            copy_paste_prob: Probability of minority/rare-class Copy-Paste augmentation during training
        """
        self.img_size = (int(img_size), int(img_size)) if isinstance(img_size, int) else (int(img_size[0]), int(img_size[1]))
        self.mask_size = (int(mask_size), int(mask_size)) if isinstance(mask_size, int) else (int(mask_size[0]), int(mask_size[1]))
        self.num_classes = num_classes
        self.enable_segm = enable_segm
        self.class_names = class_names if class_names is not None else {}
        self.augment = bool(augment)
        self.auto_pseudo_mask = bool(auto_pseudo_mask)
        self.augment_inpaint = bool(augment_inpaint)
        self.mosaic_prob = float(mosaic_prob) if augment else 0.0
        self.copy_paste_prob = float(copy_paste_prob) if augment else 0.0
        self._mosaic_enabled = bool(augment)
        self._rare_class_ids: List[int] = []
        self._rare_sample_indices: List[int] = []
        self.samples = []

        if samples is not None:
            self.samples = samples
        elif images_dir is not None and os.path.exists(images_dir):
            self._load_from_dirs(images_dir, labels_dir)
        elif root_dir is not None and os.path.exists(root_dir):
            self._load_from_disk(root_dir)

    def set_mosaic(self, enabled: bool) -> None:
        """Enables or disables 4-image Mosaic (typically disabled in last 15 epochs for tight box convergence)."""
        self._mosaic_enabled = bool(enabled)

    def set_rare_classes(self, class_ids: List[int]) -> None:
        """Configures minority class IDs (e.g. Buds, Flowers) for Copy-Paste oversampling."""
        self._rare_class_ids = [int(c) for c in class_ids]
        rare_set = set(self._rare_class_ids)
        self._rare_sample_indices = [
            i for i, s in enumerate(self.samples)
            if any(int(lbl) in rare_set for lbl in s.get("labels", []))
        ]

    def _preload_uint8_cache(self) -> None:
        """
        Preloads images into uint8 numpy arrays (e.g. 640x640x3 = 1.2 MB per image, total ~88 MB).
        """
        for item in self.samples:
            if "image" in item or "uint8_rgb" in item:
                continue
            p = item.get("image_path")
            if not p or not os.path.exists(p):
                continue
            try:
                import spaceteknopolivision.cv as stv_cv
                rgb = stv_cv.imread(p)
                if rgb.shape[0] != self.img_size[0] or rgb.shape[1] != self.img_size[1]:
                    rgb = stv_cv.resize(rgb, (self.img_size[1], self.img_size[0]))
                item["uint8_rgb"] = rgb
            except Exception:
                pass

    def _try_load_coco_json(self, images_dir: str, labels_dir: Optional[str]) -> bool:
        """
        Attempts to find and load COCO format JSON annotations (e.g. grup1-segm-labels...json).
        """
        candidate_dirs = [images_dir]
        if labels_dir:
            candidate_dirs.append(labels_dir)
        candidate_dirs.append(os.path.dirname(os.path.abspath(images_dir)))
        if labels_dir:
            candidate_dirs.append(os.path.dirname(os.path.abspath(labels_dir)))

        json_files = []
        for d in candidate_dirs:
            if os.path.isdir(d):
                json_files.extend(glob.glob(os.path.join(d, "*.json")))
                json_files.extend(glob.glob(os.path.join(d, "*.JSON")))

        for j_path in set(json_files):
            try:
                with open(j_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict) and "annotations" in data and "images" in data:
                    loaded = self._parse_coco_dict(data, images_dir)
                    if loaded:
                        return True
            except Exception:
                continue
        return False

    def _parse_coco_dict(self, data: dict, images_dir: str) -> bool:
        cat_map = {}
        if "categories" in data:
            for c in data["categories"]:
                mapped_id = len(cat_map)
                cat_map[c["id"]] = mapped_id
                if not self.class_names:
                    self.class_names = {}
                self.class_names[mapped_id] = c.get("name", f"class_{c['id']}")

        img_map = {}
        for im in data["images"]:
            img_map[im["id"]] = im

        ann_by_img = {}
        for ann in data["annotations"]:
            img_id = ann.get("image_id")
            if img_id not in ann_by_img:
                ann_by_img[img_id] = []
            ann_by_img[img_id].append(ann)

        loaded_count = 0
        for img_id, im_info in img_map.items():
            fname = im_info.get("file_name", "")
            img_path = os.path.join(images_dir, fname)
            if not os.path.isfile(img_path):
                img_path = os.path.join(images_dir, os.path.basename(fname))
                if not os.path.isfile(img_path):
                    continue

            w_orig = float(im_info.get("width", 640))
            h_orig = float(im_info.get("height", 640))

            boxes = []
            labels = []
            polygons = []

            for ann in ann_by_img.get(img_id, []):
                raw_cat = ann.get("category_id", 0)
                cls_id = cat_map.get(raw_cat, 0)

                # Bounding box in COCO: [x_top_left, y_top_left, width, height]
                if "bbox" in ann and len(ann["bbox"]) == 4:
                    bx, by, bw, bh = ann["bbox"]
                    xc = (bx + bw * 0.5) / max(1.0, w_orig)
                    yc = (by + bh * 0.5) / max(1.0, h_orig)
                    w_norm = bw / max(1.0, w_orig)
                    h_norm = bh / max(1.0, h_orig)
                    boxes.append([xc, yc, w_norm, h_norm])
                    labels.append(cls_id)

                # Segmentation in COCO: [[x1, y1, x2, y2, ...]]
                if self.enable_segm and "segmentation" in ann:
                    seg = ann["segmentation"]
                    if isinstance(seg, list):
                        for poly_pts in seg:
                            if len(poly_pts) >= 6 and len(poly_pts) % 2 == 0:
                                poly_arr = np.array(poly_pts, dtype=np.float32).reshape(-1, 2)
                                poly_arr[:, 0] /= max(1.0, w_orig)
                                poly_arr[:, 1] /= max(1.0, h_orig)
                                polygons.append((cls_id, poly_arr))
                                if "bbox" not in ann:
                                    min_x, min_y = poly_arr[:, 0].min(), poly_arr[:, 1].min()
                                    max_x, max_y = poly_arr[:, 0].max(), poly_arr[:, 1].max()
                                    boxes.append([(min_x + max_x) / 2.0, (min_y + max_y) / 2.0, max_x - min_x, max_y - min_y])
                                    labels.append(cls_id)

            self.samples.append({
                "image_path": img_path,
                "labels": labels,
                "boxes": boxes,
                "polygons": polygons
            })
            loaded_count += 1
        return loaded_count > 0

    def _load_from_dirs(self, images_dir: str, labels_dir: Optional[str]) -> None:
        # 1. Attempt COCO format JSON if enabled or present
        if self._try_load_coco_json(images_dir, labels_dir):
            return

        # 2. Fall back to image folder and standard .txt label files
        extensions = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.ppm", "*.JPG", "*.JPEG", "*.PNG", "*.BMP")
        img_paths = []
        seen_paths = set()
        for ext in extensions:
            for p in glob.glob(os.path.join(images_dir, ext)):
                norm_p = os.path.normcase(os.path.abspath(p))
                if norm_p not in seen_paths:
                    seen_paths.add(norm_p)
                    img_paths.append(p)

        for img_p in sorted(img_paths):
            base_name = os.path.splitext(os.path.basename(img_p))[0]
            boxes = []
            labels = []
            polygons = []

            # Determine label path (search labels_dir first, then fall back to images_dir)
            candidate_paths = []
            if labels_dir and os.path.exists(labels_dir):
                candidate_paths.append(os.path.join(labels_dir, f"{base_name}.txt"))
                candidate_paths.append(os.path.join(labels_dir, f"{base_name}.TXT"))
            candidate_paths.append(os.path.join(images_dir, f"{base_name}.txt"))
            candidate_paths.append(os.path.join(images_dir, f"{base_name}.TXT"))

            found_lbl = None
            for p in candidate_paths:
                if os.path.isfile(p):
                    found_lbl = p
                    break

            if found_lbl and os.path.getsize(found_lbl) > 0:
                with open(found_lbl, "r", encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) in (5, 6):
                            # Standard Bounding Box: cls_id, xc, yc, w, h (optional conf)
                            cls_id = int(float(parts[0]))
                            xc, yc, w, h = map(float, parts[1:5])
                            labels.append(cls_id)
                            boxes.append([xc, yc, w, h])
                        elif len(parts) >= 7 and (len(parts) - 1) % 2 == 0:
                            # Standard Segmentation Polygon: cls_id, x1, y1, x2, y2, ...
                            cls_id = int(float(parts[0]))
                            coords = list(map(float, parts[1:]))
                            poly = np.array(coords, dtype=np.float32).reshape(-1, 2)
                            if self.enable_segm:
                                polygons.append((cls_id, poly))
                            else:
                                min_x, min_y = float(poly[:, 0].min()), float(poly[:, 1].min())
                                max_x, max_y = float(poly[:, 0].max()), float(poly[:, 1].max())
                                xc = (min_x + max_x) / 2.0
                                yc = (min_y + max_y) / 2.0
                                w = max_x - min_x
                                h = max_y - min_y
                                labels.append(cls_id)
                                boxes.append([xc, yc, w, h])

            self.samples.append({
                "image_path": img_p,
                "labels": labels,
                "boxes": boxes,
                "polygons": polygons,
                "is_negative": (len(boxes) == 0 and len(labels) == 0)
            })

    def _load_from_disk(self, root_dir: str) -> None:
        img_dir = os.path.join(root_dir, "images")
        obj_dir = os.path.join(root_dir, "labels_obj")
        segm_dir = os.path.join(root_dir, "labels_segm")

        extensions = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.ppm", "*.JPG", "*.JPEG", "*.PNG", "*.BMP")
        img_paths = []
        seen_paths = set()
        for ext in extensions:
            for p in glob.glob(os.path.join(img_dir, ext)):
                norm_p = os.path.normcase(os.path.abspath(p))
                if norm_p not in seen_paths:
                    seen_paths.add(norm_p)
                    img_paths.append(p)

        for img_p in sorted(img_paths):
            base_name = os.path.splitext(os.path.basename(img_p))[0]
            obj_txt = os.path.join(obj_dir, f"{base_name}.txt")
            segm_txt = os.path.join(segm_dir, f"{base_name}.txt")

            boxes = []
            labels = []
            polygons = []

            # 1. Read object detection boxes: [class_id, xc, yc, w, h]
            if os.path.exists(obj_txt):
                with open(obj_txt, "r") as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) in (5, 6):
                            cls_id = int(float(parts[0]))
                            xc, yc, w, h = map(float, parts[1:5])
                            labels.append(cls_id)
                            boxes.append([xc, yc, w, h])
                        elif len(parts) >= 7 and (len(parts) - 1) % 2 == 0:
                            cls_id = int(float(parts[0]))
                            coords = list(map(float, parts[1:]))
                            poly = np.array(coords, dtype=np.float32).reshape(-1, 2)
                            if self.enable_segm:
                                polygons.append((cls_id, poly))
                            else:
                                min_x, min_y = float(poly[:, 0].min()), float(poly[:, 1].min())
                                max_x, max_y = float(poly[:, 0].max()), float(poly[:, 1].max())
                                xc = (min_x + max_x) / 2.0
                                yc = (min_y + max_y) / 2.0
                                w = max_x - min_x
                                h = max_y - min_y
                                labels.append(cls_id)
                                boxes.append([xc, yc, w, h])

            # 2. Read segmentation polygons (only if enable_segm is True)
            if self.enable_segm and os.path.exists(segm_txt):
                with open(segm_txt, "r") as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) >= 7:
                            cls_id = int(float(parts[0]))
                            coords = list(map(float, parts[1:]))
                            poly = np.array(coords, dtype=np.float32).reshape(-1, 2)
                            polygons.append((cls_id, poly))

            self.samples.append({
                "image_path": img_p,
                "labels": labels,
                "boxes": boxes,
                "polygons": polygons
            })

    @staticmethod
    def generate_pseudo_mask_from_box(
        image_uint8: np.ndarray,
        box_norm: Tuple[float, float, float, float],
        mask_h: int,
        mask_w: int
    ) -> np.ndarray:
        """
        Synthesizes a weakly-supervised instance segmentation mask from a bounding box
        using Faz 17.3.C GrabCut graph-cut segmentation.
        """
        try:
            import spaceteknopolivision.cv as scv
            img_h, img_w = image_uint8.shape[:2]
            xc, yc, bw, bh = box_norm
            x1 = max(0, int((xc - 0.5 * bw) * img_w))
            y1 = max(0, int((yc - 0.5 * bh) * img_h))
            w = max(4, min(img_w - x1, int(bw * img_w)))
            h = max(4, min(img_h - y1, int(bh * img_h)))

            roi = (x1, y1, w, h)
            seg_map = scv.grabcut_segmentation(image_uint8, roi=roi, iterations=1)
            fg_bin = ((seg_map == 1) | (seg_map == 3)).astype(np.float32)
            if fg_bin.shape[0] != mask_h or fg_bin.shape[1] != mask_w:
                fg_bin = scv.resize(fg_bin, (mask_w, mask_h), interpolation="nearest")
            return fg_bin
        except Exception:
            xc, yc, bw, bh = box_norm
            x1 = max(0, int((xc - 0.5 * bw) * mask_w))
            y1 = max(0, int((yc - 0.5 * bh) * mask_h))
            x2 = min(mask_w, int((xc + 0.5 * bw) * mask_w))
            y2 = min(mask_h, int((yc + 0.5 * bh) * mask_h))
            m = np.zeros((mask_h, mask_w), dtype=np.float32)
            m[y1:y2, x1:x2] = 1.0
            return m

    def __len__(self) -> int:
        return len(self.samples)

    def _load_image_and_boxes(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Loads a single raw [3, H, W] image tensor plus (boxes, labels) without augmentations."""
        item = self.samples[idx]
        if "uint8_rgb" in item:
            arr = np.ascontiguousarray(item["uint8_rgb"].transpose(2, 0, 1))
            image = torch.from_numpy(arr)
        elif "image" in item:
            image = item["image"]
        elif "image_path" in item and os.path.exists(item["image_path"]):
            p = item["image_path"]
            if p.endswith(".ppm"):
                with open(p, "rb") as f:
                    _ = f.readline()
                    dims = f.readline().decode().strip().split()
                    while dims[0].startswith("#"):
                        dims = f.readline().decode().strip().split()
                    w, h = int(dims[0]), int(dims[1])
                    _ = f.readline()
                    data = np.frombuffer(f.read(), dtype=np.uint8).reshape((h, w, 3)).copy()
                    t = torch.from_numpy(np.ascontiguousarray(data.transpose(2, 0, 1)))
                    if t.shape[1] != self.img_size[0] or t.shape[2] != self.img_size[1]:
                        import torch.nn.functional as F
                        t = F.interpolate(t.unsqueeze(0).float(), size=self.img_size, mode='bilinear', align_corners=False).squeeze(0).to(torch.uint8)
                    image = t
            else:
                loaded = False
                try:
                    from PIL import Image
                    with Image.open(p) as pil_img:
                        rgb_img = pil_img.convert("RGB")
                        if rgb_img.size != (self.img_size[1], self.img_size[0]):
                            rgb_img = rgb_img.resize((self.img_size[1], self.img_size[0]), Image.BILINEAR)
                        arr = np.ascontiguousarray(np.array(rgb_img, dtype=np.uint8).transpose(2, 0, 1))
                        image = torch.from_numpy(arr)
                        loaded = True
                except Exception:
                    try:
                        import spaceteknopolivision.cv as stv_cv
                        rgb = stv_cv.imread(p)
                        if rgb.shape[0] != self.img_size[0] or rgb.shape[1] != self.img_size[1]:
                            rgb = stv_cv.resize(rgb, (self.img_size[1], self.img_size[0]))
                        arr = np.ascontiguousarray(rgb.transpose(2, 0, 1))
                        image = torch.from_numpy(arr)
                        loaded = True
                    except Exception:
                        pass
                if not loaded:
                    image = torch.zeros(3, self.img_size[0], self.img_size[1], dtype=torch.uint8)
        else:
            image = torch.zeros(3, self.img_size[0], self.img_size[1], dtype=torch.uint8)

        labels = torch.as_tensor(item.get("labels", []), dtype=torch.int64)
        boxes = torch.as_tensor(item.get("boxes", []), dtype=torch.float32)
        if boxes.numel() == 0:
            boxes = torch.zeros(0, 4, dtype=torch.float32)
        return image, boxes, labels

    def _apply_mosaic4(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pure-PyTorch 4-image Mosaic composition (zero external CV) for dense small-object robustness."""
        n = len(self.samples)
        indices = [idx] + [int(torch.randint(0, n, (1,)).item()) for _ in range(3)]
        if isinstance(self.img_size, (tuple, list)):
            ih, iw = int(self.img_size[0]), int(self.img_size[1])
        else:
            ih = iw = int(self.img_size)
        yc = int(round(ih * (0.30 + 0.40 * torch.rand(1).item())))
        xc = int(round(iw * (0.30 + 0.40 * torch.rand(1).item())))

        quads = [
            (0, 0, xc, yc),       # top-left
            (xc, 0, iw, yc),      # top-right
            (0, yc, xc, ih),      # bottom-left
            (xc, yc, iw, ih),     # bottom-right
        ]

        import torch.nn.functional as F
        canvas = None
        all_boxes = []
        all_labels = []

        for q_idx, (qx1, qy1, qx2, qy2) in zip(indices, quads):
            qw, qh = qx2 - qx1, qy2 - qy1
            if qw <= 4 or qh <= 4:
                continue
            img_q, bx_q, lbl_q = self._load_image_and_boxes(q_idx)
            if canvas is None:
                canvas = torch.full((3, ih, iw), 114 if img_q.dtype == torch.uint8 else 0.45, dtype=img_q.dtype)
            orig_dtype = img_q.dtype
            resized = F.interpolate(
                img_q.unsqueeze(0).float(), size=(qh, qw), mode="bilinear", align_corners=False
            ).squeeze(0)
            resized = resized.clamp(0, 255).to(orig_dtype) if orig_dtype == torch.uint8 else resized.clamp(0.0, 1.0)
            canvas[:, qy1:qy2, qx1:qx2] = resized

            if bx_q.numel() > 0:
                nb = bx_q.clone()
                nb[:, 0] = (bx_q[:, 0] * qw + qx1) / float(iw)
                nb[:, 1] = (bx_q[:, 1] * qh + qy1) / float(ih)
                nb[:, 2] = (bx_q[:, 2] * qw) / float(iw)
                nb[:, 3] = (bx_q[:, 3] * qh) / float(ih)
                valid = (nb[:, 2] > 0.004) & (nb[:, 3] > 0.004)
                if valid.any():
                    all_boxes.append(nb[valid])
                    all_labels.append(lbl_q[valid])

        if canvas is None:
            return self._load_image_and_boxes(idx)
        boxes_out = torch.cat(all_boxes, dim=0) if all_boxes else torch.zeros(0, 4, dtype=torch.float32)
        labels_out = torch.cat(all_labels, dim=0) if all_labels else torch.zeros(0, dtype=torch.int64)
        return canvas, boxes_out, labels_out

    def _apply_rare_copy_paste(
        self, image: torch.Tensor, boxes: torch.Tensor, labels: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pastes 1-3 minority-class (e.g. Buds, Flowers) object patches onto non-overlapping spots."""
        if not self._rare_sample_indices or not self._rare_class_ids:
            return image, boxes, labels
        src_idx = self._rare_sample_indices[int(torch.randint(0, len(self._rare_sample_indices), (1,)).item())]
        src_img, src_boxes, src_labels = self._load_image_and_boxes(src_idx)
        if src_boxes.numel() == 0:
            return image, boxes, labels

        rare_set = set(self._rare_class_ids)
        rare_mask = torch.tensor([int(l.item()) in rare_set for l in src_labels], dtype=torch.bool)
        if not rare_mask.any():
            return image, boxes, labels

        r_boxes = src_boxes[rare_mask]
        r_labels = src_labels[rare_mask]
        _, ih, iw = image.shape
        _, sh, sw = src_img.shape
        n_paste = min(3, len(r_boxes))
        perm = torch.randperm(len(r_boxes))[:n_paste]

        out_img = image.clone()
        new_boxes = [boxes] if boxes.numel() > 0 else []
        new_labels = [labels] if labels.numel() > 0 else []

        for p_i in perm:
            bx = r_boxes[p_i]
            lbl = r_labels[p_i:p_i + 1]
            sx1 = max(0, int((bx[0].item() - 0.5 * bx[2].item()) * sw))
            sy1 = max(0, int((bx[1].item() - 0.5 * bx[3].item()) * sh))
            sx2 = min(sw, int((bx[0].item() + 0.5 * bx[2].item()) * sw))
            sy2 = min(sh, int((bx[1].item() + 0.5 * bx[3].item()) * sh))
            pw, ph = sx2 - sx1, sy2 - sy1
            if pw < 6 or ph < 6 or pw >= iw // 2 or ph >= ih // 2:
                continue

            dx1 = int(torch.randint(0, max(1, iw - pw), (1,)).item())
            dy1 = int(torch.randint(0, max(1, ih - ph), (1,)).item())
            dx2, dy2 = dx1 + pw, dy1 + ph
            cand_box = torch.tensor(
                [[(dx1 + 0.5 * pw) / iw, (dy1 + 0.5 * ph) / ih, pw / float(iw), ph / float(ih)]],
                dtype=torch.float32,
            )

            # Skip if heavily overlapping an existing box
            if new_boxes:
                cur = torch.cat(new_boxes, dim=0)
                ix1 = torch.maximum(cur[:, 0] - 0.5 * cur[:, 2], cand_box[:, 0] - 0.5 * cand_box[:, 2])
                iy1 = torch.maximum(cur[:, 1] - 0.5 * cur[:, 3], cand_box[:, 1] - 0.5 * cand_box[:, 3])
                ix2 = torch.minimum(cur[:, 0] + 0.5 * cur[:, 2], cand_box[:, 0] + 0.5 * cand_box[:, 2])
                iy2 = torch.minimum(cur[:, 1] + 0.5 * cur[:, 3], cand_box[:, 1] + 0.5 * cand_box[:, 3])
                inter = (ix2 - ix1).clamp(min=0) * (iy2 - iy1).clamp(min=0)
                union = cur[:, 2] * cur[:, 3] + cand_box[:, 2] * cand_box[:, 3] - inter + 1e-7
                if (inter / union).max().item() > 0.10:
                    continue

            patch = src_img[:, sy1:sy2, sx1:sx2]
            if patch.dtype != out_img.dtype:
                patch = patch.to(out_img.dtype)
            out_img[:, dy1:dy2, dx1:dx2] = patch
            new_boxes.append(cand_box)
            new_labels.append(lbl)

        boxes_out = torch.cat(new_boxes, dim=0) if new_boxes else torch.zeros(0, 4, dtype=torch.float32)
        labels_out = torch.cat(new_labels, dim=0) if new_labels else torch.zeros(0, dtype=torch.int64)
        return out_img, boxes_out, labels_out

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.samples[idx]

        # 1. Optional 4-Image Mosaic (detection-only mode, active until last 15 epochs)
        used_mosaic = False
        if (
            self.augment
            and self._mosaic_enabled
            and not self.enable_segm
            and self.mosaic_prob > 0.0
            and len(self.samples) >= 4
            and torch.rand(1).item() < self.mosaic_prob
        ):
            image, boxes, labels = self._apply_mosaic4(idx)
            used_mosaic = True
        else:
            image, boxes, labels = self._load_image_and_boxes(idx)

        # Optional Rare-Class Copy-Paste (boosts minority classes like Buds & Flowers)
        if (
            self.augment
            and not self.enable_segm
            and self.copy_paste_prob > 0.0
            and self._rare_sample_indices
            and torch.rand(1).item() < self.copy_paste_prob
        ):
            image, boxes, labels = self._apply_rare_copy_paste(image, boxes, labels)

        # Generate rasterized masks only if segmentation is enabled
        polygons = item.get("polygons", [])
        if self.enable_segm:
            if len(polygons) > 0:
                masks = []
                for _, poly in polygons:
                    m = rasterize_polygon_numpy(poly, self.mask_size[0], self.mask_size[1])
                    masks.append(m)
                masks_tensor = torch.from_numpy(np.stack(masks, axis=0)).float()
                if boxes.numel() == 0:
                    poly_boxes = []
                    poly_labels = []
                    for cid, poly in polygons:
                        min_x, min_y = float(poly[:, 0].min()), float(poly[:, 1].min())
                        max_x, max_y = float(poly[:, 0].max()), float(poly[:, 1].max())
                        poly_boxes.append([(min_x + max_x) / 2.0, (min_y + max_y) / 2.0, max_x - min_x, max_y - min_y])
                        poly_labels.append(cid)
                    boxes = torch.tensor(poly_boxes, dtype=torch.float32)
            elif "masks" in item and item["masks"] is not None:
                masks_tensor = item["masks"]
            elif self.auto_pseudo_mask and boxes.numel() > 0:
                # Weakly-supervised pseudo-mask generation via GrabCut (Faz 17.3.C)
                img_u8 = (image.permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
                pseudo_masks = []
                for b_i in range(boxes.shape[0]):
                    b_norm = tuple(boxes[b_i].tolist())
                    pm = self.generate_pseudo_mask_from_box(img_u8, b_norm, self.mask_size[0], self.mask_size[1])
                    pseudo_masks.append(pm)
                masks_tensor = torch.from_numpy(np.stack(pseudo_masks, axis=0)).float()
            else:
                masks_tensor = torch.zeros(0, self.mask_size[0], self.mask_size[1], dtype=torch.float32)
        else:
            masks_tensor = None

        # 3. Training-only augmentations:
        # (a) Random horizontal flip (p=0.5)
        if self.augment and torch.rand(1).item() < 0.5:
            image = torch.flip(image, dims=[-1])
            if boxes.numel() > 0:
                boxes = boxes.clone()
                boxes[:, 0] = 1.0 - boxes[:, 0]
            if masks_tensor is not None and masks_tensor.numel() > 0:
                masks_tensor = torch.flip(masks_tensor, dims=[-1])

        # (b) Lightweight random zoom-crop (p=0.4, scale 0.80..1.0) for multi-scale small-object robustness
        if self.augment and (masks_tensor is None or masks_tensor.numel() == 0) and torch.rand(1).item() < 0.4:
            scale = 0.80 + 0.20 * torch.rand(1).item()
            if scale < 0.995:
                _, ih, iw = image.shape
                ch = max(32, int(round(ih * scale)))
                cw = max(32, int(round(iw * scale)))
                y0_px = int(torch.randint(0, max(1, ih - ch + 1), (1,)).item())
                x0_px = int(torch.randint(0, max(1, iw - cw + 1), (1,)).item())
                x0_n, y0_n = x0_px / float(iw), y0_px / float(ih)
                sw_n, sh_n = cw / float(iw), ch / float(ih)

                can_crop = True
                new_boxes = boxes
                new_labels = labels
                if boxes.numel() > 0:
                    bx1 = boxes[:, 0] - 0.5 * boxes[:, 2]
                    by1 = boxes[:, 1] - 0.5 * boxes[:, 3]
                    bx2 = boxes[:, 0] + 0.5 * boxes[:, 2]
                    by2 = boxes[:, 1] + 0.5 * boxes[:, 3]
                    orig_area = (boxes[:, 2] * boxes[:, 3]).clamp(min=1e-7)

                    cx1 = ((bx1 - x0_n) / sw_n).clamp(0.0, 1.0)
                    cy1 = ((by1 - y0_n) / sh_n).clamp(0.0, 1.0)
                    cx2 = ((bx2 - x0_n) / sw_n).clamp(0.0, 1.0)
                    cy2 = ((by2 - y0_n) / sh_n).clamp(0.0, 1.0)
                    nw = (cx2 - cx1).clamp(min=0.0)
                    nh = (cy2 - cy1).clamp(min=0.0)
                    # Area retained in original image coordinates
                    retained_area = (nw * sw_n) * (nh * sh_n)
                    valid = (nw > 0.005) & (nh > 0.005) & ((retained_area / orig_area) >= 0.25)
                    if valid.any():
                        new_boxes = torch.stack([0.5 * (cx1 + cx2), 0.5 * (cy1 + cy2), nw, nh], dim=-1)[valid]
                        new_labels = labels[valid]
                    else:
                        can_crop = False

                if can_crop:
                    import torch.nn.functional as F
                    cropped = image[:, y0_px:y0_px + ch, x0_px:x0_px + cw]
                    orig_dtype = cropped.dtype
                    resized = F.interpolate(
                        cropped.unsqueeze(0).float(),
                        size=(ih, iw),
                        mode="bilinear",
                        align_corners=False,
                    ).squeeze(0)
                    image = resized.clamp(0, 255).to(orig_dtype) if orig_dtype == torch.uint8 else resized.clamp(0.0, 1.0)
                    boxes = new_boxes
                    labels = new_labels

        # (c) Lightweight photometric color/brightness/contrast jitter (p=0.5)
        if self.augment and torch.rand(1).item() < 0.5:
            is_u8 = (image.dtype == torch.uint8)
            img_f = image.float() / 255.0 if is_u8 else image.float()
            # Brightness & contrast
            b_gain = 0.85 + 0.30 * torch.rand(1).item()
            c_gain = 0.85 + 0.30 * torch.rand(1).item()
            mean_val = img_f.mean(dim=(-2, -1), keepdim=True)
            img_f = (img_f - mean_val) * c_gain + mean_val * b_gain
            # Saturation jitter
            s_gain = 0.80 + 0.40 * torch.rand(1).item()
            gray = img_f.mean(dim=0, keepdim=True)
            img_f = gray + (img_f - gray) * s_gain
            img_f = img_f.clamp(0.0, 1.0)
            image = (img_f * 255.0).to(torch.uint8) if is_u8 else img_f

        # 4. Inpaint Occlusion Augmentation via FMM (Faz 17.3.H)
        if self.augment and self.augment_inpaint and torch.rand(1).item() < 0.25:
            try:
                import spaceteknopolivision.cv as scv
                img_u8 = image.permute(1, 2, 0).numpy() if image.dtype == torch.uint8 else (image.permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
                ih, iw = img_u8.shape[:2]
                occ_m = np.zeros((ih, iw), dtype=np.uint8)
                rx = int(np.random.randint(0, max(1, iw - 20)))
                ry = int(np.random.randint(0, max(1, ih - 20)))
                rw = int(np.random.randint(8, 24))
                rh = int(np.random.randint(8, 24))
                occ_m[ry:min(ih, ry+rh), rx:min(iw, rx+rw)] = 255
                inp = scv.inpaint_fmm(img_u8, occ_m, inpaint_radius=2.0)
                image = torch.from_numpy(np.ascontiguousarray(inp.transpose(2, 0, 1)))
            except Exception:
                pass

        is_neg = bool(boxes.numel() == 0 and labels.numel() == 0)
        return {
            "image": image,
            "labels": labels,
            "boxes": boxes,
            "masks": masks_tensor,
            "is_negative": is_neg,
        }

    @staticmethod
    def collate_fn(batch: List[Dict[str, Any]]) -> Tuple[torch.Tensor, List[Dict[str, Any]]]:
        """
        Collates variable-sized targets into a standard PyTorch batch:
        Returns:
            images:  [B, 3, H, W] tensor
            targets: List of dicts of length B with 'labels', 'boxes', 'masks', 'is_negative'
        """
        images = torch.stack([b["image"] for b in batch], dim=0)
        targets = []
        for b in batch:
            targets.append({
                "labels": b["labels"],
                "boxes":  b["boxes"],
                "masks":  b["masks"],
                "is_negative": b.get("is_negative", bool(b["boxes"].numel() == 0)),
            })
        return images, targets

    def compute_dataset_statistics(
        self,
        class_names: Optional[Dict[int, str]] = None,
        val_count: int = 0,
        test_count: int = 0,
    ) -> Dict[str, Any]:
        """
        Computes comprehensive class-by-class dataset intelligence:
        - Image counts per class
        - Object/bbox instance counts per class
        - Class balance ratios
        - Mean normalized and pixel bounding box sizes
        - Background / negative sample counts
        """
        c_names = class_names or self.class_names or {}
        num_classes = self.num_classes or (max(c_names.keys()) + 1 if c_names else 1)

        class_instances: Dict[int, int] = {c: 0 for c in range(num_classes)}
        class_images: Dict[int, set] = {c: set() for c in range(num_classes)}
        class_boxes_wh: Dict[int, List[Tuple[float, float]]] = {c: [] for c in range(num_classes)}
        negative_images = 0

        for idx, sample in enumerate(self.samples):
            labels = sample.get("labels", [])
            boxes = sample.get("boxes", [])
            polys = sample.get("polygons", [])

            total_items = len(labels) + len(polys)
            if total_items == 0:
                negative_images += 1
                continue

            seen_classes_in_image = set()
            for l_idx, c in enumerate(labels):
                c = int(c)
                if c not in class_instances:
                    class_instances[c] = 0
                    class_images[c] = set()
                    class_boxes_wh[c] = []
                class_instances[c] += 1
                seen_classes_in_image.add(c)
                if l_idx < len(boxes):
                    b = boxes[l_idx]
                    class_boxes_wh[c].append((float(b[2]), float(b[3])))

            for p in polys:
                c = int(p[0])
                if c not in class_instances:
                    class_instances[c] = 0
                    class_images[c] = set()
                    class_boxes_wh[c] = []
                class_instances[c] += 1
                seen_classes_in_image.add(c)

            for c in seen_classes_in_image:
                class_images[c].add(idx)

        total_images = len(self.samples)
        total_instances = sum(class_instances.values())
        active_classes = sorted(list(class_instances.keys()))

        class_stats = []
        counts_for_imbalance = []
        for c in active_classes:
            name = c_names.get(c, f"class_{c}")
            count = class_instances[c]
            img_cnt = len(class_images[c])
            pct = (count / max(1, total_instances)) * 100.0
            wh_list = class_boxes_wh.get(c, [])
            if wh_list:
                mean_w = float(np.mean([x[0] for x in wh_list]))
                mean_h = float(np.mean([x[1] for x in wh_list]))
                mean_area_pct = float(np.mean([x[0] * x[1] * 100.0 for x in wh_list]))
            else:
                mean_w, mean_h, mean_area_pct = 0.0, 0.0, 0.0

            if count > 0:
                counts_for_imbalance.append(count)

            class_stats.append({
                "class_id": c,
                "class_name": name,
                "instances": count,
                "images": img_cnt,
                "percentage": pct,
                "mean_w": mean_w,
                "mean_h": mean_h,
                "mean_area_pct": mean_area_pct,
            })

        max_cnt = max(counts_for_imbalance) if counts_for_imbalance else 1
        min_cnt = min(counts_for_imbalance) if counts_for_imbalance else 1
        imbalance_ratio = float(max_cnt / max(1, min_cnt))

        return {
            "total_images": total_images,
            "val_count": val_count,
            "test_count": test_count,
            "negative_images": negative_images,
            "negative_pct": (negative_images / max(1, total_images)) * 100.0,
            "total_instances": total_instances,
            "num_classes": len(active_classes),
            "class_stats": class_stats,
            "imbalance_ratio": imbalance_ratio,
            "img_size": self.img_size,
        }

    @staticmethod
    def format_statistics_table(stats: Dict[str, Any]) -> str:
        """
        Formats dataset intelligence statistics into a clean, human-readable ASCII table.
        """
        lines = [
            "=" * 92,
            " SpaceTeknopoliVision - Dataset Intelligence & Class Distribution Telemetry",
            "=" * 92,
            f" Split Breakdown : Train: {stats['total_images']} | Val: {stats.get('val_count', 0)} | Test: {stats.get('test_count', 0)}",
            f" Input Resolution: {stats['img_size'][1]}x{stats['img_size'][0]} (WxH)",
            f" Negative Samples: {stats['negative_images']} background images ({stats['negative_pct']:.1f}%)",
            "-" * 92,
            f" {'ID':>3s} | {'Class Name':<20s} | {'Instances':>9s} | {'Images':>7s} | {'Ratio':>7s} | {'Mean Size (px)':>14s} | {'Mean Area':>9s}",
            "-" * 92,
        ]

        h_px, w_px = stats["img_size"]
        for cs in stats["class_stats"]:
            w_box = int(round(cs["mean_w"] * w_px))
            h_box = int(round(cs["mean_h"] * h_px))
            size_str = f"{w_box:4d} x {h_box:4d}" if cs["instances"] > 0 else "   N/A    "
            area_str = f"{cs['mean_area_pct']:6.2f}%" if cs["instances"] > 0 else "  N/A  "
            lines.append(
                f" {cs['class_id']:3d} | {cs['class_name']:<20s} | {cs['instances']:9d} | "
                f"{cs['images']:7d} | {cs['percentage']:6.1f}% | {size_str:>14s} | {area_str:>9s}"
            )

        imb = stats["imbalance_ratio"]
        imb_note = "Balanced" if imb <= 1.5 else ("Moderate" if imb <= 5.0 else "Severe (VFL dynamically re-weights)")
        lines.extend([
            "-" * 92,
            f" Total Objects   : {stats['total_instances']} bounding boxes/polygons across {stats['num_classes']} classes",
            f" Class Imbalance : {imb:.1f}x [{imb_note}]",
            "=" * 92,
        ])
        return "\n".join(lines) + "\n"
