"""
SpaceTeknopoliVision - Autonomous Video Frame Extractor & Hard-Negative Miner.
Uses Discrete Cosine / Average Hash (pHash), Shannon Entropy, and Laplacian Variance
to mine high-entropy negative backgrounds without duplicate frames.
"""

import os
import math
import numpy as np
from typing import List, Tuple, Dict, Any, Optional


class HardNegativeVideoMiner:
    """
    Mines high-entropy, texture-rich background frames from raw videos
    while filtering out low-information (black screen/lens cap), blurry,
    and duplicate frames via perceptual hashing.
    """

    def __init__(
        self,
        hash_threshold: int = 6,
        min_laplacian_var: float = 45.0,
        min_shannon_entropy: float = 4.2,
        history_window: int = 200,
        use_dct_phash: bool = True,
    ):
        self.hash_threshold = hash_threshold
        self.min_laplacian_var = min_laplacian_var
        self.min_shannon_entropy = min_shannon_entropy
        self.history_window = history_window
        self.use_dct_phash = use_dct_phash
        self.recorded_hashes: List[np.ndarray] = []

    def reset(self):
        """Resets the duplicate detection hash history."""
        self.recorded_hashes.clear()

    @staticmethod
    def compute_shannon_entropy(gray_img: np.ndarray) -> float:
        """
        Computes Shannon Entropy of the image grayscale intensity distribution:
        H(X) = - sum P(x_i) * log2(P(x_i))
        Rejects uniform/blank screens (e.g. pure black or pure white where H -> 0).
        """
        if gray_img.size == 0:
            return 0.0
        hist, _ = np.histogram(gray_img.ravel(), bins=256, range=(0, 256), density=True)
        hist = hist[hist > 0]
        if hist.size == 0:
            return 0.0
        return float(-np.sum(hist * np.log2(hist)))

    @staticmethod
    def compute_laplacian_variance(gray_img: np.ndarray) -> float:
        """
        Computes discrete 2D Laplacian variance using the 4-connected discrete operator:
        [0,  1,  0]
        [1, -4,  1]
        [0,  1,  0]
        Filters motion blur / low-frequency textures and preserves crisp negative candidates.
        """
        if gray_img.shape[0] < 3 or gray_img.shape[1] < 3:
            return 0.0
        p = gray_img.astype(np.float32)
        laplacian = (
            p[1:-1, 2:] + p[1:-1, :-2] + p[2:, 1:-1] + p[:-2, 1:-1] - 4.0 * p[1:-1, 1:-1]
        )
        return float(np.var(laplacian))

    @staticmethod
    def compute_phash(gray_img: np.ndarray, hash_size: int = 8, highfreq_factor: int = 4) -> np.ndarray:
        """
        Computes 2D DCT (Discrete Cosine Transform) Perceptual Hash (Faz 17.3.E).
        Extracts low-frequency spectral coefficients, robust against compression and slight noise.
        """
        try:
            from spaceteknopolivision.cv import dct_2d
            target_dim = hash_size * highfreq_factor
            h, w = gray_img.shape
            if h != target_dim or w != target_dim:
                y_idx = np.linspace(0, h - 1, target_dim, dtype=int)
                x_idx = np.linspace(0, w - 1, target_dim, dtype=int)
                small = gray_img[np.ix_(y_idx, x_idx)].astype(np.float32)
            else:
                small = gray_img.astype(np.float32)

            dct_coeffs = dct_2d(small)
            # Low-frequency 8x8 block (excluding DC coefficient at 0,0)
            low_freq = dct_coeffs[:hash_size, :hash_size]
            med = float(np.median(low_freq))
            return (low_freq > med).astype(np.uint8).ravel()
        except Exception:
            return HardNegativeVideoMiner.compute_average_hash(gray_img, hash_size=hash_size)

    @staticmethod
    def compute_average_hash(gray_img: np.ndarray, hash_size: int = 16) -> np.ndarray:
        """
        Computes a 256-bit (hash_size x hash_size) perceptual hash using grid subsampling.
        """
        h, w = gray_img.shape
        if h < hash_size or w < hash_size:
            # Fallback simple sampling if image is smaller than hash size
            flat = gray_img.ravel()
            mean_val = np.mean(flat) if flat.size > 0 else 0.0
            return (flat[:hash_size * hash_size] > mean_val).astype(np.uint8)

        y_idx = np.linspace(0, h - 1, hash_size, dtype=int)
        x_idx = np.linspace(0, w - 1, hash_size, dtype=int)
        small = gray_img[np.ix_(y_idx, x_idx)]
        mean_val = float(np.mean(small))
        return (small > mean_val).astype(np.uint8).ravel()

    def is_frame_valid_and_unique(self, gray_img: np.ndarray) -> Tuple[bool, str]:
        """
        Validates frame against:
        1. Shannon Entropy (blank screen rejection)
        2. Discrete Laplacian variance (blur rejection)
        3. Perceptual hash Hamming distance (duplicate rejection)
        """
        # 1. Entropy Gate
        entropy = self.compute_shannon_entropy(gray_img)
        if entropy < self.min_shannon_entropy:
            return False, f"Low Entropy ({entropy:.2f} < {self.min_shannon_entropy})"

        # 2. Texture Sharpness Gate
        lap_var = self.compute_laplacian_variance(gray_img)
        if lap_var < self.min_laplacian_var:
            return False, f"Low Texture Sharpness (Var: {lap_var:.1f} < {self.min_laplacian_var})"

        # 3. Hamming Distance Gate (pHash duplicate check)
        if self.use_dct_phash:
            curr_hash = self.compute_phash(gray_img)
        else:
            curr_hash = self.compute_average_hash(gray_img)

        for prev_hash in self.recorded_hashes[-self.history_window:]:
            dist = int(np.count_nonzero(curr_hash != prev_hash))
            if dist <= self.hash_threshold:
                return False, f"Duplicate Frame (Hamming distance: {dist} <= {self.hash_threshold})"

        self.recorded_hashes.append(curr_hash)
        if len(self.recorded_hashes) > self.history_window * 2:
            self.recorded_hashes = self.recorded_hashes[-self.history_window:]

        return True, "Accepted"

    def extract_from_video(
        self,
        video_path: str,
        output_img_dir: str,
        output_lbl_dir: Optional[str] = None,
        fps: float = 1.0,
        mine_negatives: bool = True,
        max_frames: Optional[int] = None,
        prefix: Optional[str] = None,
        filter_dynamic_objects: bool = False,
        subtractor_type: str = "mog2",
        max_foreground_ratio: float = 0.05,
    ) -> Dict[str, Any]:
        """
        Extracts frames from video, tests each frame, and saves qualified frames.
        If mine_negatives is True, creates an empty 0-byte .txt label in output_lbl_dir.
        Optionally filters dynamic moving objects using Faz 17.3.D MOG2/KNN background models.
        """
        import spaceteknopolivision.cv as stv_cv

        os.makedirs(output_img_dir, exist_ok=True)
        if output_lbl_dir:
            os.makedirs(output_lbl_dir, exist_ok=True)

        cap = stv_cv.VideoCapture(video_path)
        if not cap.isOpened():
            raise IOError(f"Cannot open video source: {video_path}")

        subtractor = None
        if filter_dynamic_objects:
            if subtractor_type.lower() == "knn":
                subtractor = stv_cv.create_knn_subtractor()
            else:
                subtractor = stv_cv.create_mog2_subtractor()

        video_fps = cap.get(5) or 30.0  # FPS
        frame_interval = max(1, int(round(video_fps / max(0.1, fps))))

        video_basename = os.path.splitext(os.path.basename(video_path))[0]
        if prefix is None:
            prefix = video_basename

        frame_idx = 0
        saved_count = 0
        skipped_count = 0
        rejection_reasons = {}

        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            if frame_idx % frame_interval == 0:
                if filter_dynamic_objects and subtractor is not None:
                    fg_mask = subtractor.apply(frame)
                    fg_ratio = float(np.count_nonzero(fg_mask == 255)) / max(1, fg_mask.size)
                    if fg_ratio > max_foreground_ratio:
                        skipped_count += 1
                        rejection_reasons["Dynamic Foreground Objects"] = rejection_reasons.get("Dynamic Foreground Objects", 0) + 1
                        frame_idx += 1
                        continue

                gray = stv_cv.rgb2gray(frame)
                valid, reason = self.is_frame_valid_and_unique(gray)

                if valid:
                    saved_count += 1
                    stem = f"{prefix}_frame_{frame_idx:06d}"
                    img_name = f"{stem}.png"
                    img_out = os.path.join(output_img_dir, img_name)
                    stv_cv.imwrite(img_out, frame)

                    if mine_negatives and output_lbl_dir:
                        lbl_out = os.path.join(output_lbl_dir, f"{stem}.txt")
                        # 0-byte negative label
                        with open(lbl_out, "w", encoding="utf-8") as f:
                            pass

                    if max_frames and saved_count >= max_frames:
                        break
                else:
                    skipped_count += 1
                    prefix_reason = reason.split("(")[0].strip()
                    rejection_reasons[prefix_reason] = rejection_reasons.get(prefix_reason, 0) + 1

            frame_idx += 1

        cap.release()

        return {
            "video": video_path,
            "total_read": frame_idx,
            "saved": saved_count,
            "skipped": skipped_count,
            "rejections": rejection_reasons,
        }
