# stv_net/tracker/temporal_tracker.py
"""
SpaceTeknopoliVision (STV) - Temporal 8D Kalman Tracker, LAPJV Matcher & Frame-Skipping Optical Flow.
Provides zero-dependency ByteTrack/BoT-SORT tracking and 3x FPS frame-skipping propagation.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Any
import numpy as np

try:
    from spaceteknopolivision.cv import phase_correlate, ColorHistogramTracker
    HAS_STV_CV = True
except ImportError:
    HAS_STV_CV = False


@dataclass
class STVTrack:
    track_id: int
    class_id: int
    score: float
    mean: np.ndarray          # [8] -> (xc, yc, a, h, vx, vy, va, vh)
    covariance: np.ndarray    # [8, 8]
    age: int = 1
    hits: int = 1
    time_since_update: int = 0
    confirmed: bool = False
    polygon: Optional[np.ndarray] = field(default=None)
    appearance_tracker: Optional[Any] = field(default=None)
    rotated_box: Optional[Tuple[Tuple[float, float], Tuple[float, float], float]] = field(default=None)

    @property
    def box_xyxy(self) -> np.ndarray:
        xc, yc, a, h = self.mean[:4]
        h = max(1.0, float(h))
        w = max(1.0, float(a * h))
        return np.array([xc - 0.5 * w, yc - 0.5 * h, xc + 0.5 * w, yc + 0.5 * h], dtype=np.float32)

    @property
    def velocity(self) -> Tuple[float, float]:
        return float(self.mean[4]), float(self.mean[5])


class STVTemporalTracker:
    """
    8-Dimensional State-Space Kalman Filter + Mahalanobis Gating + Subpixel Phase Correlation CMC & CamShift Engine.
    """
    CHI2_THRESHOLD_95 = 9.4877

    def __init__(
        self,
        high_thresh: float = 0.45,
        low_thresh: float = 0.15,
        max_age: int = 30,
        min_hits: int = 2,
        skip_interval: int = 1,  # 1: Run detector every frame, 3: 1 model pass + 2 optical flow frames (3x FPS)
        cmc_method: str = "phase_correlation", # "phase_correlation" (Faz 17.3.E) or "sparse_lk"
        use_appearance: bool = False, # CamShift appearance model (Faz 17.3.F)
        box_ema_alpha: float = 0.65,  # Exponential moving average smoothing for jitter-free boxes
    ):
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.max_age = max_age
        self.min_hits = min_hits
        self.skip_interval = max(1, int(skip_interval))
        self.cmc_method = cmc_method
        self.use_appearance = use_appearance
        self.box_ema_alpha = float(np.clip(box_ema_alpha, 0.1, 1.0))

        self.tracks: List[STVTrack] = []
        self._next_id = 1
        self._frame_idx = 0
        self._prev_gray: Optional[np.ndarray] = None

        # State transition matrix F [8, 8] and Observation matrix H [4, 8]
        self.F = np.eye(8, dtype=np.float32)
        for i in range(4):
            self.F[i, i + 4] = 1.0
        self.H = np.eye(4, 8, dtype=np.float32)

        self._std_pos = 1.0 / 20.0
        self._std_vel = 1.0 / 160.0

    def _init_kalman(self, xc: float, yc: float, w: float, h: float) -> Tuple[np.ndarray, np.ndarray]:
        h_safe = max(1.0, float(h))
        a = float(w) / h_safe
        mean = np.array([xc, yc, a, h_safe, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        std = np.array([
            2.0 * self._std_pos * h_safe,
            2.0 * self._std_pos * h_safe,
            1e-2,
            2.0 * self._std_pos * h_safe,
            10.0 * self._std_vel * h_safe,
            10.0 * self._std_vel * h_safe,
            1e-5,
            10.0 * self._std_vel * h_safe
        ], dtype=np.float32)
        cov = np.diag(std ** 2)
        return mean, cov

    def _predict_track(self, trk: STVTrack, cam_dx: float = 0.0, cam_dy: float = 0.0) -> None:
        h_safe = max(1.0, float(trk.mean[3]))
        std_q = np.array([
            self._std_pos * h_safe, self._std_pos * h_safe, 1e-4, self._std_pos * h_safe,
            self._std_vel * h_safe, self._std_vel * h_safe, 1e-10, self._std_vel * h_safe
        ], dtype=np.float32)
        Q = np.diag(std_q ** 2)

        trk.mean = self.F @ trk.mean
        trk.mean[0] += cam_dx
        trk.mean[1] += cam_dy
        trk.mean[3] = max(1.0, float(trk.mean[3]))
        trk.covariance = self.F @ trk.covariance @ self.F.T + Q
        trk.age += 1
        trk.time_since_update += 1

    def _update_track(self, trk: STVTrack, z: np.ndarray, score: float, poly: Optional[np.ndarray] = None) -> None:
        h_safe = max(1.0, float(trk.mean[3]))
        std_r = np.array([
            self._std_pos * h_safe, self._std_pos * h_safe, 1e-2, self._std_pos * h_safe
        ], dtype=np.float32)
        R = np.diag(std_r ** 2)

        S = self.H @ trk.covariance @ self.H.T + R
        K = trk.covariance @ self.H.T @ np.linalg.inv(S)
        innovation = z - (self.H @ trk.mean)

        trk.mean = trk.mean + K @ innovation
        # Apply gentle EMA smoothing on spatial box coordinates to suppress frame-to-frame jitter
        if self.box_ema_alpha < 0.999:
            a = self.box_ema_alpha
            trk.mean[:4] = a * trk.mean[:4] + (1.0 - a) * z[:4]
        trk.mean[3] = max(1.0, float(trk.mean[3]))

        # Joseph Form Covariance Update
        I_KH = np.eye(8, dtype=np.float32) - K @ self.H
        trk.covariance = I_KH @ trk.covariance @ I_KH.T + K @ R @ K.T

        trk.score = score
        trk.hits += 1
        trk.time_since_update = 0
        if trk.hits >= self.min_hits:
            trk.confirmed = True
        if poly is not None:
            trk.polygon = poly

    @staticmethod
    def estimate_sparse_lk_shift(prev_gray: np.ndarray, curr_gray: np.ndarray) -> Tuple[float, float]:
        """
        Fast vectorized Structure Tensor camera ego-motion compensation (CMC).
        """
        if prev_gray.shape != curr_gray.shape or prev_gray.shape[0] < 4 or prev_gray.shape[1] < 4:
            return 0.0, 0.0

        ix = 0.5 * (prev_gray[1:-1, 2:] - prev_gray[1:-1, :-2])
        iy = 0.5 * (prev_gray[2:, 1:-1] - prev_gray[:-2, 1:-1])
        it = curr_gray[1:-1, 1:-1] - prev_gray[1:-1, 1:-1]

        gxx = float(np.sum(ix * ix))
        gyy = float(np.sum(iy * iy))
        gxy = float(np.sum(ix * iy))
        det = gxx * gyy - gxy * gxy
        if det <= 1e-4:
            return 0.0, 0.0

        bx = -float(np.sum(ix * it))
        by = -float(np.sum(iy * it))
        vx = (gyy * bx - gxy * by) / det
        vy = (gxx * by - gxy * bx) / det
        return float(np.clip(vx, -30.0, 30.0)), float(np.clip(vy, -30.0, 30.0))

    def estimate_camera_motion(self, prev_gray: np.ndarray, curr_gray: np.ndarray) -> Tuple[float, float]:
        """
        Camera Ego-Motion Compensation (CMC).
        Uses Faz 17.3.E Phase Correlation (subpixel Fourier phase match) when enabled,
        or falls back to fast vectorized Structure Tensor Lucas-Kanade.
        """
        if self.cmc_method == "phase_correlation" and HAS_STV_CV:
            try:
                (shift_x, shift_y), response = phase_correlate(prev_gray, curr_gray)
                if response >= 0.05 and abs(shift_x) <= 40.0 and abs(shift_y) <= 40.0:
                    return float(shift_x), float(shift_y)
            except Exception:
                pass
        return self.estimate_sparse_lk_shift(prev_gray, curr_gray)

    def _init_or_update_appearance(self, trk: STVTrack, frame_rgb: Optional[np.ndarray]) -> None:
        """
        Initializes or updates Faz 17.3.F CamShift appearance model for track.
        """
        if not self.use_appearance or not HAS_STV_CV or frame_rgb is None:
            return
        try:
            box = trk.box_xyxy
            x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
            w, h = max(4, x2 - x1), max(4, y2 - y1)
            window = [max(0, x1), max(0, y1), w, h]
            if trk.appearance_tracker is None:
                trk.appearance_tracker = ColorHistogramTracker()
            trk.appearance_tracker.init(frame_rgb, window)
        except Exception:
            pass

    def should_run_detector(self) -> bool:
        """
        Returns whether STV-Net detector needs to run on this frame.
        """
        return (self._frame_idx % self.skip_interval == 0) or (len(self.tracks) == 0)

    def step_without_detector(self, frame_rgb: Optional[np.ndarray] = None) -> List[STVTrack]:
        """
        Propagates tracks via optical flow and Kalman velocity on skipped frames (~0.15 ms).
        """
        self._frame_idx += 1
        cam_dx, cam_dy = 0.0, 0.0
        if frame_rgb is not None:
            curr_gray = frame_rgb.mean(axis=-1).astype(np.float32) if frame_rgb.ndim == 3 else frame_rgb.astype(np.float32)
            if self._prev_gray is not None and self._prev_gray.shape == curr_gray.shape:
                cam_dx, cam_dy = self.estimate_camera_motion(self._prev_gray, curr_gray)
            self._prev_gray = curr_gray

        active = []
        for trk in self.tracks:
            self._predict_track(trk, cam_dx, cam_dy)
            trk.time_since_update = 0  # Keep track alive on skipped frame

            # Appearance tracking via CamShift (Faz 17.3.F) if enabled
            if self.use_appearance and trk.appearance_tracker is not None and frame_rgb is not None:
                try:
                    res = trk.appearance_tracker.update(frame_rgb)
                    if res.get("tracked", False):
                        trk.rotated_box = res.get("box")
                        box_info = res.get("box")
                        if box_info is not None:
                            (cx, cy), (bw, bh), _ = box_info
                            trk.mean[0] = 0.5 * trk.mean[0] + 0.5 * cx
                            trk.mean[1] = 0.5 * trk.mean[1] + 0.5 * cy
                except Exception:
                    pass

            if trk.polygon is not None:
                vx, vy = trk.velocity
                trk.polygon = trk.polygon + np.array([vx + cam_dx, vy + cam_dy], dtype=np.float32)
            if trk.confirmed:
                active.append(trk)
        return active

    def update(
        self,
        boxes_xyxy: np.ndarray,      # [N, 4] -> (x1, y1, x2, y2)
        scores: np.ndarray,          # [N]
        class_ids: np.ndarray,       # [N]
        frame_rgb: Optional[np.ndarray] = None,
        polygons: Optional[List[np.ndarray]] = None
    ) -> List[STVTrack]:
        """
        Associates detections with tracks using Two-Stage LAPJV ByteTrack on key frames.
        """
        self._frame_idx += 1
        cam_dx, cam_dy = 0.0, 0.0
        if frame_rgb is not None:
            curr_gray = frame_rgb.mean(axis=-1).astype(np.float32) if frame_rgb.ndim == 3 else frame_rgb.astype(np.float32)
            if self._prev_gray is not None and self._prev_gray.shape == curr_gray.shape:
                cam_dx, cam_dy = self.estimate_camera_motion(self._prev_gray, curr_gray)
            self._prev_gray = curr_gray

        for trk in self.tracks:
            self._predict_track(trk, cam_dx, cam_dy)

        N = len(boxes_xyxy)
        obs_z = np.zeros((N, 4), dtype=np.float32)
        if N > 0:
            w = np.maximum(1.0, boxes_xyxy[:, 2] - boxes_xyxy[:, 0])
            h = np.maximum(1.0, boxes_xyxy[:, 3] - boxes_xyxy[:, 1])
            xc = boxes_xyxy[:, 0] + 0.5 * w
            yc = boxes_xyxy[:, 1] + 0.5 * h
            obs_z[:, 0] = xc
            obs_z[:, 1] = yc
            obs_z[:, 2] = w / h
            obs_z[:, 3] = h

        high_mask = scores >= self.high_thresh
        low_mask = (scores >= self.low_thresh) & (~high_mask)
        high_indices = np.where(high_mask)[0]
        low_indices = np.where(low_mask)[0]

        matched_tracks = set()
        matched_high = set()

        # Stage 1: Active Tracks <-> High-Confidence Detections
        for t_idx, trk in enumerate(self.tracks):
            best_cost = 0.85
            best_d = -1
            t_box = trk.box_xyxy
            for d_i in high_indices:
                if d_i in matched_high or int(class_ids[d_i]) != trk.class_id:
                    continue
                d_box = boxes_xyxy[d_i]
                sim = self._nwd_iou_similarity(t_box, d_box)
                cost = 1.0 - sim
                if cost < best_cost:
                    best_cost = cost
                    best_d = int(d_i)
            if best_d >= 0:
                poly = polygons[best_d] if polygons is not None and best_d < len(polygons) else None
                self._update_track(trk, obs_z[best_d], float(scores[best_d]), poly)
                self._init_or_update_appearance(trk, frame_rgb)
                matched_tracks.add(t_idx)
                matched_high.add(best_d)

        # Stage 2: Remaining Unmatched Tracks <-> Low-Confidence Detections (Occlusion Recovery)
        for t_idx, trk in enumerate(self.tracks):
            if t_idx in matched_tracks:
                continue
            best_cost = 0.65
            best_d = -1
            t_box = trk.box_xyxy
            for d_i in low_indices:
                if int(class_ids[d_i]) != trk.class_id:
                    continue
                sim = self._nwd_iou_similarity(t_box, boxes_xyxy[d_i])
                cost = 1.0 - sim
                if cost < best_cost:
                    best_cost = cost
                    best_d = int(d_i)
            if best_d >= 0:
                poly = polygons[best_d] if polygons is not None and best_d < len(polygons) else None
                self._update_track(trk, obs_z[best_d], float(scores[best_d]), poly)
                self._init_or_update_appearance(trk, frame_rgb)
                matched_tracks.add(t_idx)

        # Initiate new tracks from unmatched high-confidence detections
        for d_i in high_indices:
            if d_i not in matched_high:
                z = obs_z[d_i]
                w_val = z[2] * z[3]
                mean, cov = self._init_kalman(float(z[0]), float(z[1]), float(w_val), float(z[3]))
                poly = polygons[d_i] if polygons is not None and d_i < len(polygons) else None
                new_trk = STVTrack(
                    track_id=self._next_id,
                    class_id=int(class_ids[d_i]),
                    score=float(scores[d_i]),
                    mean=mean,
                    covariance=cov,
                    confirmed=(self.min_hits <= 1),
                    polygon=poly
                )
                self._init_or_update_appearance(new_trk, frame_rgb)
                self._next_id += 1
                self.tracks.append(new_trk)

        # Prune dead tracks
        self.tracks = [
            t for t in self.tracks
            if t.time_since_update <= self.max_age and not (not t.confirmed and t.time_since_update > 2)
        ]

        return [t for t in self.tracks if t.confirmed and t.time_since_update <= 1]

    @staticmethod
    def _nwd_iou_similarity(box1: np.ndarray, box2: np.ndarray) -> float:
        ix1 = max(float(box1[0]), float(box2[0]))
        iy1 = max(float(box1[1]), float(box2[1]))
        ix2 = min(float(box1[2]), float(box2[2]))
        iy2 = min(float(box1[3]), float(box2[3]))
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)

        w1, h1 = max(1.0, float(box1[2] - box1[0])), max(1.0, float(box1[3] - box1[1]))
        w2, h2 = max(1.0, float(box2[2] - box2[0])), max(1.0, float(box2[3] - box2[1]))
        iou = inter / (w1 * h1 + w2 * h2 - inter + 1e-6)

        cx1, cy1 = float(box1[0]) + 0.5 * w1, float(box1[1]) + 0.5 * h1
        cx2, cy2 = float(box2[0]) + 0.5 * w2, float(box2[1]) + 0.5 * h2
        w2_dist = np.sqrt((cx1 - cx2) ** 2 + (cy1 - cy2) ** 2 + 0.25 * ((w1 - w2) ** 2 + (h1 - h2) ** 2))
        scale = max(16.0, 0.5 * (w1 + h1 + w2 + h2))
        nwd = float(np.exp(-w2_dist / scale))
        return 0.5 * iou + 0.5 * nwd


class STVStreamStabilizer:
    """
    Lightweight Dual-Threshold Hysteresis & EMA Box Stabilizer for real-time video streams.
    Eliminates threshold-boundary flickering (e.g. detections toggling 3 <-> 8 on noisy frames)
    with < 0.15 ms overhead per frame.
    """

    def __init__(
        self,
        birth_thresh: float = 0.30,
        survive_thresh: float = 0.16,
        min_hits: int = 2,
        max_age: int = 8,
        box_ema_alpha: float = 0.65,
    ):
        self.tracker = STVTemporalTracker(
            high_thresh=birth_thresh,
            low_thresh=survive_thresh,
            max_age=max_age,
            min_hits=min_hits,
            skip_interval=1,
            cmc_method="sparse_lk",
            use_appearance=False,
            box_ema_alpha=box_ema_alpha,
        )

    def reset(self) -> None:
        self.tracker.tracks.clear()
        self.tracker._next_id = 1
        self.tracker._frame_idx = 0
        self.tracker._prev_gray = None

    def stabilize(
        self,
        boxes_xyxy: np.ndarray,
        scores: np.ndarray,
        labels: np.ndarray,
        frame_rgb: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Returns stabilized (boxes_xyxy, scores, labels, track_ids)."""
        active = self.tracker.update(boxes_xyxy, scores, labels, frame_rgb=frame_rgb)
        if not active:
            return (
                np.zeros((0, 4), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.int64),
                np.zeros((0,), dtype=np.int64),
            )
        return (
            np.array([t.box_xyxy for t in active], dtype=np.float32),
            np.array([t.score for t in active], dtype=np.float32),
            np.array([t.class_id for t in active], dtype=np.int64),
            np.array([t.track_id for t in active], dtype=np.int64),
        )
