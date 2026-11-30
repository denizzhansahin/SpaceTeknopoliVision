# ADR-0008: Visual Odometry, Tracking State Machine, and SLAM Adapter

## Context
Planlama-19 Section 6, Section 24 (Faz 7), Section 38 (`SPAT-T013`), and Section 45 (`SPAT-CAP-04`) define the requirements for visual odometry (VO), tracking health monitoring, and SLAM engine integration in SpaceTeknopoliVision.

Reliable 3D perception and spatial world modeling require continuous, uncertainty-aware camera ego-motion estimation. However, real-world visual sensing frequently suffers from failure modes:
1. **Textureless Surfaces / Blank Walls (`SPAT-T013`):** Looking at a featureless wall or white ceiling reduces visual gradient and inlier correspondences, causing naive solvers to output arbitrary or degenerate poses, or silently collapse to $(0,0,0)$.
2. **Motion Blur and Sudden Drops:** Sudden high-velocity camera movements cause tracking failure.
3. **Scale Ambiguity:** Monocular VO cannot uniquely determine absolute metric scale without external priors, whereas RGB-D and calibrated stereo cameras provide deterministic metric depth.
4. **Trajectory Evaluation Inconsistencies:** Benchmarking ego-motion requires standard Absolute Trajectory Error (ATE) and Relative Pose Error (RPE) with rigorous rigid SE(3) alignment (Kabsch-Umeyama) and standardized export formats (TUM RGB-D format).

## Decision

### 1. Tracking State Machine (`TrackingStatus`)
A strict state machine governs camera pose tracking health:
- `INITIALIZING`: Waiting for sufficient visual features ($N \ge N_{min}$) and initial depth/motion.
- `TRACKING`: Measurement-supported pose estimate with inliers $\ge N_{inlier\_thresh}$ (default 15), inlier ratio $\ge 0.35$, bounded reprojection RMSE, and valid PSD covariance. `is_usable_for_mapping() == True`.
- `DEGRADED`: Low inlier count ($5 \le N_{inliers} < 15$) or high reprojection residual or dropped frame. Constant-velocity motion model provides smooth dead-reckoning; covariance is inflated; `is_usable_for_mapping() == False`.
- `LOST`: Inlier count $< 5$ or textureless wall detected. Map integration is immediately paused (`is_usable_for_mapping() == False`). Never output a silent zero pose $(0,0,0)$; output last known pose with high uncertainty covariance and `TrackingStatus::Lost`.
- `RELOCALIZING`: Candidate matching against stored keyframe landmarks is underway.
- `RELOCALIZED`: Visual match confirmed against previously mapped keyframe; awaiting graph reconciliation.
- `FAILED`: Fatal camera sensor disconnect, calibration failure, or unrecoverable error.

### 2. Differentiable Visual Odometry Pipeline
- **Texture Analysis (`SPAT-T013`):** Compute image spatial gradient variance. If $\sigma_{grad}^2 < \sigma_{min}^2$, declare textureless wall, transition immediately to `LOST/DEGRADED`, and pause map integration.
- **2D Feature Extraction & Tracking:** Grid-based Shi-Tomasi/FAST corner detection with non-maximum suppression ensures spatial spread across the entire image plane. Lucas-Kanade / patch correlation tracks points between successive frames.
- **3D-2D PnP RANSAC:** When depth is available, triangulated 3D camera coordinates from previous frames are paired with tracked 2D pixels in the current frame. Robust Huber-loss PnP solver (`PnPSolver`) estimates $T_{camera \leftarrow world}$.
- **Metric Scale (`ScaleStatus`):**
  - If valid depth buffer is provided (RGB-D / stereo): `ScaleStatus::MetricConfirmed`.
  - If monocular without depth: `ScaleStatus::RelativeUnscaled`.

### 3. Keyframe Selection Policy
A frame is designated as a `Keyframe` if:
1. Relative translation displacement $\Delta d \ge d_{key}$ (default 0.20 m), OR
2. Relative rotational angular deviation $\Delta \theta \ge \theta_{key}$ (default 15 degrees / 0.26 rad), OR
3. Tracked feature count drops below $60\%$ of the active keyframe's feature set.
Keyframes preserve their 3D landmarks and 2D projections for loop closure and relocalization.

### 4. Trajectory Metrics and Export Formats
- **TUM RGB-D Format:** Trajectories are serialized to `.tum` text files with format:
  `timestamp tx ty tz qx qy qz qw`
- **ATE (Absolute Trajectory Error):** Closed-form Kabsch-Umeyama rigid SE(3) alignment calculates RMSE, mean, median, std, and max translational error against ground truth.
- **RPE (Relative Pose Error):** Evaluates drift per unit time/frame:
  $E_i = (T_{gt, i}^{-1} T_{gt, i+\Delta})^{-1} (T_{est, i}^{-1} T_{est, i+\Delta})$.

## Consequences
- World mapping and entity localization modules can depend on `pose_estimate.is_usable_for_mapping()`, preventing map corruption from tracking losses.
- Safety-critical robotics actuation layers can immediately detect `LOST`/`DEGRADED` states and initiate emergency braking or hover policies.
- Full parity between C++20 embedded engine and Python spatial pipelines ensures reproducible offline benchmarks and deterministic session replays.
