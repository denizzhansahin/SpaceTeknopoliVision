# ADR-0002: Coordinate Conventions, Time Semantics, and Spatial Identity Hierarchy

- **Status:** Accepted
- **Date:** 2026-10-19
- **Plan Reference:** `Planlama/Planlama-19-STV_SPATIAL_ROBOTIC_INTELLIGENCE_MASTER_PLAN_2026.md` (Section 4, Section 24 — Phase 1, Section 26, Section 36 ADR #1/#3/#4/#8)
- **Depends On:** `docs/decisions/ADR-0001-existing-module-reuse.md`

---

## 1. Context

`SpaceTeknopoliVision` combines 2D image/tensor processing (`ImageSpec`, `TransformRecord`, `Transform2D`), 3D geometric solvers (`stv::geometry3d::SE3`, `Pose3D`, `PinholeIntrinsics`, `CameraIntrinsics`), short-term 2D trackers (`KalmanLapjvTracker`, `STVTemporalTracker`), and robotics coordinate frames (`RobotFrames`).

Without a single, mathematically explicit convention for 3D axes, handedness, units, transformation direction ($\mathbf{T}_{A \leftarrow B}$ vs $\mathbf{T}_{B \leftarrow A}$), clock domains, and object identity scoping, integrating SLAM, 3D mapping, and persistent object memory risks silent coordinate inversions, scale corruption, or cross-stream ID collisions.

---

## 2. Decisions

### 2.1 Canonical Coordinate Frames and Axis Conventions

All 3D coordinate frames in `SpaceTeknopoliVision` are **right-handed** and use **SI metric units** (`meters` for translation/depth, `radians` for angles) unless explicitly marked with `ScaleStatus::RelativeUnscaled` (e.g., unanchored monocular initialization).

| Symbol | Enum (`CoordinateFrameType`) | Axis Convention | Origin / Semantics |
|---|---|---|---|
| `W` | `WorldFrame` | $+X$ Forward/East, $+Y$ Left/North, $+Z$ Up (Gravity-aligned) | Session or multi-session global metric world origin |
| `M` | `MapFrame` | $+X$ Forward, $+Y$ Left, $+Z$ Up | Local metric submap frame (`instance_id = submap_id`) |
| `B` | `BodyFrame` | $+X$ Forward, $+Y$ Left, $+Z$ Up (FLU) | Robot or sensor rig reference center |
| `C` | `CameraOpticalFrame` | $+X$ Right, $+Y$ Down, $+Z$ Optical Axis Forward | Camera optical center (`Z > 0` in front of lens) |
| `O_i` | `ObjectFrame` | Right-handed object-local canonical axes | Centroid/anchor of persistent entity `entity_id = i` |
| `I` | `OriginalImageFrame` | $+u$ Right (columns), $+v$ Down (rows) | Top-left image corner, pixel center at $(u+0.5, v+0.5)$ |
| `IMU` | `ImuFrame` | Right-handed inertial sensor axes | Accelerometer/gyroscope measurement origin |
| `NAV` | `NavigationFrame` | $+X$ Forward, $+Y$ Left, $+Z$ Up | External ROS 2 / navigation middleware frame |

**Camera-to-Body Standard Extrinsics (`FLU` $\leftarrow$ `Optical`):**
In an ideal forward-facing camera mounted on a rig body (`B`):
- Camera $+Z$ (optical forward) aligns with Body $+X$ (forward),
- Camera $+X$ (right) aligns with Body $-Y$ (right),
- Camera $+Y$ (down) aligns with Body $-Z$ (down).

### 2.2 Rigid 3D Transformation Direction ($\mathbf{T}_{A \leftarrow B}$)

Every 3D rigid-body transformation `Transform3D` carries explicit `from_frame` ($B$, source) and `to_frame` ($A$, destination) identifiers and represents the active mapping of a point expressed in frame $B$ into frame $A$:

$${}^{A}\mathbf{p} = \mathbf{T}_{A \leftarrow B}\,{}^{B}\mathbf{p} = \mathbf{R}_{A \leftarrow B}\,{}^{B}\mathbf{p} + \mathbf{t}_{A \leftarrow B}$$

1. **Composition Rule:**
   $$\mathbf{T}_{A \leftarrow C} = \mathbf{T}_{A \leftarrow B} \cdot \mathbf{T}_{B \leftarrow C}$$
   In code, `T_AB.compose(T_BC)` checks that `T_AB.from_frame == T_BC.to_frame` ($B == B$). If the intermediate frames do not match, composition fails immediately with `StatusCode::FrameMismatch` (C++) or `ValueError` (Python).
2. **Inversion Rule:**
   $$\mathbf{T}_{B \leftarrow A} = \left(\mathbf{T}_{A \leftarrow B}\right)^{-1} = \begin{bmatrix} \mathbf{R}^T & -\mathbf{R}^T \mathbf{t} \\ \mathbf{0}^T & 1 \end{bmatrix}$$
   Inverting a `Transform3D` swaps `from_frame` and `to_frame`.
3. **Map Revision Binding:**
   Every `Transform3D` and `PoseEstimate` records `map_revision`. When loop closure or pose-graph optimization updates a submap placement, global queries resolve through the latest `MapRevision` transform rather than mutating historical local observations in place.

### 2.3 Time Semantics (`Timestamp`)

Every spatial observation separates three timestamps (in integer nanoseconds):
1. `capture_timestamp_ns`: Physical sensor exposure / capture time.
2. `monotonic_timestamp_ns`: Non-decreasing host monotonic clock for latency and `dt` calculation.
3. `wall_clock_timestamp_ns`: UTC wall-clock time for human-readable persistence and audit logs.
4. `clock_offset_sigma_ns`: Uncertainty (standard deviation in ns) when synchronizing across distinct clock domains.

Trackers and odometry modules MUST compute $\Delta t$ from timestamps and explicitly handle $\Delta t \le 0$ or frame drops without assuming constant FPS.

### 2.4 Four-Tier Identity Hierarchy and Stream Isolation

The following four identifiers are distinct types and MUST NEVER be conflated:
1. **`FrameKey` (`session_id`, `stream_id`, `sequence_id`, `capture_timestamp_ns`):** Identifies a single captured frame in a specific stream.
2. **`TrackId` (`stream_id`, `local_track_id`):** Short-term, stream-scoped temporal trajectory identifier output by 2D/3D trackers. Two tracks with `local_track_id = 1` from different streams (`stream_id = 1` vs `stream_id = 2`) are distinct and non-equal (`TrackId(1, 1) != TrackId(2, 1)`).
3. **`EntityId` (`uint64_t` / immutable canonical ID):** Long-term physical instance identity hypothesis persisted in `EntityStore` across streams, occlusions, and sessions. Renaming an object (`new_object_17` $\rightarrow$ `my_iphone`) updates `user_aliases` / `canonical_label` metadata without altering `entity_id`.
4. **`class_id` / `canonical_label`:** Semantic category (e.g., `"cell_phone"`), which may be shared by $N$ distinct physical entities.

### 2.5 Uncertainty and Numeric Stability Invariants

1. **Quaternion Geodesic Comparison:** Unit quaternions $\mathbf{q} = [w, x, y, z]^T$ are validated for $\|\mathbf{q}\|_2 > 10^{-9}$ before normalization. Rotational error uses $\theta = 2 \arccos(\operatorname{clip}(|\mathbf{q}_1^T \mathbf{q}_2|, 0, 1))$ so double-cover $\mathbf{q}$ and $-\mathbf{q}$ evaluate to zero distance.
2. **Covariance Positive Semi-Definiteness (PSD):** `Covariance3D` ($3\times 3$) and `Covariance6D` ($6\times 6$) enforce finite entries, symmetry $\|\mathbf{\Sigma} - \mathbf{\Sigma}^T\|_{\max} \le \epsilon$, non-negative diagonals, and minimum eigenvalue $\lambda_{\min} \ge -\epsilon$.
3. **Pose Status Gating:** `WorldState` refuses static map geometry integration whenever `PoseEstimate.tracking_status` is `LOST`, `FAILED`, or `INITIALIZING`.

---

## 3. Consequences

- **Positive:** Complete mathematical consistency between C++ (`stv::vision::Transform3D`) and Python (`spaceteknopolivision.spatial.contracts.Transform3D`); compile-time and runtime protection against frame mix-ups and cross-stream track ID collisions.
- **Migration:** Existing `stv::geometry3d::SE3`, `Pose3D`, `PinholeIntrinsics`, `CameraIntrinsics`, `RobotFrames`, and `STVResult` remain 100% backward-compatible and interconvert cleanly with the Phase 1 spatial contracts.
