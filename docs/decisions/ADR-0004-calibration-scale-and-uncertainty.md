# ADR-0004: Camera Calibration Models, Metric Scale Policy, Depth Rejection Gates, and 3D Uncertainty Propagation

- **Status:** Accepted
- **Date:** 2026-10-19
- **Phase:** Planlama-19 Phase 3 (Calibration & 3D Mathematical Foundation)
- **Related Sections:** Planlama-19 Sections 4.4, 5.1–5.7, 24 (Faz 3), 32.1–32.3, 36 (ADR #3, ADR #4), 38 (`SPAT-T003`, `SPAT-T004`, `SPAT-T005`, `SPAT-T023`), 42.1–42.4

---

## 1. Context

Spatial perception and robotic mapping require every 2D pixel observation $(u, v)$ and depth/disparity measurement to be grounded in physical metric space with explicit uncertainty and validity semantics. Silent assumptions—such as treating unscaled monocular inverse depth as metric meters, silently converting `NaN`/`0`/saturated depth into $(0,0,0)$ points, or ignoring image resize/crop/letterbox transformations before deprojection—cause severe map corruption and unsafe navigation decisions.

---

## 2. Decisions

### 2.1 Camera Models & Resolution/Crop Provenance (`SPAT-T005`)
1. **Supported Lens Models:**
   - **Pinhole Ideal:** $\mathbf{K} = \begin{bmatrix} f_x & 0 & c_x \\ 0 & f_y & c_y \\ 0 & 0 & 1 \end{bmatrix}$.
   - **Brown-Conrady Radial-Tangential:** $(k_1, k_2, p_1, p_2, k_3)$ forward distortion and iterative fixed-point/Gauss-Newton undistortion.
   - **Kannala-Brandt Equidistant Fisheye:** $\theta_d = \theta(1 + k_1\theta^2 + k_2\theta^4 + k_3\theta^6 + k_4\theta^8)$ where $r = \sqrt{x_n^2 + y_n^2}$ and $\theta = \arctan(r)$, inverted via Newton-Raphson iteration.
2. **Resolution & Preprocessing Traceability (`SPAT-T005`):**
   - Intrinsics are strictly bound to a calibrated sensor resolution $(W_{\text{cal}}, H_{\text{cal}})$ and `CalibrationId(camera_id, revision)`.
   - When an image is resized, cropped, or letterboxed (`TransformRecord`), pixel coordinates in network space $(u_{\text{net}}, v_{\text{net}})$ MUST be inverted back to original sensor coordinates $(u_{\text{src}}, v_{\text{src}})$ via `TransformRecord.invert_point()` (or `CameraModelContract.scale_and_crop()`) prior to 3D ray/depth deprojection.

### 2.2 Metric Scale Policy (`ADR #3` in Planlama-19 Section 36)
1. **`ScaleStatus.METRIC_CONFIRMED`:** Assigned only when depth originates from calibrated metric RGB-D (`Z_DEPTH_METERS`, `RAY_RANGE_METERS`) or calibrated rectified stereo with verified baseline $b > 0$.
2. **`ScaleStatus.ANCHORED_PRIOR`:** Assigned when relative monocular depth (`RELATIVE_INVERSE_DEPTH`) is explicitly aligned against known metric landmarks/priors with a positive scale factor $s > 0$.
3. **`ScaleStatus.RELATIVE_UNSCALED`:** Assigned to unanchored monocular depth predictions. Attempting to deproject `RELATIVE_INVERSE_DEPTH` into metric 3D world coordinates without an explicit scale anchor is rejected with `StatusCode.SCALE_AMBIGUOUS` and `DepthRejectReason.UNSCALED_MONOCULAR`.

### 2.3 Explicit Depth Validation & Rejection Reasons (`SPAT-T004`)
Every depth or disparity sample is validated before 3D point construction. Invalid samples NEVER produce a silent $(0, 0, 0)$ point; they return `valid = false` with an explicit `DepthRejectReason`:
- `NONE`: Valid metric depth within $[z_{\min}, z_{\max}]$.
- `NON_FINITE`: Depth, disparity, or pixel coordinate is `NaN` or $\pm\infty$.
- `ZERO_OR_NEGATIVE`: Depth $Z \le 0$.
- `BELOW_MIN_RANGE`: Depth $0 < Z < z_{\min}$.
- `ABOVE_MAX_SATURATION`: Depth $Z > z_{\max}$ (sensor saturation or sky/infinity).
- `INVALID_DISPARITY`: Stereo disparity $d \le d_{\min}$ or baseline $b \le 0$.
- `LOW_CONFIDENCE`: Sensor or network depth confidence below minimum threshold.
- `UNSCALED_MONOCULAR`: Relative inverse depth provided without a metric scale anchor.
- `INVALID_INTRINSICS`: Camera focal lengths $f_x, f_y \le 0$ or non-finite.

### 2.4 First-Order 3D Covariance Propagation (`ADR #4` in Planlama-19 Section 36)
1. **Camera-Frame Point Covariance ($\Sigma_{P_C} \in \mathbb{R}^{3\times 3}$):**
   For a pinhole observation $z = [u, v, Z]^T$ with measurement covariance $\Sigma_{uvZ} = \operatorname{diag}(\sigma_u^2, \sigma_v^2, \sigma_Z^2)$ and undistorted normalized coordinates $x_n = (u - c_x)/f_x$, $y_n = (v - c_y)/f_y$:
   $$\mathbf{J}_{P_C} = \frac{\partial P_C}{\partial (u, v, Z)} = \begin{bmatrix} \frac{Z}{f_x} & 0 & x_n \\ 0 & \frac{Z}{f_y} & y_n \\ 0 & 0 & 1 \end{bmatrix}, \qquad \Sigma_{P_C} = \mathbf{J}_{P_C} \Sigma_{uvZ} \mathbf{J}_{P_C}^T$$
2. **Stereo Depth Variance:**
   For rectified stereo $Z = \frac{f_x b}{d}$ with disparity variance $\sigma_d^2$:
   $$\frac{\partial Z}{\partial d} = -\frac{f_x b}{d^2}, \qquad \sigma_Z^2 = \left(\frac{f_x b}{d^2}\right)^2 \sigma_d^2$$
3. **World-Frame Point Covariance ($\Sigma_{P_W} \in \mathbb{R}^{3\times 3}$):**
   Given camera pose $\mathbf{T}_{W \leftarrow C} = (\mathbf{R}, \mathbf{t})$ and $6\times 6$ pose covariance $\Sigma_{\text{pose}} = \operatorname{diag}(\Sigma_t, \Sigma_\phi)$ ordered as $[t_x, t_y, t_z, \phi_x, \phi_y, \phi_z]$:
   $$P_W = \mathbf{R} P_C + \mathbf{t}, \qquad \Sigma_{P_W} = \mathbf{R}\Sigma_{P_C}\mathbf{R}^T + \Sigma_t + [-\mathbf{R}P_C]_\times \Sigma_\phi [-\mathbf{R}P_C]_\times^T$$
   The resulting $\Sigma_{P_W}$ is symmetrized and validated for positive semi-definiteness (PSD).

---

## 3. Consequences

- Downstream occupancy, TSDF, and entity 3D localization modules (Phases 6–9) receive points with guaranteed finite coordinates, PSD $3\times 3$ covariance matrices, and explicit rejection reasons for invalid pixels.
- C++20 (`core_cpp/include/stv/geometry3d/depth_deprojection.hpp`) and Python (`spaceteknopolivision/spatial/geometry/deprojection.py`) share identical analytical Jacobian formulas and pass cross-language numerical parity tests (`SPAT-T023`).
