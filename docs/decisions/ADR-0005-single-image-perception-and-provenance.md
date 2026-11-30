# ADR-0005: Single-Image Perception Baseline, Inverse Transform Trace & Model Provenance

- **Status:** Accepted
- **Date:** 2026-10-19
- **Phase:** Planlama-19 — Faz 4 (Tek görüntü perception baseline)
- **Related Sections:** Planlama-19 Section 24 (Faz 4), Section 28.1, Section 34.4, Section 35, Section 36 (ADR #9, #17), Section 40.1, Section 45 (`B4`, `D1`, `E4`)

---

## 1. Context

Downstream spatial tracking (Phase 5), persistent entity memory (Phase 6), open-world unknown object discovery (Phase 12), and 3D object fusion (Phase 13) all consume per-frame 2D/3D object observations extracted from single images or video frames.

Without a strict single-image perception contract, four failure modes arise:
1. **Preprocess/Postprocess Coordinate Drift:** Neural detectors and segmenters operate on resized/letterboxed/cropped network inputs (`NET_INPUT_FRAME`). If bounding boxes or instance masks are not inverted through the exact recorded `TransformRecord` / `SpatialTransformTrace`, back-projected 3D rays and object crops drift from the physical image (`ORIGINAL_IMAGE_FRAME`).
2. **Silent Empty or Hallucinated Unknown Labels:** Empty frames (`NO_DETECTIONS`) and class-agnostic/open-world proposals (`UNKNOWN_PROPOSALS_ONLY`) must be explicitly distinguished from known-class detections (`OK_WITH_DETECTIONS`), never silently coerced into a fabricated class label.
3. **Unverified Model & License Provenance:** Every perception output stored in session or entity memory must record which model version, weight SHA-256 digest, preprocessing specification, and SPDX license produced it (`Section 34.4`).
4. **Unmetric 3D Centroid Fabrication:** When monocular depth is relative/unscaled (`ScaleStatus.RELATIVE_UNSCALED`), computing a metric 3D object centroid in meters is physically invalid and must be gated off.

---

## 2. Decisions

### 2.1 Reuse of Authoritative STV Perception Modules (`ADR-0001`)
- We reuse existing [`STVResult`](file:///Users/denizhan/Desktop/SpaceTeknopoliVision/spaceteknopolivision/engine/vision_engine.py), [`DetectionPrediction` / `SegmentationPrediction`](file:///Users/denizhan/Desktop/SpaceTeknopoliVision/spaceteknopolivision/vision/task_contracts.py), [`PromptableSegmenter`](file:///Users/denizhan/Desktop/SpaceTeknopoliVision/spaceteknopolivision/foundation/segmentation/promptable_segmenter.py), [`AppearanceExtractor`](file:///Users/denizhan/Desktop/SpaceTeknopoliVision/spaceteknopolivision/video/reid.py), and [`MonocularDepthEstimator`](file:///Users/denizhan/Desktop/SpaceTeknopoliVision/spaceteknopolivision/depth/depth_estimator.py).
- `SingleImagePerceptionBaseline` wraps these modules and emits both an [`ObservationBundle`](file:///Users/denizhan/Desktop/SpaceTeknopoliVision/spaceteknopolivision/spatial/contracts.py) and a backward-compatible [`STVResult`](file:///Users/denizhan/Desktop/SpaceTeknopoliVision/spaceteknopolivision/engine/vision_engine.py).

### 2.2 Region-Mask-Crop Contract (`RegionObservation2D`) & Exact Inverse Mapping
- Every detected or proposed object region carries:
  - `bbox_net_xyxy`: Bounding box in `NET_INPUT_FRAME`.
  - `bbox_source_xyxy`: Bounding box mapped back to `ORIGINAL_IMAGE_FRAME` via `TransformRecord.net_to_source_xy` and clamped to `[0, W_src] x [0, H_src]`.
  - `mask_source_hw`: Binary instance mask (`uint8`, `(H_src, W_src)`) in `ORIGINAL_IMAGE_FRAME`.
  - `crop_ref` (`SourceCropReference`): Source image crop bounds, `touches_border` flag, Laplacian/gradient sharpness score, and SHA-256 crop digest.
  - `is_known_class`: Explicit boolean (`True` for known taxonomy classes, `False` with `class_id = -1` and `class_label = "unknown_object"` for open-set/class-agnostic proposals).

### 2.3 Model, Preprocessing & License Provenance (`PerceptionModelManifest`)
- Each model adapter declares a `PerceptionModelManifest` containing `ModelManifestId` (`model_name`, `version`, `weights_sha256`), `license_spdx`, `PreprocessManifest` (`target_hw`, `color_space`, `mean`, `std`, `letterbox`), and `PerceptionCapabilityFlags`.
- Missing `model_name`, `version`, `weights_sha256`, or `license_spdx` fails `PerceptionModelManifest.validate()` with `StatusCode.INVALID_ARGUMENT`.

### 2.4 Capability-Gated Depth, Surface Normals & 3D Centroid Extraction
- Optional appearance embeddings (`AppearanceExtractor`), dense depth, and depth-derived surface normals (`compute_surface_normals_from_depth`) are controlled by explicit capability flags (`PerceptionCapabilityFlags`).
- A region's 3D camera-frame centroid (`centroid_camera_m`, `centroid_covariance_3d`) is computed **if and only if** a valid `CameraModelContract` is supplied and `scale_status in {METRIC_CONFIRMED, ANCHORED_PRIOR}`. Under `RELATIVE_UNSCALED` or `UNKNOWN`, `centroid_camera_m` remains `None`.

---

## 3. Verification
- C++20 unit tests in [`tests/cpp/test_spatial_perception_phase4.cpp`](file:///Users/denizhan/Desktop/SpaceTeknopoliVision/tests/cpp/test_spatial_perception_phase4.cpp).
- Python unit & CLI parity tests in [`tests/python/test_spatial_perception_phase4.py`](file:///Users/denizhan/Desktop/SpaceTeknopoliVision/tests/python/test_spatial_perception_phase4.py).
