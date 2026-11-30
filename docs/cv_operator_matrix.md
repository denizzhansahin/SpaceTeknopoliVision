# SpaceTeknopoliVision - STV-CV Operator Capability Matrix

## 1. Executive Summary

- **Total Registered Operators**: `42`
- **Callable Coverage**: `100.0%`
- **Canonical Domains**: `6`
- **Zero External Vision Dependencies**: Fully sovereign C++20 and vectorized engine.

### Domain Breakdown

| Canonical Domain | Operator Count | State Kind | Gradient Policy |
| :--- | :---: | :---: | :---: |
| `Geometry_Transforms` | 9 | stateless | none |
| `Color_Filtering` | 6 | stateless | none |
| `Contours_Morphology_CCL` | 4 | stateless | none |
| `Features_Matching` | 9 | stateless | none |
| `Motion_Tracking` | 7 | per_stream, stateless | none |
| `PDE_Spectral` | 7 | stateless | none |

### Policy Statistics

- **Differentiability**: none: 42
- **State Kind**: stateless: 38, per_stream: 4
- **Determinism**: deterministic: 42

---

## 2. Canonical Domain Specifications

### Domain: `Geometry_Transforms` (9 Operators)

| Operator ID | Version | State Kind | Differentiability | Parameters | Description |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `stv.cv.convex_hull.v1` | v1 | `stateless` | `none` | `—` | Monotone Chain / Graham Scan 2D convex polygon hull |
| `stv.cv.distance_transform_edt.v1` | v1 | `stateless` | `none` | `—` | Exact Euclidean Distance Transform |
| `stv.cv.fit_primitives.v1` | v1 | `stateless` | `none` | `primitive` | Algebraic least-squares ellipse and line fitting |
| `stv.cv.hough_radon_primitives.v1` | v1 | `stateless` | `none` | `threshold, min_line_length, max_line_gap` | Hough line and circular primitive detection |
| `stv.cv.lens_undistort_lut.v1` | v1 | `stateless` | `none` | `—` | Camera lens radial and tangential distortion correction |
| `stv.cv.min_area_rect.v1` | v1 | `stateless` | `none` | `—` | Minimum area rotated bounding box (OBB) |
| `stv.cv.min_enclosing_circle.v1` | v1 | `stateless` | `none` | `—` | Smallest enclosing circle (Welzl algorithm) |
| `stv.cv.projective_homography_dlt.v1` | v1 | `stateless` | `none` | `—` | Projective homography estimation using Direct Linear Transform |
| `stv.cv.shape_similarity.v1` | v1 | `stateless` | `none` | `method` | Hu moments algebraic invariant shape distance |

### Domain: `Color_Filtering` (6 Operators)

| Operator ID | Version | State Kind | Differentiability | Parameters | Description |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `stv.cv.adaptive_threshold.v1` | v1 | `stateless` | `none` | `max_value, method, threshold_type, block_size, C` | Adaptive thresholding with Gaussian or mean neighborhood |
| `stv.cv.clahe_radiometry.v1` | v1 | `stateless` | `none` | `clip_limit, tile_grid_size` | Contrast Limited Adaptive Histogram Equalization |
| `stv.cv.guided_bilateral_filter.v1` | v1 | `stateless` | `none` | `d, sigma_color, sigma_space` | Edge-preserving bilateral image filter |
| `stv.cv.integral_histogram.v1` | v1 | `stateless` | `none` | `bins` | 3D spatial-color integral histogram tensor |
| `stv.cv.integral_tensor.v1` | v1 | `stateless` | `none` | `—` | Integral image / summed area table |
| `stv.cv.perceptual_color_lab.v1` | v1 | `stateless` | `none` | `—` | sRGB to CIE Lab perceptual color conversion |

### Domain: `Contours_Morphology_CCL` (4 Operators)

| Operator ID | Version | State Kind | Differentiability | Parameters | Description |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `stv.cv.canny_scharr_edge.v1` | v1 | `stateless` | `none` | `low_threshold, high_threshold` | Canny edge detector with rotation-invariant Scharr kernel |
| `stv.cv.connected_components_bbdt.v1` | v1 | `stateless` | `none` | `connectivity` | Connected components labeling via BBDT algorithm |
| `stv.cv.distance_peak_extractor.v1` | v1 | `stateless` | `none` | `min_distance` | Local maxima peak extractor from distance transform |
| `stv.cv.morphology_vanherk.v1` | v1 | `stateless` | `none` | `op, kernel_size` | Fast morphological operations (erode, dilate, open, close) |

### Domain: `Features_Matching` (9 Operators)

| Operator ID | Version | State Kind | Differentiability | Parameters | Description |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `stv.cv.approx_nn_index.v1` | v1 | `stateless` | `none` | `—` | Fast approximate nearest neighbor KD-tree search index |
| `stv.cv.bf_matcher.v1` | v1 | `stateless` | `none` | `norm_type, cross_check` | Brute-force descriptor matcher with Hamming or L2 metric |
| `stv.cv.brief_descriptor.v1` | v1 | `stateless` | `none` | `—` | Binary Robust Independent Elementary Features descriptor |
| `stv.cv.fast_corner_detector.v1` | v1 | `stateless` | `none` | `threshold, nonmax_suppression` | Features from Accelerated Segment Test (FAST) |
| `stv.cv.orb_feature_engine.v1` | v1 | `stateless` | `none` | `n_features` | Oriented FAST and Rotated BRIEF keypoint detector & descriptor |
| `stv.cv.sift_feature_engine.v1` | v1 | `stateless` | `none` | `n_features` | Scale-Invariant Feature Transform engine |
| `stv.cv.structure_tensor_corners.v1` | v1 | `stateless` | `none` | `block_size, ksize, k` | Harris and Shi-Tomasi corner detection via structure tensor |
| `stv.cv.surf_feature_engine.v1` | v1 | `stateless` | `none` | `hessian_threshold` | Speeded-Up Robust Features engine |
| `stv.cv.template_matcher_zncc.v1` | v1 | `stateless` | `none` | `—` | Zero-mean Normalized Cross-Correlation template matcher |

### Domain: `Motion_Tracking` (7 Operators)

| Operator ID | Version | State Kind | Differentiability | Parameters | Description |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `stv.cv.camshift_tracker.v1` | v1 | `per_stream` | `none` | `—` | Continuously Adaptive MeanShift object tracker |
| `stv.cv.farneback_optical_flow.v1` | v1 | `stateless` | `none` | `pyr_scale, levels, winsize` | Gunnar Farneback dense optical flow polynomial expansion |
| `stv.cv.knn_background_subtractor.v1` | v1 | `per_stream` | `none` | `history, dist2_threshold, detect_shadows` | K-Nearest Neighbors background subtractor |
| `stv.cv.meanshift_tracker.v1` | v1 | `per_stream` | `none` | `—` | MeanShift spatial object mode seeker |
| `stv.cv.mog2_background_subtractor.v1` | v1 | `per_stream` | `none` | `history, var_threshold, detect_shadows` | Gaussian Mixture Model background subtractor |
| `stv.cv.phase_correlator.v1` | v1 | `stateless` | `none` | `—` | Fourier phase correlation sub-pixel translation estimator |
| `stv.cv.pyramidal_lk_optical_flow.v1` | v1 | `stateless` | `none` | `win_size, max_level` | Pyramidal Lucas-Kanade sparse optical flow tracker |

### Domain: `PDE_Spectral` (7 Operators)

| Operator ID | Version | State Kind | Differentiability | Parameters | Description |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `stv.cv.dct_engine.v1` | v1 | `stateless` | `none` | `—` | 2D Discrete Cosine Transform spectral decomposition |
| `stv.cv.fft_engine.v1` | v1 | `stateless` | `none` | `—` | 2D Fast Fourier Transform frequency domain engine |
| `stv.cv.grabcut_segmenter.v1` | v1 | `stateless` | `none` | `iters` | Iterative graph-cut and GMM foreground segmentation |
| `stv.cv.inpaint_and_snakes.v1` | v1 | `stateless` | `none` | `mode, radius` | Fast Marching Method and Navier-Stokes PDE inpainting |
| `stv.cv.poisson_seamless_blender.v1` | v1 | `stateless` | `none` | `center` | Poisson gradient domain seamless image cloning |
| `stv.cv.slic_superpixel_engine.v1` | v1 | `stateless` | `none` | `n_segments, compactness` | Simple Linear Iterative Clustering superpixel engine |
| `stv.cv.watershed_segmenter.v1` | v1 | `stateless` | `none` | `—` | Marker-controlled watershed segmentation |

