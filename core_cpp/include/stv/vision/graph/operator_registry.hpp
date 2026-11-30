#pragma once

#include <vector>
#include <string>
#include <string_view>
#include <unordered_map>
#include "stv/vision/graph/operator_descriptor.hpp"

namespace stv::vision::graph {

/**
 * Central registry cataloging all 42 STV-CV operators with stable IDs and schemas.
 */
class OperatorRegistry {
public:
    static OperatorRegistry& instance() {
        static OperatorRegistry registry;
        return registry;
    }

    void register_operator(OperatorDescriptor desc) {
        if (desc.is_valid()) {
            descriptors_[desc.stable_id] = desc;
        }
    }

    [[nodiscard]] const OperatorDescriptor* find(std::string_view stable_id) const noexcept {
        auto it = descriptors_.find(std::string(stable_id));
        if (it != descriptors_.end()) {
            return &it->second;
        }
        return nullptr;
    }

    [[nodiscard]] size_t count() const noexcept {
        return descriptors_.size();
    }

    [[nodiscard]] std::vector<OperatorDescriptor> list_all() const {
        std::vector<OperatorDescriptor> list;
        list.reserve(descriptors_.size());
        for (const auto& [_, desc] : descriptors_) {
            list.push_back(desc);
        }
        return list;
    }

    [[nodiscard]] std::vector<OperatorDescriptor> find_by_category(std::string_view cat) const {
        std::vector<OperatorDescriptor> list;
        for (const auto& [_, desc] : descriptors_) {
            if (desc.category && desc.category == cat) {
                list.push_back(desc);
            }
        }
        return list;
    }

private:
    std::unordered_map<std::string, OperatorDescriptor> descriptors_;

    OperatorRegistry() {
        populate_42_modules();
    }

    void populate_42_modules() {
        // 1. Adaptive Threshold
        register_operator({
            "stv.cv.adaptive_threshold.v1", 1, StateKind::Stateless,
            GradientPolicy::None, Determinism::Deterministic,
            true, false, false, false, true, 4096,
            "Integral image accelerated local Gaussian/Mean adaptive threshold", "Filtering"
        });

        // 2. Perceptual Lab Color
        register_operator({
            "stv.cv.perceptual_color_lab.v1", 1, StateKind::Stateless,
            GradientPolicy::None, Determinism::Deterministic,
            true, false, false, false, false, 0,
            "sRGB to CIE-L*a*b* D65 white-point color transformation", "Color"
        });

        // 3. CLAHE Radiometry
        register_operator({
            "stv.cv.clahe_radiometry.v1", 1, StateKind::Stateless,
            GradientPolicy::None, Determinism::Deterministic,
            true, false, false, false, true, 65536,
            "Contrast Limited Adaptive Histogram Equalization with bilinear tile interpolation", "Radiometry"
        });

        // 4. Guided Bilateral Filter
        register_operator({
            "stv.cv.guided_bilateral_filter.v1", 1, StateKind::Stateless,
            GradientPolicy::None, Determinism::Deterministic,
            true, false, false, false, true, 8192,
            "Edge-preserving spatial and photometric range bilateral filter", "Filtering"
        });

        // 5. Morphology Van Herk
        register_operator({
            "stv.cv.morphology_vanherk.v1", 1, StateKind::Stateless,
            GradientPolicy::None, Determinism::Deterministic,
            true, false, false, false, true, 2048,
            "O(1) complexity Van Herk / Gil-Werman 1D-separable morphological erosion/dilation", "Morphology"
        });

        // 6. Integral Tensor
        register_operator({
            "stv.cv.integral_tensor.v1", 1, StateKind::Stateless,
            GradientPolicy::None, Determinism::Deterministic,
            true, false, false, false, true, 16384,
            "Single-pass prefix-sum 2D and 3D integral tensor calculator", "Integral"
        });

        // 7. Distance Transform EDT
        register_operator({
            "stv.cv.distance_transform_edt.v1", 1, StateKind::Stateless,
            GradientPolicy::None, Determinism::Deterministic,
            true, false, false, false, true, 32768,
            "Exact Euclidean Distance Transform via parabolic envelope intersection (Meijster/Felzenszwalb)", "Transforms"
        });

        // 8. Canny Scharr Edge
        register_operator({
            "stv.cv.canny_scharr_edge.v1", 1, StateKind::Stateless,
            GradientPolicy::None, Determinism::Deterministic,
            true, false, false, false, true, 16384,
            "Scharr 3x3 rotational invariant edge detection with double-threshold hysteresis", "Edge"
        });

        // 9. Connected Components BBDT
        register_operator({
            "stv.cv.connected_components_bbdt.v1", 1, StateKind::Stateless,
            GradientPolicy::None, Determinism::Deterministic,
            true, false, false, false, true, 65536,
            "Block-Based Decision Tree 2-pass connected components labeling with Union-Find", "Segmentation"
        });

        // 10. Hough Radon Primitives
        register_operator({
            "stv.cv.hough_radon_primitives.v1", 1, StateKind::Stateless,
            GradientPolicy::None, Determinism::Deterministic,
            true, false, false, false, true, 131072,
            "Parametric Radon accumulator for line and circle primitive extraction", "Geometry"
        });

        // 11. Structure Tensor Corners
        register_operator({
            "stv.cv.structure_tensor_corners.v1", 1, StateKind::Stateless,
            GradientPolicy::None, Determinism::Deterministic,
            true, false, false, false, true, 8192,
            "Harris-Shi-Tomasi second-moment structure tensor eigenvalue corner detector", "Features"
        });

        // 12. Projective Homography DLT
        register_operator({
            "stv.cv.projective_homography_dlt.v1", 1, StateKind::Stateless,
            GradientPolicy::None, Determinism::Deterministic,
            true, false, false, false, false, 0,
            "Direct Linear Transform 4-point projective homography with Hartley pre-conditioning", "Geometry"
        });

        // 13. Lens Undistort LUT
        register_operator({
            "stv.cv.lens_undistort_lut.v1", 1, StateKind::Stateless,
            GradientPolicy::None, Determinism::Deterministic,
            true, false, false, false, true, 262144,
            "Brown-Conrady 5-parameter radial and tangential lens distortion correction LUT", "Calibration"
        });

        // 14. Template Matcher ZNCC
        register_operator({
            "stv.cv.template_matcher_zncc.v1", 1, StateKind::Stateless,
            GradientPolicy::None, Determinism::Deterministic,
            true, false, false, false, true, 32768,
            "Zero-mean Normalized Cross Correlation template matching with integral variance maps", "Matching"
        });

        // 15. Poisson Seamless Blender
        register_operator({
            "stv.cv.poisson_seamless_blender.v1", 1, StateKind::Stateless,
            GradientPolicy::None, Determinism::Deterministic,
            true, false, false, false, true, 65536,
            "Gradient-domain Poisson PDE seamless image cloning via Jacobi/Gauss-Seidel iterations", "Restoration"
        });

        // 16. ORB Feature Engine
        register_operator({
            "stv.cv.orb_feature_engine.v1", 1, StateKind::Stateless,
            GradientPolicy::None, Determinism::Deterministic,
            true, false, false, false, true, 32768,
            "Oriented FAST and Rotated BRIEF 256-bit binary feature extractor", "Features"
        });

        // 17. FAST Corner Detector
        register_operator({
            "stv.cv.fast_corner_detector.v1", 1, StateKind::Stateless,
            GradientPolicy::None, Determinism::Deterministic,
            true, false, false, false, false, 0,
            "Bresenham circle FAST-9 corner detector with high-throughput early-exit tests", "Features"
        });

        // 18. BRIEF Descriptor
        register_operator({
            "stv.cv.brief_descriptor.v1", 1, StateKind::Stateless,
            GradientPolicy::None, Determinism::Deterministic,
            true, false, false, false, false, 0,
            "Binary Robust Independent Elementary Features 256-bit bitset generator", "Features"
        });

        // 19. BruteForce Matcher
        register_operator({
            "stv.cv.bf_matcher.v1", 1, StateKind::Stateless,
            GradientPolicy::None, Determinism::Deterministic,
            true, false, false, false, false, 0,
            "SIMD-accelerated Hamming popcount and L2 distance feature matcher with Lowe's ratio test", "Matching"
        });

        // 20. SIFT Feature Engine
        register_operator({
            "stv.cv.sift_feature_engine.v1", 1, StateKind::Stateless,
            GradientPolicy::None, Determinism::Deterministic,
            true, false, false, false, true, 131072,
            "Scale-Invariant Feature Transform with Difference-of-Gaussians pyramid and 128-D descriptors", "Features"
        });

        // 21. SURF Feature Engine
        register_operator({
            "stv.cv.surf_feature_engine.v1", 1, StateKind::Stateless,
            GradientPolicy::None, Determinism::Deterministic,
            true, false, false, false, true, 65536,
            "Speeded-Up Robust Features via integral image box filters and 64-D Haar wavelet descriptors", "Features"
        });

        // 22. Approx NN Index (FLANN)
        register_operator({
            "stv.cv.approx_nn_index.v1", 1, StateKind::Stateless,
            GradientPolicy::None, Determinism::Deterministic,
            true, false, false, false, true, 65536,
            "Randomized KD-Tree and hierarchical K-Means approximate nearest neighbor search index", "Matching"
        });

        // 23. Distance Peak Extractor
        register_operator({
            "stv.cv.distance_peak_extractor.v1", 1, StateKind::Stateless,
            GradientPolicy::None, Determinism::Deterministic,
            true, false, false, false, true, 16384,
            "Local Euclidean distance extrema extraction for morphological watershed seed generation", "Segmentation"
        });

        // 24. Watershed Segmenter
        register_operator({
            "stv.cv.watershed_segmenter.v1", 1, StateKind::Stateless,
            GradientPolicy::None, Determinism::Deterministic,
            true, false, false, false, true, 65536,
            "Meyer's priority-queue morphological flooding watershed segmentation", "Segmentation"
        });

        // 25. SLIC Superpixel Engine
        register_operator({
            "stv.cv.slic_superpixel_engine.v1", 1, StateKind::Stateless,
            GradientPolicy::None, Determinism::Deterministic,
            true, false, false, false, true, 65536,
            "Simple Linear Iterative Clustering 5D Labxy superpixel generator", "Segmentation"
        });

        // 26. GrabCut Segmenter
        register_operator({
            "stv.cv.grabcut_segmenter.v1", 1, StateKind::Stateless,
            GradientPolicy::None, Determinism::Deterministic,
            true, false, false, false, true, 131072,
            "Boykov-Kolmogorov min-cut/max-flow interactive foreground segmentation with GMM color models", "Segmentation"
        });

        // 27. MOG2 Background Subtractor
        register_operator({
            "stv.cv.mog2_background_subtractor.v1", 1, StateKind::PerStream,
            GradientPolicy::None, Determinism::Deterministic,
            true, true, false, false, true, 262144,
            "Adaptive Gaussian Mixture Model background subtractor with shadow classification", "Motion"
        });

        // 28. KNN Background Subtractor
        register_operator({
            "stv.cv.knn_background_subtractor.v1", 1, StateKind::PerStream,
            GradientPolicy::None, Determinism::Deterministic,
            true, true, false, false, true, 131072,
            "Non-parametric K-Nearest Neighbors background model with dynamic sample history", "Motion"
        });

        // 29. DCT 2D Engine
        register_operator({
            "stv.cv.dct_engine.v1", 1, StateKind::Stateless,
            GradientPolicy::None, Determinism::Deterministic,
            true, false, false, false, true, 16384,
            "Type-II 2D Discrete Cosine Transform with separable 1D butterfly acceleration", "Spectral"
        });

        // 30. FFT 2D Engine
        register_operator({
            "stv.cv.fft_engine.v1", 1, StateKind::Stateless,
            GradientPolicy::None, Determinism::Deterministic,
            true, false, false, false, true, 32768,
            "Radix-2 Cooley-Tukey 2D Fast Fourier Transform and frequency spectrum generator", "Spectral"
        });

        // 31. Phase Correlator
        register_operator({
            "stv.cv.phase_correlator.v1", 1, StateKind::Stateless,
            GradientPolicy::None, Determinism::Deterministic,
            true, false, false, false, true, 32768,
            "Sub-pixel Fourier phase correlation for translational camera motion estimation", "Motion"
        });

        // 32. Integral Histogram 3D
        register_operator({
            "stv.cv.integral_histogram.v1", 1, StateKind::Stateless,
            GradientPolicy::None, Determinism::Deterministic,
            true, false, false, false, true, 65536,
            "3D spatial color integral tensor for O(1) arbitrary rectangular histogram queries", "Histogram"
        });

        // 33. Farneback Optical Flow
        register_operator({
            "stv.cv.farneback_optical_flow.v1", 1, StateKind::Stateless,
            GradientPolicy::None, Determinism::Deterministic,
            true, false, false, false, true, 131072,
            "Two-frame dense optical flow estimation via quadratic polynomial expansion and multi-scale pyramids", "Motion"
        });

        // 34. Pyramidal LK Optical Flow
        register_operator({
            "stv.cv.pyramidal_lk_optical_flow.v1", 1, StateKind::Stateless,
            GradientPolicy::None, Determinism::Deterministic,
            true, false, false, false, true, 32768,
            "Iterative Lucas-Kanade optical flow on multi-level Gaussian pyramids with sub-pixel interpolation", "Motion"
        });

        // 35. MeanShift Tracker
        register_operator({
            "stv.cv.meanshift_tracker.v1", 1, StateKind::PerStream,
            GradientPolicy::None, Determinism::Deterministic,
            true, true, false, false, true, 8192,
            "Bhattacharyya coefficient kernel density gradient ascent spatial object tracker", "Tracking"
        });

        // 36. CamShift Tracker
        register_operator({
            "stv.cv.camshift_tracker.v1", 1, StateKind::PerStream,
            GradientPolicy::None, Determinism::Deterministic,
            true, true, false, false, true, 8192,
            "Continuously Adaptive MeanShift with second-moment orientation and scale adaptation", "Tracking"
        });

        // 37. Convex Hull
        register_operator({
            "stv.cv.convex_hull.v1", 1, StateKind::Stateless,
            GradientPolicy::None, Determinism::Deterministic,
            true, false, false, false, false, 0,
            "Andrew's Monotone Chain 2D convex hull algorithm with collinear point reduction", "Geometry"
        });

        // 38. Min Area Rect (OBB)
        register_operator({
            "stv.cv.min_area_rect.v1", 1, StateKind::Stateless,
            GradientPolicy::None, Determinism::Deterministic,
            true, false, false, false, false, 0,
            "Freeman-Shapira Rotating Calipers minimum enclosing oriented bounding box calculator", "Geometry"
        });

        // 39. Min Enclosing Circle
        register_operator({
            "stv.cv.min_enclosing_circle.v1", 1, StateKind::Stateless,
            GradientPolicy::None, Determinism::Deterministic,
            true, false, false, false, false, 0,
            "Welzl's linear expected time recursive minimum enclosing circumcircle algorithm", "Geometry"
        });

        // 40. Shape Similarity (Hu Moments)
        register_operator({
            "stv.cv.shape_similarity.v1", 1, StateKind::Stateless,
            GradientPolicy::None, Determinism::Deterministic,
            true, false, false, false, false, 0,
            "Translation, scale, and rotation invariant Hu 7-moment shape distance calculator", "Geometry"
        });

        // 41. Fit Primitives
        register_operator({
            "stv.cv.fit_primitives.v1", 1, StateKind::Stateless,
            GradientPolicy::None, Determinism::Deterministic,
            true, false, false, false, false, 0,
            "Huber robust M-estimator line fitting and Fitzgibbon Direct Least Squares algebraic ellipse fitting", "Geometry"
        });

        // 42. Inpaint and Snakes
        register_operator({
            "stv.cv.inpaint_and_snakes.v1", 1, StateKind::Stateless,
            GradientPolicy::None, Determinism::Deterministic,
            true, false, false, false, true, 65536,
            "PDE inpainting (FMM / Navier-Stokes) and Kass active contour energy minimization (Snakes)", "Restoration"
        });
    }
};

} // namespace stv::vision::graph
