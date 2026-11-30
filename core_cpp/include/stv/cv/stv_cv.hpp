#pragma once

/**
 * ==============================================================================
 * STV-CV: SpaceTeknopoliVision Native Computer Vision Umbrella Header
 * ==============================================================================
 * High-performance, zero-dependency C++20 computer vision engine.
 * Unifies all 16 core features:
 *
 *  1. IntegralTensor: O(1) local moments and energy tensors.
 *  2. GuidedEdgeFilter & Bilateral: Edge-preserving smoothing.
 *  3. CannyScharrEdge: Scharr gradients & trigonometry-free sector NMS.
 *  4. AdaptiveThreshold: Otsu, Kapur entropy, and O(1) Sauvola binarization.
 *  5. MorphologyVanHerk: O(1) prefix/suffix lattice morphology.
 *  6. CLAHERadiometry: Bilinear interpolated contrast limited AHE.
 *  7. ConnectedComponentsBBDT: 2x2 block CCL, inertia tensor, 7 Hu moments.
 *  8. DistanceTransformEDT: Felzenszwalb-Huttenlocher exact parabolic 2D EDT.
 *  9. StructureTensorCorners: Shi-Tomasi/Harris & 2D Taylor-Hessian subpixel.
 * 10. PyramidalLKOpticalFlow: Multi-scale Inverse-Compositional LK flow tracker.
 * 11. ProjectiveHomographyDLT: Hartley SVD DLT homography & PROSAC/RANSAC.
 * 12. LensUndistortLUT: Brown-Conrady model & Q16.16 fixed-point remapping.
 * 13. PerceptualColorLab: sRGB <-> XYZ <-> CIELab and analytical CIEDE2000.
 * 14. TemplateMatcherZNCC: O(1) integral-accelerated zero-mean cross correlation.
 * 15. HoughRadonPrimitives: Gradient-directed Hesse normal line & circle detection.
 * 16. PoissonSeamlessBlender: Dirichlet boundary Poisson PDE & Red-Black SOR.
 * ==============================================================================
 */

// Core Type and Memory Contracts
#include "stv/cv/types.hpp"

// Phase 1 (17.2.A)
#include "stv/cv/integral_tensor.hpp"
#include "stv/cv/guided_bilateral_filter.hpp"
#include "stv/cv/adaptive_threshold.hpp"
#include "stv/cv/morphology_vanherk.hpp"
#include "stv/cv/clahe_radiometry.hpp"
#include "stv/cv/perceptual_color_lab.hpp"

// Phase 2 (17.2.B)
#include "stv/cv/canny_scharr_edge.hpp"
#include "stv/cv/connected_components_bbdt.hpp"
#include "stv/cv/distance_transform_edt.hpp"
#include "stv/cv/hough_radon_primitives.hpp"

// Phase 3 (17.2.C)
#include "stv/cv/structure_tensor_corners.hpp"
#include "stv/cv/pyramidal_lk_optical_flow.hpp"
#include "stv/cv/projective_homography_dlt.hpp"
#include "stv/cv/lens_undistort_lut.hpp"
#include "stv/cv/template_matcher_zncc.hpp"
#include "stv/cv/poisson_seamless_blender.hpp"

// Foundational Core CV
#include "stv/cv/geometric_transforms.hpp"
#include "stv/cv/morphology.hpp"
#include "stv/cv/filters_and_features.hpp"
#include "stv/cv/color_and_connected_components.hpp"

// Phase 17.3.A (Feature Detection & Matching)
#include "stv/cv/fast_corner_detector.hpp"
#include "stv/cv/brief_descriptor.hpp"
#include "stv/cv/bf_matcher.hpp"

// Phase 17.3.B (Advanced Features & Approximate Matching)
#include "stv/cv/orb_feature_engine.hpp"
#include "stv/cv/sift_feature_engine.hpp"
#include "stv/cv/surf_feature_engine.hpp"
#include "stv/cv/approx_nn_index.hpp"

// Phase 17.3.C (Topological Segmentation, Watershed, SLIC & GrabCut)
#include "stv/cv/distance_peak_extractor.hpp"
#include "stv/cv/watershed_segmenter.hpp"
#include "stv/cv/slic_superpixel_engine.hpp"
#include "stv/cv/grabcut_segmenter.hpp"

// Phase 17.3.D (Background Subtraction & Video State Modeling)
#include "stv/cv/mog2_background_subtractor.hpp"
#include "stv/cv/knn_background_subtractor.hpp"

// Phase 17.3.E (Spectral Transforms, Phase Correlation & Integral Histogram)
#include "stv/cv/fft_engine.hpp"
#include "stv/cv/dct_engine.hpp"
#include "stv/cv/phase_correlator.hpp"
#include "stv/cv/integral_histogram.hpp"

// Phase 17.3.F (Farneback Dense Flow & CamShift/MeanShift Tracker)
#include "stv/cv/farneback_optical_flow.hpp"
#include "stv/cv/camshift_tracker.hpp"

// Phase 17.3.G (Geometry Primitives: Hull, MinAreaRect, Circle, MatchShapes, Line/Ellipse)
#include "stv/cv/geometry_primitives.hpp"

// Phase 17.3.H (FMM, Navier-Stokes and Active Contours)
#include "stv/cv/inpaint_fmm.hpp"
#include "stv/cv/inpaint_navier_stokes.hpp"
#include "stv/cv/active_contour_engine.hpp"



