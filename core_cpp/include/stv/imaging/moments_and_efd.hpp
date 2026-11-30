// core_cpp/include/stv/imaging/moments_and_efd.hpp
#pragma once

#include <cmath>
#include <cstdint>
#include <cstddef>
#include <array>
#include <vector>
#include <algorithm>
#include "stv/imaging/polygon_rasterizer.hpp"

namespace stv::imaging::geometry {

using stv::imaging::geom::Point2f;

/**
 * @brief Representation of an Elliptic Fourier Descriptor harmonic (a_n, b_n, c_n, d_n).
 * Defines a phasor ellipse in 2D Euclidean plane for frequency n.
 */
struct HarmonicCoeff2D {
    float a = 0.0f; // cos_x
    float b = 0.0f; // sin_x
    float c = 0.0f; // cos_y
    float d = 0.0f; // sin_y
};

/**
 * @brief Comprehensive differential geometry and algebraic shape descriptor.
 * Computed in O(V) time directly over polygon vertices using Green's boundary theorem.
 */
struct STVShapeDescriptor {
    float area = 0.0f;                  // Polygon area (px^2)
    float perimeter = 0.0f;             // Boundary arc-length perimeter (px)
    float centroid_x = 0.0f;            // Center of mass X
    float centroid_y = 0.0f;            // Center of mass Y
    float orientation_rad = 0.0f;       // Principal inertia axis angle [-pi/2, +pi/2]
    float major_axis_length = 0.0f;     // Equivalent ellipse major axis length
    float minor_axis_length = 0.0f;     // Equivalent ellipse minor axis length
    float eccentricity = 0.0f;          // Eccentricity in [0, 1) (0: circle, ->1: line)
    float circularity = 0.0f;           // 4 * pi * Area / Perimeter^2 (isoperimetric quotient)
    std::array<double, 7> hu_moments{}; // 7 raw orthogonal Hu invariants (phi_1 .. phi_7)
    std::array<float, 7> log_hu{};      // Sign-preserving log-scaled Hu signature (H_1 .. H_7)
};

/**
 * @brief SpaceTeknopoliVision Differential Shape Analyzer.
 * High-performance analytical polygon moment algebra, 2D inertia tensor, 7 Hu invariants,
 * and Kuhl & Giardina Elliptic Fourier Descriptors (EFD).
 */
class DifferentialShapeAnalyzer {
public:
    static constexpr double kPi = 3.14159265358979323846;

    /**
     * @brief Analyzes polygon shape using Green's Theorem boundary integrals in O(V) time.
     * Computes raw moments up to 3rd degree, Steiner central moments, 2D inertia tensor eigenvalues,
     * principal orientation angle, eccentricity, and 7 orthogonal Hu invariants.
     *
     * @param poly_xy Flattened vertex coordinate array [x0, y0, x1, y1, ..., x_{V-1}, y_{V-1}]
     * @param num_vertices Number of polygon vertices (V >= 3)
     */
    static STVShapeDescriptor analyze_polygon_green_moments(
        const float* __restrict poly_xy,
        size_t num_vertices
    ) noexcept;

    /**
     * @brief Overload for std::vector<Point2f>.
     */
    static inline STVShapeDescriptor analyze_polygon_green_moments(
        const std::vector<Point2f>& points
    ) noexcept {
        if (points.size() < 3) return STVShapeDescriptor{};
        return analyze_polygon_green_moments(
            reinterpret_cast<const float*>(points.data()),
            points.size()
        );
    }

    /**
     * @brief Computes Kuhl & Giardina closed-form analytical Elliptic Fourier Descriptors (EFD).
     *
     * @param poly_xy Flattened vertex coordinates [x0, y0, ..., x_{V-1}, y_{V-1}]
     * @param num_vertices Vertex count
     * @param num_harmonics Harmonic frequency count N_harm (default: 8)
     * @param normalize_invariant If true, normalizes for rotation, starting phase, and scale
     */
    static std::vector<HarmonicCoeff2D> compute_elliptic_fourier_descriptors(
        const float* __restrict poly_xy,
        size_t num_vertices,
        int32_t num_harmonics = 8,
        bool normalize_invariant = true
    );

    /**
     * @brief Overload for std::vector<Point2f>.
     */
    static inline std::vector<HarmonicCoeff2D> compute_elliptic_fourier_descriptors(
        const std::vector<Point2f>& points,
        int32_t num_harmonics = 8,
        bool normalize_invariant = true
    ) {
        if (points.size() < 3) return {};
        return compute_elliptic_fourier_descriptors(
            reinterpret_cast<const float*>(points.data()),
            points.size(),
            num_harmonics,
            normalize_invariant
        );
    }

    /**
     * @brief Reconstructs smooth closed contour vertices from Elliptic Fourier Descriptors.
     * Guarantees continuous, non-self-intersecting closed Jordan curves.
     *
     * @param a0 DC center X offset
     * @param c0 DC center Y offset
     * @param coeffs List of harmonic coefficients
     * @param num_output_points Desired output contour resolution M_pts (default: 64)
     * @return Flattened array of [x0, y0, ..., x_{M-1}, y_{M-1}]
     */
    static std::vector<float> reconstruct_contour_from_efd(
        float a0, float c0,
        const std::vector<HarmonicCoeff2D>& coeffs,
        size_t num_output_points = 64
    );
};

} // namespace stv::imaging::geometry
