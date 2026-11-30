#pragma once

#include "stv/cv/types.hpp"
#include <vector>
#include <cstdint>
#include <cstddef>

namespace stv::cv {

/**
 * 2D Convex Hull extraction using Andrew's Monotone Chain algorithm.
 * Guarantees O(N log N) computational complexity and double-precision orientation robustness.
 */
class ConvexHull2D {
public:
    /**
     * Computes the convex hull of a 2D point set.
     * Output points are ordered counter-clockwise (default) or clockwise.
     */
    static std::vector<Point2f> compute(
        const Point2f* points,
        size_t count,
        bool clockwise = false
    );

    /**
     * Calculates the signed/unsigned polygonal area of a closed 2D polygon.
     */
    static double polygon_area(const std::vector<Point2f>& polygon, bool signed_area = false);

    /**
     * Calculates the perimeter (arc length) of a 2D polygon or contour.
     */
    static double arc_length(const std::vector<Point2f>& curve, bool is_closed = true);
};

/**
 * Minimum Area Bounding Rectangle using Rotating Calipers on the convex hull.
 */
class MinimumAreaRectangle {
public:
    /**
     * Fits the minimum area rotated bounding box enclosing the point set.
     */
    static RotatedRect2f fit(const Point2f* points, size_t count);
};

/**
 * Minimum Enclosing Circle using Welzl's randomized linear-time algorithm.
 */
class MinimumEnclosingCircle {
public:
    /**
     * Computes the smallest circle containing all input points.
     */
    static Circle2f fit(const Point2f* points, size_t count);
};

/**
 * Hu Moment invariant shape similarity comparison.
 */
class ShapeSimilarity {
public:
    enum class MatchMethod : uint8_t {
        I1 = 1, // Sum of absolute reciprocal differences
        I2 = 2, // Sum of absolute log differences
        I3 = 3  // Maximum relative log difference
    };

    /**
     * Compares two sets of 7 Hu moment invariants.
     */
    static float compare(
        const float hu_a[7],
        const float hu_b[7],
        MatchMethod method = MatchMethod::I1
    );

    /**
     * Extracts Hu moments directly from a 2D polygon contour and compares them.
     */
    static float compare(
        const std::vector<Point2f>& contour_a,
        const std::vector<Point2f>& contour_b,
        MatchMethod method = MatchMethod::I1
    );

    /**
     * Helper to compute the 7 Hu invariants from a 2D contour point sequence.
     */
    static void compute_hu_moments(
        const Point2f* points,
        size_t count,
        float out_hu[7]
    );
};

/**
 * Robust geometric primitive fitting: 2D Lines and Direct Least Squares Ellipses.
 */
class GeometricModelFitter {
public:
    enum class LineDistType : uint8_t {
        L2 = 0,    // Standard Total Least Squares (Orthogonal PCA)
        L1 = 1,    // L1 norm (Laplace M-Estimator)
        HUBER = 2, // Huber loss with threshold delta
        WELSCH = 3 // Welsch loss
    };

    /**
     * Fits a robust 2D line through a noisy point set using IRLS.
     * Returns a point on the line and a unit direction vector.
     */
    static Line2f fit_line(
        const Point2f* points,
        size_t count,
        LineDistType dist_type = LineDistType::HUBER,
        float param = 1.0f
    );

    /**
     * Fits an ellipse through at least 5 points using Fitzgibbon's Direct Least Squares algorithm.
     * Returns center, axes dimensions (width, height) and orientation angle in degrees.
     */
    static RotatedRect2f fit_ellipse(
        const Point2f* points,
        size_t count
    );
};

} // namespace stv::cv
