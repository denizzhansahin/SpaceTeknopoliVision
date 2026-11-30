#include "test_framework.hpp"
#include "stv/cv/stv_cv.hpp"
#include <vector>
#include <cmath>
#include <algorithm>
#include <numbers>

using namespace stv::cv;

// 1. ConvexHull: Concave polygon hull extraction, area and point containment
STV_TEST(STVConvexHull, ConcaveCloudAndContainment) {
    // Square with a dent in the right side: (0,0), (4,0), (2,2), (4,4), (0,4)
    std::vector<Point2f> pts = {
        {0.0f, 0.0f},
        {4.0f, 0.0f},
        {2.0f, 2.0f}, // Internal cavity point
        {4.0f, 4.0f},
        {0.0f, 4.0f}
    };

    std::vector<Point2f> hull = ConvexHull2D::compute(pts.data(), pts.size(), false);

    // Convex hull of 4x4 square must have 4 vertices (the dent at (2,2) is eliminated)
    ASSERT_EQ(hull.size(), 4UL);

    const double area = ConvexHull2D::polygon_area(hull);
    ASSERT_NEAR(area, 16.0, 1e-4);

    const double perim = ConvexHull2D::arc_length(hull);
    ASSERT_NEAR(perim, 16.0, 1e-4);
}

// 2. ConvexHull: Collinear points and degenerate clouds
STV_TEST(STVConvexHull, CollinearAndDegenerate) {
    // Points strictly along line y = x
    std::vector<Point2f> line_pts = {
        {0.0f, 0.0f},
        {1.0f, 1.0f},
        {2.0f, 2.0f},
        {3.0f, 3.0f},
        {4.0f, 4.0f}
    };

    std::vector<Point2f> hull = ConvexHull2D::compute(line_pts.data(), line_pts.size());
    // Hull of collinear points collapses to the 2 extremes
    ASSERT_EQ(hull.size(), 2UL);
    ASSERT_NEAR(hull[0].x, 0.0f, 1e-4f);
    ASSERT_NEAR(hull[1].x, 4.0f, 1e-4f);

    // Single point cloud
    std::vector<Point2f> single_pt = {{10.0f, 20.0f}};
    std::vector<Point2f> h_single = ConvexHull2D::compute(single_pt.data(), 1);
    ASSERT_EQ(h_single.size(), 1UL);

    // Empty cloud
    std::vector<Point2f> h_empty = ConvexHull2D::compute(nullptr, 0);
    ASSERT_TRUE(h_empty.empty());
}

// 3. MinAreaRect: Rotated synthetic rectangle recovery
STV_TEST(STVMinAreaRect, RotatedSyntheticRectangles) {
    // Rectangle: width = 40, height = 20, center = (50, 50), angle = 30 deg
    const float true_w = 40.0f;
    const float true_h = 20.0f;
    const float true_cx = 50.0f;
    const float true_cy = 50.0f;
    const float angle_rad = 30.0f * static_cast<float>(std::numbers::pi) / 180.0f;

    const float cos_a = std::cos(angle_rad);
    const float sin_a = std::sin(angle_rad);

    std::vector<Point2f> corners(4);
    const float hw = true_w * 0.5f;
    const float hh = true_h * 0.5f;

    const float local_x[4] = {-hw, hw, hw, -hw};
    const float local_y[4] = {-hh, -hh, hh, hh};

    for (int32_t i = 0; i < 4; ++i) {
        corners[i].x = true_cx + local_x[i] * cos_a - local_y[i] * sin_a;
        corners[i].y = true_cy + local_x[i] * sin_a + local_y[i] * cos_a;
    }

    RotatedRect2f rect = MinimumAreaRectangle::fit(corners.data(), corners.size());

    ASSERT_NEAR(rect.center.x, true_cx, 1e-2f);
    ASSERT_NEAR(rect.center.y, true_cy, 1e-2f);
    ASSERT_NEAR(rect.width, true_w, 1e-2f);
    ASSERT_NEAR(rect.height, true_h, 1e-2f);

    // Normalized angle difference modulo 90
    float angle_diff = std::abs(rect.angle_deg - 30.0f);
    while (angle_diff > 45.0f) angle_diff = std::abs(angle_diff - 90.0f);
    ASSERT_NEAR(angle_diff, 0.0f, 1e-1f);
}

// 4. MinEnclosingCircle: Right triangle hypotenuse diameter and point containment
STV_TEST(STVMinEnclosingCircle, PointContainmentAndCircumcircle) {
    // Right triangle (0,0), (6,0), (0,8) with hypotenuse length 10
    std::vector<Point2f> triangle = {
        {0.0f, 0.0f},
        {6.0f, 0.0f},
        {0.0f, 8.0f}
    };

    Circle2f circ = MinimumEnclosingCircle::fit(triangle.data(), triangle.size());

    // Circumcircle of right triangle is centered at midpoint of hypotenuse (3, 4), radius = 5
    ASSERT_NEAR(circ.center.x, 3.0f, 1e-3f);
    ASSERT_NEAR(circ.center.y, 4.0f, 1e-3f);
    ASSERT_NEAR(circ.radius, 5.0f, 1e-3f);

    // Random point cloud: every point must be enclosed within radius + eps
    std::vector<Point2f> cloud(50);
    for (size_t i = 0; i < cloud.size(); ++i) {
        cloud[i].x = static_cast<float>((i * 17) % 64);
        cloud[i].y = static_cast<float>((i * 31) % 64);
    }

    Circle2f cloud_circ = MinimumEnclosingCircle::fit(cloud.data(), cloud.size());
    ASSERT_TRUE(cloud_circ.radius > 0.0f);

    for (const auto& pt : cloud) {
        const double dx = cloud_circ.center.x - pt.x;
        const double dy = cloud_circ.center.y - pt.y;
        const double d = std::sqrt(dx * dx + dy * dy);
        ASSERT_TRUE(d <= cloud_circ.radius + 1e-4);
    }

}

// 5. ShapeSimilarity: Hu moments scale, rotation, and translation invariance
STV_TEST(STVShapeSimilarity, HuMomentsInvariance) {
    // Shape A: Square 10x10 at origin
    std::vector<Point2f> sq_a = {
        {0.0f, 0.0f}, {10.0f, 0.0f}, {10.0f, 10.0f}, {0.0f, 10.0f}
    };

    // Shape B: Scaled 2x, translated to (100, 100), and rotated 45 degrees
    const float cos45 = std::sqrt(0.5f);
    const float sin45 = cos45;
    std::vector<Point2f> sq_b(4);
    for (int32_t i = 0; i < 4; ++i) {
        const float x = (sq_a[i].x - 5.0f) * 2.0f;
        const float y = (sq_a[i].y - 5.0f) * 2.0f;
        sq_b[i].x = 100.0f + x * cos45 - y * sin45;
        sq_b[i].y = 100.0f + x * sin45 + y * cos45;
    }

    // Identical shape should give 0
    const float dist_self = ShapeSimilarity::compare(sq_a, sq_a, ShapeSimilarity::MatchMethod::I1);
    ASSERT_NEAR(dist_self, 0.0f, 1e-5f);

    // Transformed shape should have near-zero distance
    const float dist_transformed = ShapeSimilarity::compare(sq_a, sq_b, ShapeSimilarity::MatchMethod::I1);
    ASSERT_TRUE(dist_transformed < 0.05f);



    // Different shape: right triangle
    std::vector<Point2f> triangle = {
        {0.0f, 0.0f}, {20.0f, 0.0f}, {0.0f, 10.0f}
    };
    const float dist_diff = ShapeSimilarity::compare(sq_a, triangle, ShapeSimilarity::MatchMethod::I1);
    ASSERT_TRUE(dist_diff > dist_transformed * 5.0f);
}

// 6. FitLine: Robust Huber M-estimator with 30% gross outliers
STV_TEST(STVFitLine, RobustHuberVsOutliers) {
    // True line: y = 2.0 * x + 5.0 -> direction proportional to (1, 2) -> unit (1/sqrt(5), 2/sqrt(5))
    const float true_slope = 2.0f;
    const float true_intercept = 5.0f;

    std::vector<Point2f> pts;
    // 40 inlier points with small noise
    for (int32_t i = 0; i < 40; ++i) {
        const float x = static_cast<float>(i);
        const float y = true_slope * x + true_intercept + 0.1f * std::sin(static_cast<float>(i));
        pts.push_back({x, y});
    }

    // 15 gross outliers
    for (int32_t i = 0; i < 15; ++i) {
        const float x = static_cast<float>(i * 2);
        const float y = -50.0f - static_cast<float>(i * 5);
        pts.push_back({x, y});
    }

    Line2f line = GeometricModelFitter::fit_line(pts.data(), pts.size(), GeometricModelFitter::LineDistType::HUBER, 2.0f);

    // Direction vector slope dy/dx should be close to 2.0
    ASSERT_TRUE(std::abs(line.direction.x) > 1e-4f);
    const float est_slope = line.direction.y / line.direction.x;
    ASSERT_NEAR(est_slope, true_slope, 0.15f);



    // Point on line should satisfy y - m*x ~ intercept
    const float est_intercept = line.point.y - est_slope * line.point.x;
    ASSERT_NEAR(est_intercept, true_intercept, 1.5f);
}

// 7. FitEllipse: Direct Least Squares ellipse fitting
STV_TEST(STVFitEllipse, DirectLeastSquares) {
    // Ellipse: center = (40, 50), semi-major = 20 (height = 40), semi-minor = 10 (width = 20)
    const float cx = 40.0f;
    const float cy = 50.0f;
    const float sa = 20.0f;
    const float sb = 10.0f;

    std::vector<Point2f> pts;
    for (int32_t i = 0; i < 36; ++i) {
        const float theta = static_cast<float>(i) * 10.0f * static_cast<float>(std::numbers::pi) / 180.0f;
        const float x = cx + sb * std::cos(theta);
        const float y = cy + sa * std::sin(theta);
        pts.push_back({x, y});
    }

    RotatedRect2f ellipse = GeometricModelFitter::fit_ellipse(pts.data(), pts.size());

    ASSERT_NEAR(ellipse.center.x, cx, 0.5f);
    ASSERT_NEAR(ellipse.center.y, cy, 0.5f);

    // Diameters: 2*sb = 20, 2*sa = 40
    const float dim_min = std::min(ellipse.width, ellipse.height);
    const float dim_max = std::max(ellipse.width, ellipse.height);
    ASSERT_NEAR(dim_min, 2.0f * sb, 1.0f);
    ASSERT_NEAR(dim_max, 2.0f * sa, 1.0f);
}

// 8. FitPrimitives: Degenerate edge case handling without crash
STV_TEST(STVFitPrimitives, DegenerateSafeties) {
    // Collinear points for ellipse (degenerate: < 5 points or strictly collinear)
    std::vector<Point2f> collinear_pts = {
        {0.0f, 0.0f}, {1.0f, 1.0f}, {2.0f, 2.0f}, {3.0f, 3.0f}, {4.0f, 4.0f}
    };
    RotatedRect2f deg_ellipse = GeometricModelFitter::fit_ellipse(collinear_pts.data(), collinear_pts.size());
    ASSERT_FALSE(std::isnan(deg_ellipse.center.x));
    ASSERT_FALSE(std::isnan(deg_ellipse.center.y));

    // Fit line with empty points
    Line2f empty_line = GeometricModelFitter::fit_line(nullptr, 0);
    ASSERT_FALSE(std::isnan(empty_line.point.x));
    ASSERT_FALSE(std::isnan(empty_line.direction.x));

    // MinEnclosingCircle with 2 duplicate points
    std::vector<Point2f> dup_pts = {{5.0f, 5.0f}, {5.0f, 5.0f}};
    Circle2f dup_circ = MinimumEnclosingCircle::fit(dup_pts.data(), dup_pts.size());
    ASSERT_NEAR(dup_circ.radius, 0.0f, 1e-4f);
    ASSERT_NEAR(dup_circ.center.x, 5.0f, 1e-4f);
}
