#include "stv/cv/geometry_primitives.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <numbers>

namespace stv::cv {

namespace {

// 2D cross product: orient(a, b, c) > 0 means CCW turn, < 0 means CW turn, == 0 collinear
inline double cross_orient(Point2f a, Point2f b, Point2f c) noexcept {
    return (static_cast<double>(b.x) - a.x) * (static_cast<double>(c.y) - a.y) -
           (static_cast<double>(b.y) - a.y) * (static_cast<double>(c.x) - a.x);
}

// Distance between two points
inline double dist_sq(Point2f a, Point2f b) noexcept {
    const double dx = static_cast<double>(a.x) - b.x;
    const double dy = static_cast<double>(a.y) - b.y;
    return dx * dx + dy * dy;
}

// 3x3 matrix inverse helper
bool invert_3x3(const double A[3][3], double inv[3][3]) {
    const double det = A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1]) -
                       A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0]) +
                       A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]);

    if (std::abs(det) < 1e-15) return false;

    const double inv_det = 1.0 / det;

    inv[0][0] = (A[1][1] * A[2][2] - A[1][2] * A[2][1]) * inv_det;
    inv[0][1] = (A[0][2] * A[2][1] - A[0][1] * A[2][2]) * inv_det;
    inv[0][2] = (A[0][1] * A[1][2] - A[0][2] * A[1][1]) * inv_det;

    inv[1][0] = (A[1][2] * A[2][0] - A[1][0] * A[2][2]) * inv_det;
    inv[1][1] = (A[0][0] * A[2][2] - A[0][2] * A[2][0]) * inv_det;
    inv[1][2] = (A[0][2] * A[1][0] - A[0][0] * A[1][2]) * inv_det;

    inv[2][0] = (A[1][0] * A[2][1] - A[1][1] * A[2][0]) * inv_det;
    inv[2][1] = (A[0][1] * A[2][0] - A[0][0] * A[2][1]) * inv_det;
    inv[2][2] = (A[0][0] * A[1][1] - A[0][1] * A[1][0]) * inv_det;

    return true;
}

} // namespace

// ============================================================================
// 1. ConvexHull2D Implementation (Andrew's Monotone Chain O(N log N))
// ============================================================================

std::vector<Point2f> ConvexHull2D::compute(
    const Point2f* points,
    size_t count,
    bool clockwise
) {
    if (!points || count == 0) return {};
    if (count == 1) return {points[0]};

    std::vector<Point2f> pts(points, points + count);

    // Sort lexicographically by x, then by y
    std::sort(pts.begin(), pts.end(), [](const Point2f& a, const Point2f& b) {
        if (std::abs(a.x - b.x) > 1e-6f) return a.x < b.x;
        return a.y < b.y;
    });

    // Remove duplicates
    pts.erase(std::unique(pts.begin(), pts.end(), [](const Point2f& a, const Point2f& b) {
        return std::abs(a.x - b.x) < 1e-6f && std::abs(a.y - b.y) < 1e-6f;
    }), pts.end());

    const size_t n = pts.size();
    if (n <= 2) return pts;

    std::vector<Point2f> lower;
    lower.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        while (lower.size() >= 2 && cross_orient(lower[lower.size() - 2], lower.back(), pts[i]) <= 1e-9) {
            lower.pop_back();
        }
        lower.push_back(pts[i]);
    }

    std::vector<Point2f> upper;
    upper.reserve(n);
    for (int64_t i = static_cast<int64_t>(n) - 1; i >= 0; --i) {
        while (upper.size() >= 2 && cross_orient(upper[upper.size() - 2], upper.back(), pts[static_cast<size_t>(i)]) <= 1e-9) {
            upper.pop_back();
        }
        upper.push_back(pts[static_cast<size_t>(i)]);
    }

    // Combine lower and upper hulls, omitting duplicate endpoints
    lower.pop_back();
    upper.pop_back();
    lower.insert(lower.end(), upper.begin(), upper.end());

    if (clockwise && lower.size() >= 3) {
        std::reverse(lower.begin() + 1, lower.end());
    }

    return lower;
}

double ConvexHull2D::polygon_area(const std::vector<Point2f>& polygon, bool signed_area) {
    const size_t n = polygon.size();
    if (n < 3) return 0.0;

    double area = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const size_t next = (i + 1) % n;
        area += (static_cast<double>(polygon[i].x) * polygon[next].y -
                 static_cast<double>(polygon[next].x) * polygon[i].y);
    }
    area *= 0.5;

    return signed_area ? area : std::abs(area);
}

double ConvexHull2D::arc_length(const std::vector<Point2f>& curve, bool is_closed) {
    const size_t n = curve.size();
    if (n < 2) return 0.0;

    double len = 0.0;
    const size_t limit = is_closed ? n : (n - 1);
    for (size_t i = 0; i < limit; ++i) {
        const size_t next = (i + 1) % n;
        len += std::sqrt(dist_sq(curve[i], curve[next]));
    }
    return len;
}

// ============================================================================
// 2. MinimumAreaRectangle Implementation (Rotating Calipers)
// ============================================================================

RotatedRect2f MinimumAreaRectangle::fit(const Point2f* points, size_t count) {
    if (!points || count == 0) return RotatedRect2f{};
    if (count == 1) return RotatedRect2f{points[0], 0.0f, 0.0f, 0.0f};

    if (count == 2) {
        const float dx = points[1].x - points[0].x;
        const float dy = points[1].y - points[0].y;
        const float len = std::sqrt(dx * dx + dy * dy);
        const float angle = static_cast<float>(std::atan2(dy, dx) * 180.0 / std::numbers::pi);
        const Point2f center{(points[0].x + points[1].x) * 0.5f, (points[0].y + points[1].y) * 0.5f};
        return RotatedRect2f{center, len, 0.0f, angle};
    }

    // 1. Compute 2D Convex Hull
    const std::vector<Point2f> hull = ConvexHull2D::compute(points, count, false);
    const size_t h = hull.size();
    if (h == 0) return RotatedRect2f{};
    if (h == 1) return RotatedRect2f{hull[0], 0.0f, 0.0f, 0.0f};
    if (h == 2) {
        return fit(hull.data(), 2);
    }

    double min_area = std::numeric_limits<double>::infinity();
    RotatedRect2f best_rect;

    // 2. Iterate each hull edge as rectangle candidate direction
    for (size_t i = 0; i < h; ++i) {
        const Point2f p1 = hull[i];
        const Point2f p2 = hull[(i + 1) % h];

        const double dx = static_cast<double>(p2.x) - p1.x;
        const double dy = static_cast<double>(p2.y) - p1.y;
        const double edge_len = std::sqrt(dx * dx + dy * dy);
        if (edge_len < 1e-7) continue;

        const double ux = dx / edge_len;
        const double uy = dy / edge_len;
        const double vx = -uy;
        const double vy = ux;

        double u_min = std::numeric_limits<double>::infinity();
        double u_max = -std::numeric_limits<double>::infinity();
        double v_min = std::numeric_limits<double>::infinity();
        double v_max = -std::numeric_limits<double>::infinity();

        for (const auto& pt : hull) {
            const double proj_u = pt.x * ux + pt.y * uy;
            const double proj_v = pt.x * vx + pt.y * vy;

            u_min = std::min(u_min, proj_u);
            u_max = std::max(u_max, proj_u);
            v_min = std::min(v_min, proj_v);
            v_max = std::max(v_max, proj_v);
        }

        const double width = u_max - u_min;
        const double height = v_max - v_min;
        const double area = width * height;

        if (area < min_area) {
            min_area = area;

            const double center_u = (u_min + u_max) * 0.5;
            const double center_v = (v_min + v_max) * 0.5;

            const float cx = static_cast<float>(center_u * ux + center_v * vx);
            const float cy = static_cast<float>(center_u * uy + center_v * vy);
            const float angle = static_cast<float>(std::atan2(uy, ux) * 180.0 / std::numbers::pi);

            best_rect.center = {cx, cy};
            best_rect.width = static_cast<float>(width);
            best_rect.height = static_cast<float>(height);
            best_rect.angle_deg = angle;
        }
    }

    // Canonical normalization: width >= height
    if (best_rect.width < best_rect.height) {
        std::swap(best_rect.width, best_rect.height);
        best_rect.angle_deg += 90.0f;
    }
    while (best_rect.angle_deg > 90.0f) best_rect.angle_deg -= 180.0f;
    while (best_rect.angle_deg <= -90.0f) best_rect.angle_deg += 180.0f;

    return best_rect;
}

// ============================================================================
// 3. MinimumEnclosingCircle Implementation (Welzl's Expected O(N) Algorithm)
// ============================================================================

namespace {

Circle2f circle_from_1_point(Point2f p) {
    return Circle2f{p, 0.0f};
}

Circle2f circle_from_2_points(Point2f a, Point2f b) {
    const Point2f center{(a.x + b.x) * 0.5f, (a.y + b.y) * 0.5f};
    const float radius = static_cast<float>(0.5 * std::sqrt(dist_sq(a, b)));
    return Circle2f{center, radius};
}

Circle2f circle_from_3_points(Point2f a, Point2f b, Point2f c) {
    const double d = 2.0 * ((static_cast<double>(a.x) - c.x) * (static_cast<double>(b.y) - c.y) -
                            (static_cast<double>(b.x) - c.x) * (static_cast<double>(a.y) - c.y));

    if (std::abs(d) < 1e-9) {
        // Degenerate collinear case: find diameter of pair that encloses the 3rd
        const Circle2f c1 = circle_from_2_points(a, b);
        const Circle2f c2 = circle_from_2_points(b, c);
        const Circle2f c3 = circle_from_2_points(c, a);

        auto contains = [](Circle2f circ, Point2f p) {
            return std::sqrt(dist_sq(circ.center, p)) <= circ.radius + 1e-4f;
        };

        if (contains(c1, c)) return c1;
        if (contains(c2, a)) return c2;
        return c3;
    }

    const double da = (static_cast<double>(a.x) - c.x) * (static_cast<double>(a.x) - c.x) +
                      (static_cast<double>(a.y) - c.y) * (static_cast<double>(a.y) - c.y);
    const double db = (static_cast<double>(b.x) - c.x) * (static_cast<double>(b.x) - c.x) +
                      (static_cast<double>(b.y) - c.y) * (static_cast<double>(b.y) - c.y);

    const double cx_prime = (da * (static_cast<double>(b.y) - c.y) - db * (static_cast<double>(a.y) - c.y)) / d;
    const double cy_prime = (db * (static_cast<double>(a.x) - c.x) - da * (static_cast<double>(b.x) - c.x)) / d;

    const Point2f center{static_cast<float>(c.x + cx_prime), static_cast<float>(c.y + cy_prime)};
    const float radius = static_cast<float>(std::sqrt(cx_prime * cx_prime + cy_prime * cy_prime));

    return Circle2f{center, radius};
}

inline bool point_in_circle(Circle2f c, Point2f p) {
    return dist_sq(c.center, p) <= (static_cast<double>(c.radius) + 1e-5) * (static_cast<double>(c.radius) + 1e-5);
}

// Welzl recursive helper with boundary set R (max size 3)
Circle2f welzl_internal(
    const std::vector<Point2f>& pts,
    size_t n,
    std::vector<Point2f> r
) {
    if (n == 0 || r.size() == 3) {
        if (r.empty()) return Circle2f{};
        if (r.size() == 1) return circle_from_1_point(r[0]);
        if (r.size() == 2) return circle_from_2_points(r[0], r[1]);
        return circle_from_3_points(r[0], r[1], r[2]);
    }

    const Point2f p = pts[n - 1];
    Circle2f c = welzl_internal(pts, n - 1, r);

    if (point_in_circle(c, p)) {
        return c;
    }

    r.push_back(p);
    return welzl_internal(pts, n - 1, r);
}

} // namespace

Circle2f MinimumEnclosingCircle::fit(const Point2f* points, size_t count) {
    if (!points || count == 0) return Circle2f{};
    if (count == 1) return circle_from_1_point(points[0]);
    if (count == 2) return circle_from_2_points(points[0], points[1]);

    std::vector<Point2f> pts(points, points + count);

    // Deterministic pseudo-random shuffle for expected O(N) performance
    uint32_t seed = 0x1337BEEF;
    for (size_t i = count - 1; i > 0; --i) {
        seed = seed * 1664525u + 1013904223u;
        const size_t j = seed % (i + 1);
        std::swap(pts[i], pts[j]);
    }

    return welzl_internal(pts, count, {});
}

// ============================================================================
// 4. ShapeSimilarity Implementation (Hu Invariants I1, I2, I3)
// ============================================================================

void ShapeSimilarity::compute_hu_moments(
    const Point2f* points,
    size_t count,
    float out_hu[7]
) {
    if (!out_hu) return;
    for (int32_t i = 0; i < 7; ++i) out_hu[i] = 0.0f;
    if (!points || count < 3) return;

    // Pass 1: Compute Area and Centroid
    double m00 = 0.0, m10 = 0.0, m01 = 0.0;
    for (size_t i = 0; i < count; ++i) {
        const size_t next = (i + 1) % count;
        const double x0 = points[i].x;
        const double y0 = points[i].y;
        const double x1 = points[next].x;
        const double y1 = points[next].y;

        const double cross = x0 * y1 - x1 * y0;
        m00 += cross;
        m10 += cross * (x0 + x1);
        m01 += cross * (y0 + y1);
    }

    m00 *= 0.5;
    if (std::abs(m00) < 1e-8) return;

    const double cx = m10 / (6.0 * m00);
    const double cy = m01 / (6.0 * m00);

    // Pass 2: Center points around centroid to eliminate catastrophic cancellation
    double mu20 = 0.0, mu02 = 0.0, mu11 = 0.0;
    double mu30 = 0.0, mu03 = 0.0, mu21 = 0.0, mu12 = 0.0;

    for (size_t i = 0; i < count; ++i) {
        const size_t next = (i + 1) % count;
        const double u0 = points[i].x - cx;
        const double v0 = points[i].y - cy;
        const double u1 = points[next].x - cx;
        const double v1 = points[next].y - cy;

        const double cross = u0 * v1 - u1 * v0;

        mu20 += cross * (u0 * u0 + u0 * u1 + u1 * u1);
        mu02 += cross * (v0 * v0 + v0 * v1 + v1 * v1);
        mu11 += cross * (2.0 * u0 * v0 + u0 * v1 + u1 * v0 + 2.0 * u1 * v1);

        mu30 += cross * (u0 * u0 * u0 + u0 * u0 * u1 + u0 * u1 * u1 + u1 * u1 * u1);
        mu03 += cross * (v0 * v0 * v0 + v0 * v0 * v1 + v0 * v1 * v1 + v1 * v1 * v1);
        mu21 += cross * (3.0 * u0 * u0 * v0 + 2.0 * u0 * u0 * v1 + 2.0 * u0 * u1 * v0 +
                         u0 * u1 * v1 + u1 * u1 * v0 + 2.0 * u1 * u1 * v1);
        mu12 += cross * (3.0 * u0 * v0 * v0 + 2.0 * u1 * v0 * v0 + 2.0 * u0 * v0 * v1 +
                         u1 * v0 * v1 + u0 * v1 * v1 + 2.0 * u1 * v1 * v1);
    }

    mu20 /= 12.0;
    mu02 /= 12.0;
    mu11 /= 24.0;
    mu30 /= 20.0;
    mu03 /= 20.0;
    mu21 /= 60.0;
    mu12 /= 60.0;

    // Normalized central moments eta_pq = mu_pq / |m00|^(1 + (p+q)/2)
    const double abs_m00 = std::abs(m00);
    const double inv_eta2 = 1.0 / (abs_m00 * abs_m00);
    const double inv_eta3 = 1.0 / std::pow(abs_m00, 2.5);

    const double e20 = mu20 * inv_eta2;
    const double e02 = mu02 * inv_eta2;
    const double e11 = mu11 * inv_eta2;

    const double e30 = mu30 * inv_eta3;
    const double e03 = mu03 * inv_eta3;
    const double e21 = mu21 * inv_eta3;
    const double e12 = mu12 * inv_eta3;


    // 7 Hu Invariants
    const double phi1 = e20 + e02;
    const double phi2 = (e20 - e02) * (e20 - e02) + 4.0 * e11 * e11;
    const double phi3 = (e30 - 3.0 * e12) * (e30 - 3.0 * e12) + (3.0 * e21 - e03) * (3.0 * e21 - e03);
    const double phi4 = (e30 + e12) * (e30 + e12) + (e21 + e03) * (e21 + e03);
    const double phi5 = (e30 - 3.0 * e12) * (e30 + e12) * ((e30 + e12) * (e30 + e12) - 3.0 * (e21 + e03) * (e21 + e03)) +
                        (3.0 * e21 - e03) * (e21 + e03) * (3.0 * (e30 + e12) * (e30 + e12) - (e21 + e03) * (e21 + e03));
    const double phi6 = (e20 - e02) * ((e30 + e12) * (e30 + e12) - (e21 + e03) * (e21 + e03)) +
                        4.0 * e11 * (e30 + e12) * (e21 + e03);
    const double phi7 = (3.0 * e21 - e03) * (e30 + e12) * ((e30 + e12) * (e30 + e12) - 3.0 * (e21 + e03) * (e21 + e03)) -
                        (e30 - 3.0 * e12) * (e21 + e03) * (3.0 * (e30 + e12) * (e30 + e12) - (e21 + e03) * (e21 + e03));

    out_hu[0] = static_cast<float>(phi1);
    out_hu[1] = static_cast<float>(phi2);
    out_hu[2] = static_cast<float>(phi3);
    out_hu[3] = static_cast<float>(phi4);
    out_hu[4] = static_cast<float>(phi5);
    out_hu[5] = static_cast<float>(phi6);
    out_hu[6] = static_cast<float>(phi7);
}

float ShapeSimilarity::compare(
    const float hu_a[7],
    const float hu_b[7],
    MatchMethod method
) {
    if (!hu_a || !hu_b) return 0.0f;

    double ma[7];
    double mb[7];
    for (int32_t i = 0; i < 7; ++i) {
        const double va = hu_a[i];
        const double vb = hu_b[i];

        // Guard against machine noise explosion on zero-moment invariants
        if (std::abs(va) < 1e-7 && std::abs(vb) < 1e-7) {
            ma[i] = 0.0;
            mb[i] = 0.0;
            continue;
        }

        const double sgn_a = (va >= 0.0) ? 1.0 : -1.0;
        const double sgn_b = (vb >= 0.0) ? 1.0 : -1.0;
        ma[i] = sgn_a * std::log10(std::max(1e-12, std::abs(va)));
        mb[i] = sgn_b * std::log10(std::max(1e-12, std::abs(vb)));
    }

    double result = 0.0;
    if (method == MatchMethod::I1) {
        for (int32_t i = 0; i < 7; ++i) {
            if (std::abs(ma[i]) < 1e-6 && std::abs(mb[i]) < 1e-6) continue;
            const double inv_a = (std::abs(ma[i]) > 1e-6) ? (1.0 / ma[i]) : 0.0;
            const double inv_b = (std::abs(mb[i]) > 1e-6) ? (1.0 / mb[i]) : 0.0;
            result += std::abs(inv_a - inv_b);
        }
    } else if (method == MatchMethod::I2) {
        for (int32_t i = 0; i < 7; ++i) {
            result += std::abs(ma[i] - mb[i]);
        }
    } else {
        // I3: Maximum relative difference
        for (int32_t i = 0; i < 7; ++i) {
            if (std::abs(ma[i]) < 1e-6 && std::abs(mb[i]) < 1e-6) continue;
            const double diff = std::abs(ma[i] - mb[i]);
            const double denom = std::max(1e-6, std::abs(ma[i]));
            result = std::max(result, diff / denom);
        }
    }

    return static_cast<float>(result);
}

float ShapeSimilarity::compare(
    const std::vector<Point2f>& contour_a,
    const std::vector<Point2f>& contour_b,
    MatchMethod method
) {
    float hu_a[7]{0.0f};
    float hu_b[7]{0.0f};
    compute_hu_moments(contour_a.data(), contour_a.size(), hu_a);
    compute_hu_moments(contour_b.data(), contour_b.size(), hu_b);
    return compare(hu_a, hu_b, method);
}

// ============================================================================
// 5. GeometricModelFitter Implementation (FitLine IRLS & Direct Least Squares Ellipse)
// ============================================================================

namespace {

void solve_weighted_pca_line(
    const Point2f* points,
    const std::vector<double>& weights,
    size_t count,
    double& out_cx, double& out_cy, double& out_vx, double& out_vy
) {
    double w_sum = 0.0;
    double mx = 0.0, my = 0.0;
    for (size_t i = 0; i < count; ++i) {
        const double w = weights.empty() ? 1.0 : weights[i];
        w_sum += w;
        mx += w * points[i].x;
        my += w * points[i].y;
    }

    if (w_sum < 1e-9) {
        out_cx = 0; out_cy = 0; out_vx = 1; out_vy = 0;
        return;
    }
    mx /= w_sum;
    my /= w_sum;

    double cxx = 0.0, cyy = 0.0, cxy = 0.0;
    for (size_t i = 0; i < count; ++i) {
        const double w = weights.empty() ? 1.0 : weights[i];
        const double dx = points[i].x - mx;
        const double dy = points[i].y - my;
        cxx += w * dx * dx;
        cyy += w * dy * dy;
        cxy += w * dx * dy;
    }

    const double trace = cxx + cyy;
    const double diff = cxx - cyy;
    const double disc = std::sqrt(diff * diff + 4.0 * cxy * cxy);
    const double lambda_max = 0.5 * (trace + disc);

    double vx = 1.0, vy = 0.0;
    if (std::abs(cxy) > 1e-9) {
        vx = cxy;
        vy = lambda_max - cxx;
    } else {
        if (cxx >= cyy) { vx = 1.0; vy = 0.0; }
        else { vx = 0.0; vy = 1.0; }
    }

    const double len = std::sqrt(vx * vx + vy * vy);
    if (len > 1e-9) {
        vx /= len;
        vy /= len;
    }

    out_cx = mx;
    out_cy = my;
    out_vx = vx;
    out_vy = vy;
}

} // namespace

Line2f GeometricModelFitter::fit_line(
    const Point2f* points,
    size_t count,
    LineDistType dist_type,
    float param
) {
    if (!points || count < 2) {
        return Line2f{Point2f{0.0f, 0.0f}, Point2f{1.0f, 0.0f}};
    }

    if (dist_type == LineDistType::L2) {
        double cx = 0.0, cy = 0.0, vx = 1.0, vy = 0.0;
        solve_weighted_pca_line(points, {}, count, cx, cy, vx, vy);
        return Line2f{Point2f{static_cast<float>(cx), static_cast<float>(cy)},
                      Point2f{static_cast<float>(vx), static_cast<float>(vy)}};
    }

    // Robust Multi-Candidate Initialization to prevent PCA skew on extreme outlier leverage
    double best_med_r = std::numeric_limits<double>::infinity();
    double init_cx = points[0].x, init_cy = points[0].y;
    double init_vx = 1.0, init_vy = 0.0;

    const size_t num_trials = std::min(count * (count - 1) / 2, size_t{60});
    uint32_t lcg = 0xDEADBEEF;

    for (size_t t = 0; t < num_trials; ++t) {
        lcg = lcg * 1664525u + 1013904223u;
        const size_t i1 = lcg % count;
        lcg = lcg * 1664525u + 1013904223u;
        const size_t i2 = lcg % count;
        if (i1 == i2) continue;

        const double dx = points[i2].x - points[i1].x;
        const double dy = points[i2].y - points[i1].y;
        const double len = std::sqrt(dx * dx + dy * dy);
        if (len < 1e-6) continue;

        const double cand_vx = dx / len;
        const double cand_vy = dy / len;
        const double cand_nx = -cand_vy;
        const double cand_ny = cand_vx;

        std::vector<double> r_list(count);
        for (size_t j = 0; j < count; ++j) {
            r_list[j] = std::abs((points[j].x - points[i1].x) * cand_nx + (points[j].y - points[i1].y) * cand_ny);
        }
        std::nth_element(r_list.begin(), r_list.begin() + count / 2, r_list.end());
        const double med = r_list[count / 2];

        if (med < best_med_r) {
            best_med_r = med;
            init_cx = (points[i1].x + points[i2].x) * 0.5;
            init_cy = (points[i1].y + points[i2].y) * 0.5;
            init_vx = cand_vx;
            init_vy = cand_vy;
        }
    }

    double cx = init_cx, cy = init_cy, vx = init_vx, vy = init_vy;

    // IRLS M-Estimator iterations with redescending outlier suppression
    std::vector<double> weights(count, 1.0);
    std::vector<double> residuals(count, 0.0);

    for (int32_t iter = 0; iter < 20; ++iter) {
        const double nx = -vy;
        const double ny = vx;

        for (size_t i = 0; i < count; ++i) {
            residuals[i] = std::abs((points[i].x - cx) * nx + (points[i].y - cy) * ny);
        }

        std::vector<double> sorted_r = residuals;
        std::nth_element(sorted_r.begin(), sorted_r.begin() + count / 2, sorted_r.end());
        const double med_r = sorted_r[count / 2];
        const double sigma = std::max(1e-4, 1.4826 * med_r);
        const double delta = std::max(1e-4, static_cast<double>(param) * sigma);
        const double cutoff = 3.5 * delta;

        for (size_t i = 0; i < count; ++i) {
            const double r = residuals[i];
            if (r > cutoff) {
                weights[i] = 0.0;
                continue;
            }
            double w = 1.0;
            if (dist_type == LineDistType::L1) {
                w = 1.0 / std::max(1e-4, r);
            } else if (dist_type == LineDistType::HUBER) {
                w = (r <= delta) ? 1.0 : (delta / r);
            } else if (dist_type == LineDistType::WELSCH) {
                const double r_ratio = r / delta;
                w = std::exp(-r_ratio * r_ratio);
            }
            weights[i] = w;
        }

        solve_weighted_pca_line(points, weights, count, cx, cy, vx, vy);
    }

    return Line2f{Point2f{static_cast<float>(cx), static_cast<float>(cy)},
                  Point2f{static_cast<float>(vx), static_cast<float>(vy)}};
}


RotatedRect2f GeometricModelFitter::fit_ellipse(const Point2f* points, size_t count) {
    if (!points || count < 5) return RotatedRect2f{};

    // 1. Condition coordinates (centering and scaling)
    double mean_x = 0.0;
    double mean_y = 0.0;
    for (size_t i = 0; i < count; ++i) {
        mean_x += points[i].x;
        mean_y += points[i].y;
    }
    mean_x /= static_cast<double>(count);
    mean_y /= static_cast<double>(count);

    double max_dev = 1.0;
    for (size_t i = 0; i < count; ++i) {
        max_dev = std::max(max_dev, std::abs(points[i].x - mean_x));
        max_dev = std::max(max_dev, std::abs(points[i].y - mean_y));
    }
    const double inv_s = 1.0 / max_dev;

    // Design matrix D: [x'^2, x'y', y'^2, x', y', 1]
    // S = D^T D (6x6 scatter matrix)
    double S[6][6] = {{0.0}};

    for (size_t i = 0; i < count; ++i) {
        const double x = (points[i].x - mean_x) * inv_s;
        const double y = (points[i].y - mean_y) * inv_s;

        const double d[6] = {x * x, x * y, y * y, x, y, 1.0};
        for (int32_t r = 0; r < 6; ++r) {
            for (int32_t c = 0; c < 6; ++c) {
                S[r][c] += d[r] * d[c];
            }
        }
    }

    // Partition S:
    // S1 = S[0..2][0..2] (quadratic terms)
    // S2 = S[0..2][3..5] (cross terms)
    // S3 = S[3..5][3..5] (linear terms)
    double S1[3][3], S2[3][3], S3[3][3];
    for (int32_t r = 0; r < 3; ++r) {
        for (int32_t c = 0; c < 3; ++c) {
            S1[r][c] = S[r][c];
            S2[r][c] = S[r][c + 3];
            S3[r][c] = S[r + 3][c + 3];
        }
    }

    double inv_S3[3][3];
    if (!invert_3x3(S3, inv_S3)) {
        return RotatedRect2f{};
    }

    // T = inv_S3 * S2^T
    double T[3][3] = {{0.0}};
    for (int32_t r = 0; r < 3; ++r) {
        for (int32_t c = 0; c < 3; ++c) {
            for (int32_t k = 0; k < 3; ++k) {
                T[r][c] += inv_S3[r][k] * S2[c][k];
            }
        }
    }

    // M = S1 - S2 * T
    double M[3][3];
    for (int32_t r = 0; r < 3; ++r) {
        for (int32_t c = 0; c < 3; ++c) {
            double sum = 0.0;
            for (int32_t k = 0; k < 3; ++k) sum += S2[r][k] * T[k][c];
            M[r][c] = S1[r][c] - sum;
        }
    }

    // P = inv_C1 * M where inv_C1 = [0 0 0.5; 0 -1 0; 0.5 0 0]
    double P[3][3];
    for (int32_t c = 0; c < 3; ++c) {
        P[0][c] = 0.5 * M[2][c];
        P[1][c] = -M[1][c];
        P[2][c] = 0.5 * M[0][c];
    }

    // Characteristic polynomial: det(P - lambda * I) = 0
    const double tr = P[0][0] + P[1][1] + P[2][2];
    const double m2 = P[0][0] * P[1][1] - P[0][1] * P[1][0] +
                      P[1][1] * P[2][2] - P[1][2] * P[2][1] +
                      P[0][0] * P[2][2] - P[0][2] * P[2][0];
    const double det = P[0][0] * (P[1][1] * P[2][2] - P[1][2] * P[2][1]) -
                       P[0][1] * (P[1][0] * P[2][2] - P[1][2] * P[2][0]) +
                       P[0][2] * (P[1][0] * P[2][1] - P[1][1] * P[2][0]);

    // Newton-Raphson to solve for the unique positive eigenvalue
    double lambda = 1.0;
    for (int32_t step = 0; step < 50; ++step) {
        const double f = lambda * lambda * lambda - tr * lambda * lambda + m2 * lambda - det;
        const double df = 3.0 * lambda * lambda - 2.0 * tr * lambda + m2;
        if (std::abs(df) < 1e-12) break;
        const double next_l = lambda - f / df;
        if (std::abs(next_l - lambda) < 1e-9) {
            lambda = next_l;
            break;
        }
        lambda = next_l;
        if (lambda < 1e-6) lambda = 1e-4;
    }

    // Eigenvector a1 corresponding to lambda: (P - lambda * I) * a1 = 0
    const double r00 = P[0][0] - lambda, r01 = P[0][1],          r02 = P[0][2];
    const double r10 = P[1][0],          r11 = P[1][1] - lambda, r12 = P[1][2];

    double a1[3];
    a1[0] = r01 * r12 - r02 * r11;
    a1[1] = r02 * r10 - r00 * r12;
    a1[2] = r00 * r11 - r01 * r10;

    double norm_a1 = std::sqrt(a1[0] * a1[0] + a1[1] * a1[1] + a1[2] * a1[2]);
    if (norm_a1 < 1e-9) {
        const double r20 = P[2][0], r21 = P[2][1], r22 = P[2][2] - lambda;
        a1[0] = r11 * r22 - r12 * r21;
        a1[1] = r12 * r20 - r10 * r22;
        a1[2] = r10 * r21 - r11 * r20;
        norm_a1 = std::sqrt(a1[0] * a1[0] + a1[1] * a1[1] + a1[2] * a1[2]);
    }

    if (norm_a1 < 1e-12) return RotatedRect2f{};

    // Constraint normalization: a1^T * C1 * a1 = 4 * a1[0] * a1[2] - a1[1]^2 = 1 > 0
    const double cond_val = 4.0 * a1[0] * a1[2] - a1[1] * a1[1];
    if (cond_val <= 0.0) return RotatedRect2f{};

    const double scale_c = 1.0 / std::sqrt(cond_val);
    a1[0] *= scale_c;
    a1[1] *= scale_c;
    a1[2] *= scale_c;

    // a2 = - T * a1
    double a2[3] = {0.0};
    for (int32_t r = 0; r < 3; ++r) {
        for (int32_t c = 0; c < 3; ++c) {
            a2[r] -= T[r][c] * a1[c];
        }
    }

    // Transform back to original unconditioned coordinates
    const double s = max_dev;
    const double s_sq = s * s;
    const double A = a1[0] / s_sq;
    const double B = a1[1] / s_sq;
    const double C = a1[2] / s_sq;
    const double D = a2[0] / s - (2.0 * a1[0] * mean_x + a1[1] * mean_y) / s_sq;
    const double E = a2[1] / s - (2.0 * a1[2] * mean_y + a1[1] * mean_x) / s_sq;
    const double F = a2[2] - (a2[0] * mean_x + a2[1] * mean_y) / s +
                     (a1[0] * mean_x * mean_x + a1[2] * mean_y * mean_y + a1[1] * mean_x * mean_y) / s_sq;

    const double denom = B * B - 4.0 * A * C;
    if (denom >= 0.0) return RotatedRect2f{};

    const double cx = (2.0 * C * D - B * E) / denom;
    const double cy = (2.0 * A * E - B * D) / denom;

    const double num = 2.0 * (A * cx * cx + C * cy * cy + B * cx * cy - F);
    const double root = std::sqrt(std::max(0.0, (A - C) * (A - C) + B * B));
    const double term1 = A + C - root;
    const double term2 = A + C + root;

    if (term1 <= 0.0 || term2 <= 0.0 || num <= 0.0) return RotatedRect2f{};

    const double semi_a = std::sqrt(num / term1);
    const double semi_b = std::sqrt(num / term2);

    const double angle = 0.5 * std::atan2(B, A - C) * 180.0 / std::numbers::pi;

    return RotatedRect2f{
        Point2f{static_cast<float>(cx), static_cast<float>(cy)},
        static_cast<float>(2.0 * semi_b),
        static_cast<float>(2.0 * semi_a),
        static_cast<float>(angle)
    };
}

} // namespace stv::cv
