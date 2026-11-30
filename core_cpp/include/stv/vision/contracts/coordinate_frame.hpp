#pragma once

#include <cstdint>
#include <cmath>
#include <array>
#include <vector>
#include <string_view>
#include <algorithm>
#include "stv/vision/contracts/status.hpp"

namespace stv::vision {

enum class CoordinateFrameType : uint8_t {
    SensorFrame = 0,
    UndistortedFrame,
    OriginalImageFrame,
    NetworkInputFrame,
    FeatureMapFrame,
    ROIFrame,
    WorldFrame,
    MapFrame,
    BodyFrame,
    CameraOpticalFrame,
    ObjectFrame,
    ImuFrame,
    NavigationFrame
};

[[nodiscard]] constexpr std::string_view frame_name(CoordinateFrameType f) noexcept {
    switch (f) {
        case CoordinateFrameType::SensorFrame:        return "SensorFrame";
        case CoordinateFrameType::UndistortedFrame:   return "UndistortedFrame";
        case CoordinateFrameType::OriginalImageFrame: return "OriginalImageFrame";
        case CoordinateFrameType::NetworkInputFrame:  return "NetworkInputFrame";
        case CoordinateFrameType::FeatureMapFrame:   return "FeatureMapFrame";
        case CoordinateFrameType::ROIFrame:           return "ROIFrame";
        case CoordinateFrameType::WorldFrame:         return "WorldFrame";
        case CoordinateFrameType::MapFrame:           return "MapFrame";
        case CoordinateFrameType::BodyFrame:          return "BodyFrame";
        case CoordinateFrameType::CameraOpticalFrame: return "CameraOpticalFrame";
        case CoordinateFrameType::ObjectFrame:        return "ObjectFrame";
        case CoordinateFrameType::ImuFrame:           return "ImuFrame";
        case CoordinateFrameType::NavigationFrame:    return "NavigationFrame";
        default:                                      return "UnknownFrame";
    }
}

template <typename T = float>
struct Point2D {
    T x{0};
    T y{0};

    constexpr Point2D() noexcept = default;
    constexpr Point2D(T px, T py) noexcept : x(px), y(py) {}

    [[nodiscard]] constexpr Point2D operator+(const Point2D& o) const noexcept {
        return Point2D{x + o.x, y + o.y};
    }
    [[nodiscard]] constexpr Point2D operator-(const Point2D& o) const noexcept {
        return Point2D{x - o.x, y - o.y};
    }
    [[nodiscard]] constexpr Point2D operator*(T s) const noexcept {
        return Point2D{x * s, y * s};
    }

    [[nodiscard]] double distance_to(const Point2D& o) const noexcept {
        double dx = static_cast<double>(x) - o.x;
        double dy = static_cast<double>(y) - o.y;
        return std::sqrt(dx * dx + dy * dy);
    }
};

template <typename T = float>
struct BoundingBox {
    T x1{0};
    T y1{0};
    T x2{0};
    T y2{0};

    constexpr BoundingBox() noexcept = default;
    constexpr BoundingBox(T px1, T py1, T px2, T py2) noexcept
        : x1(px1), y1(py1), x2(px2), y2(py2) {}

    [[nodiscard]] constexpr T width() const noexcept {
        return x2 > x1 ? x2 - x1 : static_cast<T>(0);
    }
    [[nodiscard]] constexpr T height() const noexcept {
        return y2 > y1 ? y2 - y1 : static_cast<T>(0);
    }
    [[nodiscard]] constexpr T area() const noexcept {
        return width() * height();
    }
    [[nodiscard]] constexpr Point2D<T> center() const noexcept {
        return Point2D<T>{(x1 + x2) / static_cast<T>(2), (y1 + y2) / static_cast<T>(2)};
    }
    [[nodiscard]] constexpr bool is_valid() const noexcept {
        return x2 > x1 && y2 > y1;
    }

    [[nodiscard]] BoundingBox clip(T min_x, T min_y, T max_x, T max_y) const noexcept {
        return BoundingBox{
            std::clamp(x1, min_x, max_x),
            std::clamp(y1, min_y, max_y),
            std::clamp(x2, min_x, max_x),
            std::clamp(y2, min_y, max_y)
        };
    }
};

template <typename T = float>
struct RotatedBox {
    T cx{0};
    T cy{0};
    T width{0};
    T height{0};
    T angle_deg{0};

    constexpr RotatedBox() noexcept = default;
    constexpr RotatedBox(T c_x, T c_y, T w, T h, T deg) noexcept
        : cx(c_x), cy(c_y), width(w), height(h), angle_deg(deg) {}

    [[nodiscard]] std::array<Point2D<T>, 4> get_vertices() const noexcept {
        double rad = static_cast<double>(angle_deg) * (3.14159265358979323846 / 180.0);
        double cos_a = std::cos(rad);
        double sin_a = std::sin(rad);
        double hw = static_cast<double>(width) * 0.5;
        double hh = static_cast<double>(height) * 0.5;

        // Local corners around (0,0): (-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)
        std::array<std::pair<double, double>, 4> local_corners = {{
            {-hw, -hh}, {hw, -hh}, {hw, hh}, {-hw, hh}
        }};

        std::array<Point2D<T>, 4> pts;
        for (size_t i = 0; i < 4; ++i) {
            double lx = local_corners[i].first;
            double ly = local_corners[i].second;
            double gx = cx + (lx * cos_a - ly * sin_a);
            double gy = cy + (lx * sin_a + ly * cos_a);
            pts[i] = Point2D<T>{static_cast<T>(gx), static_cast<T>(gy)};
        }
        return pts;
    }
};

/**
 * 3x3 Homogeneous transformation matrix with explicit source and destination coordinate frames.
 */
template <typename T = float>
struct Transform2D {
    CoordinateFrameType from_frame{CoordinateFrameType::OriginalImageFrame};
    CoordinateFrameType to_frame{CoordinateFrameType::NetworkInputFrame};
    T m[3][3]{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};

    constexpr Transform2D() noexcept = default;

    constexpr Transform2D(CoordinateFrameType from, CoordinateFrameType to) noexcept
        : from_frame(from), to_frame(to) {}

    static constexpr Transform2D identity(CoordinateFrameType from, CoordinateFrameType to) noexcept {
        Transform2D t(from, to);
        t.m[0][0] = 1; t.m[0][1] = 0; t.m[0][2] = 0;
        t.m[1][0] = 0; t.m[1][1] = 1; t.m[1][2] = 0;
        t.m[2][0] = 0; t.m[2][1] = 0; t.m[2][2] = 1;
        return t;
    }

    static constexpr Transform2D translation(T tx, T ty, CoordinateFrameType from, CoordinateFrameType to) noexcept {
        Transform2D t(from, to);
        t.m[0][0] = 1; t.m[0][1] = 0; t.m[0][2] = tx;
        t.m[1][0] = 0; t.m[1][1] = 1; t.m[1][2] = ty;
        t.m[2][0] = 0; t.m[2][1] = 0; t.m[2][2] = 1;
        return t;
    }

    static constexpr Transform2D scaling(T sx, T sy, CoordinateFrameType from, CoordinateFrameType to) noexcept {
        Transform2D t(from, to);
        t.m[0][0] = sx; t.m[0][1] = 0;  t.m[0][2] = 0;
        t.m[1][0] = 0;  t.m[1][1] = sy; t.m[1][2] = 0;
        t.m[2][0] = 0;  t.m[2][1] = 0;  t.m[2][2] = 1;
        return t;
    }

    [[nodiscard]] Point2D<T> apply(const Point2D<T>& pt) const noexcept {
        T x = m[0][0] * pt.x + m[0][1] * pt.y + m[0][2];
        T y = m[1][0] * pt.x + m[1][1] * pt.y + m[1][2];
        T w = m[2][0] * pt.x + m[2][1] * pt.y + m[2][2];
        if (std::abs(w - static_cast<T>(1)) > static_cast<T>(1e-6) && std::abs(w) > static_cast<T>(1e-9)) {
            x /= w;
            y /= w;
        }
        return Point2D<T>{x, y};
    }

    [[nodiscard]] Transform2D operator*(const Transform2D& other) const noexcept {
        Transform2D res(other.from_frame, this->to_frame);
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                res.m[r][c] = m[r][0] * other.m[0][c] +
                              m[r][1] * other.m[1][c] +
                              m[r][2] * other.m[2][c];
            }
        }
        return res;
    }

    [[nodiscard]] T determinant() const noexcept {
        return m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
               m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
               m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    }

    [[nodiscard]] Status inverse(Transform2D& out) const noexcept {
        T det = determinant();
        if (std::abs(det) < static_cast<T>(1e-7)) {
            return Status::NumericFailure("Transform2D determinant is zero; matrix is singular");
        }
        T inv_det = static_cast<T>(1) / det;

        out.from_frame = this->to_frame;
        out.to_frame = this->from_frame;

        out.m[0][0] = (m[1][1] * m[2][2] - m[1][2] * m[2][1]) * inv_det;
        out.m[0][1] = (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * inv_det;
        out.m[0][2] = (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * inv_det;

        out.m[1][0] = (m[1][2] * m[2][0] - m[1][0] * m[2][2]) * inv_det;
        out.m[1][1] = (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * inv_det;
        out.m[1][2] = (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * inv_det;

        out.m[2][0] = (m[1][0] * m[2][1] - m[1][1] * m[2][0]) * inv_det;
        out.m[2][1] = (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * inv_det;
        out.m[2][2] = (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * inv_det;

        return Status::Ok();
    }
};

template <typename T = float>
struct Keypoint2D {
    T x{0};
    T y{0};
    float visibility{1.0f}; // 0: invisible/not labeled, 1: occluded, 2: visible
    float score{1.0f};

    constexpr Keypoint2D() noexcept = default;
    constexpr Keypoint2D(T px, T py, float vis = 1.0f, float sc = 1.0f) noexcept
        : x(px), y(py), visibility(vis), score(sc) {}

    [[nodiscard]] constexpr Point2D<T> as_point() const noexcept {
        return Point2D<T>{x, y};
    }
};

template <typename T = float>
struct Polygon2D {
    std::vector<Point2D<T>> vertices;

    constexpr Polygon2D() noexcept = default;
    explicit Polygon2D(std::vector<Point2D<T>> pts) noexcept : vertices(std::move(pts)) {}

    [[nodiscard]] size_t size() const noexcept { return vertices.size(); }
    [[nodiscard]] bool empty() const noexcept { return vertices.empty(); }

    [[nodiscard]] double signed_area() const noexcept {
        if (vertices.size() < 3) return 0.0;
        double area = 0.0;
        size_t n = vertices.size();
        for (size_t i = 0; i < n; ++i) {
            size_t j = (i + 1) % n;
            area += static_cast<double>(vertices[i].x) * vertices[j].y;
            area -= static_cast<double>(vertices[j].x) * vertices[i].y;
        }
        return 0.5 * area;
    }

    [[nodiscard]] double area() const noexcept {
        return std::abs(signed_area());
    }
};

template <typename T = float>
class TransformTrace {
public:
    std::vector<Transform2D<T>> steps;

    void add_step(const Transform2D<T>& step) {
        steps.push_back(step);
    }

    [[nodiscard]] Point2D<T> apply_forward(Point2D<T> pt) const noexcept {
        for (const auto& step : steps) {
            pt = step.apply(pt);
        }
        return pt;
    }

    [[nodiscard]] Status apply_inverse(Point2D<T>& pt) const noexcept {
        for (auto it = steps.rbegin(); it != steps.rend(); ++it) {
            Transform2D<T> inv;
            auto st = it->inverse(inv);
            if (!st.ok()) return st;
            pt = inv.apply(pt);
        }
        return Status::Ok();
    }
};

} // namespace stv::vision
