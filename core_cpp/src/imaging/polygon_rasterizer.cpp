// core_cpp/src/imaging/polygon_rasterizer.cpp
#include "stv/imaging/polygon_rasterizer.hpp"
#include <cmath>
#include <cstring>
#include <algorithm>
#include <vector>

namespace stv::imaging::geom {

void rasterize_polygon_scanline(
    const Point2f* __restrict poly,
    int32_t num_vertices,
    uint8_t* __restrict mask_out,
    int32_t mask_w,
    int32_t mask_h,
    uint8_t fill_value
) noexcept {
    if (!poly || num_vertices < 3 || !mask_out || mask_w <= 0 || mask_h <= 0) return;

    // Poligonun dikey sınırlayıcı kutusunu (ymin, ymax) bul (Sadece ilgili satırları taramak için)
    float ymin_f = poly[0].y;
    float ymax_f = poly[0].y;
    for (int32_t i = 1; i < num_vertices; ++i) {
        ymin_f = std::min(ymin_f, poly[i].y);
        ymax_f = std::max(ymax_f, poly[i].y);
    }

    const int32_t y_start = std::clamp(static_cast<int32_t>(std::floor(ymin_f)), 0, mask_h - 1);
    const int32_t y_end   = std::clamp(static_cast<int32_t>(std::ceil(ymax_f)),  0, mask_h - 1);

    // Stack-Allocated Hybrid Node Buffer (Zero heap allocation for vertices <= 64)
    constexpr size_t kStackCap = 64;
    float stack_node_x[kStackCap];
    std::vector<float> heap_node_x;
    if (static_cast<size_t>(num_vertices) > kStackCap) {
        heap_node_x.reserve(num_vertices);
    }

    for (int32_t y = y_start; y <= y_end; ++y) {
        const float scan_y = static_cast<float>(y) + 0.5f;
        size_t node_count = 0;
        heap_node_x.clear();

        int32_t j = num_vertices - 1;
        for (int32_t i = 0; i < num_vertices; j = i++) {
            const float yi = poly[i].y;
            const float yj = poly[j].y;
            if ((yi < scan_y && yj >= scan_y) || (yj < scan_y && yi >= scan_y)) {
                const float xi = poly[i].x;
                const float xj = poly[j].x;
                const float intersect_x = xi + (scan_y - yi) / (yj - yi) * (xj - xi);

                if (node_count < kStackCap) {
                    stack_node_x[node_count++] = intersect_x;
                } else {
                    if (heap_node_x.empty() && node_count == kStackCap) {
                        heap_node_x.assign(stack_node_x, stack_node_x + kStackCap);
                    }
                    heap_node_x.push_back(intersect_x);
                    node_count++;
                }
            }
        }

        float* nodes = (node_count <= kStackCap) ? stack_node_x : heap_node_x.data();
        std::sort(nodes, nodes + node_count);

        uint8_t* row_ptr = mask_out + static_cast<int64_t>(y) * mask_w;
        for (size_t k = 0; k + 1 < node_count; k += 2) {
            int32_t x_left  = std::clamp(static_cast<int32_t>(std::ceil(nodes[k] - 0.5f)), 0, mask_w);
            int32_t x_right = std::clamp(static_cast<int32_t>(std::floor(nodes[k + 1] - 0.5f)), -1, mask_w - 1);
            if (x_right >= x_left) {
                std::memset(row_ptr + x_left, fill_value, static_cast<size_t>(x_right - x_left + 1));
            }
        }
    }
}

void rasterize_multiple_polygons(
    const std::vector<std::vector<Point2f>>& polygons,
    uint8_t* __restrict mask_out,
    int32_t mask_w,
    int32_t mask_h,
    uint8_t fill_value
) noexcept {
    if (!mask_out || mask_w <= 0 || mask_h <= 0) return;
    for (const auto& poly : polygons) {
        if (poly.size() >= 3) {
            rasterize_polygon_scanline(poly.data(), static_cast<int32_t>(poly.size()), mask_out, mask_w, mask_h, fill_value);
        }
    }
}

} // namespace stv::imaging::geom
