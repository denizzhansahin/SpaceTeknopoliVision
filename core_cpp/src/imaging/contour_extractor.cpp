// core_cpp/src/imaging/contour_extractor.cpp
#include "stv/imaging/contour_extractor.hpp"
#include <cmath>
#include <algorithm>
#include <utility>
#include <map>
#include <list>

namespace stv::imaging::geom {

struct Segment {
    Point2f p1;
    Point2f p2;
};

std::vector<std::vector<Point2f>> extract_subpixel_contours_marching_squares(
    const float* prob_map,
    int32_t map_w,
    int32_t map_h,
    float threshold
) {
    std::vector<std::vector<Point2f>> contours;
    if (!prob_map || map_w < 2 || map_h < 2) return contours;

    std::vector<Segment> segments;
    segments.reserve(static_cast<size_t>(map_w + map_h) * 2);
    constexpr float eps = 1e-6f;

    auto interp = [threshold](float val_a, float val_b) -> float {
        float diff = val_b - val_a;
        if (std::abs(diff) < eps) return 0.5f;
        return std::clamp((threshold - val_a) / diff, 0.0f, 1.0f);
    };

    for (int32_t y = 0; y < map_h - 1; ++y) {
        for (int32_t x = 0; x < map_w - 1; ++x) {
            float p00 = prob_map[y * map_w + x];             // Sol üst
            float p10 = prob_map[y * map_w + (x + 1)];       // Sağ üst
            float p11 = prob_map[(y + 1) * map_w + (x + 1)]; // Sağ alt
            float p01 = prob_map[(y + 1) * map_w + x];       // Sol alt

            int c_mask = (p00 >= threshold ? 1 : 0) |
                         (p10 >= threshold ? 2 : 0) |
                         (p11 >= threshold ? 4 : 0) |
                         (p01 >= threshold ? 8 : 0);

            if (c_mask == 0 || c_mask == 15) continue;

            auto top_pt = [&]() -> Point2f {
                float t = interp(p00, p10);
                return {static_cast<float>(x) + 0.5f + t, static_cast<float>(y) + 0.5f};
            };
            auto right_pt = [&]() -> Point2f {
                float t = interp(p10, p11);
                return {static_cast<float>(x) + 1.5f, static_cast<float>(y) + 0.5f + t};
            };
            auto bottom_pt = [&]() -> Point2f {
                float t = interp(p01, p11);
                return {static_cast<float>(x) + 0.5f + t, static_cast<float>(y) + 1.5f};
            };
            auto left_pt = [&]() -> Point2f {
                float t = interp(p00, p01);
                return {static_cast<float>(x) + 0.5f, static_cast<float>(y) + 0.5f + t};
            };

            switch (c_mask) {
                case 1:  // 0001 (Sol üst)
                    segments.push_back({left_pt(), top_pt()});
                    break;
                case 2:  // 0010 (Sağ üst)
                    segments.push_back({top_pt(), right_pt()});
                    break;
                case 3:  // 0011 (Üst ikili)
                    segments.push_back({left_pt(), right_pt()});
                    break;
                case 4:  // 0100 (Sağ alt)
                    segments.push_back({right_pt(), bottom_pt()});
                    break;
                case 5: { // 0101 (Çapraz eyer durumu)
                    float center_val = 0.25f * (p00 + p10 + p11 + p01);
                    if (center_val >= threshold) {
                        segments.push_back({left_pt(), top_pt()});
                        segments.push_back({right_pt(), bottom_pt()});
                    } else {
                        segments.push_back({left_pt(), bottom_pt()});
                        segments.push_back({right_pt(), top_pt()});
                    }
                    break;
                }
                case 6:  // 0110 (Sağ ikili)
                    segments.push_back({top_pt(), bottom_pt()});
                    break;
                case 7:  // 0111 (Sol alt hariç)
                    segments.push_back({left_pt(), bottom_pt()});
                    break;
                case 8:  // 1000 (Sol alt)
                    segments.push_back({bottom_pt(), left_pt()});
                    break;
                case 9:  // 1001 (Sol ikili)
                    segments.push_back({bottom_pt(), top_pt()});
                    break;
                case 10: { // 1010 (Çapraz eyer durumu)
                    float center_val = 0.25f * (p00 + p10 + p11 + p01);
                    if (center_val >= threshold) {
                        segments.push_back({top_pt(), right_pt()});
                        segments.push_back({bottom_pt(), left_pt()});
                    } else {
                        segments.push_back({top_pt(), left_pt()});
                        segments.push_back({bottom_pt(), right_pt()});
                    }
                    break;
                }
                case 11: // 1011 (Sağ alt hariç)
                    segments.push_back({bottom_pt(), right_pt()});
                    break;
                case 12: // 1100 (Alt ikili)
                    segments.push_back({right_pt(), left_pt()});
                    break;
                case 13: // 1101 (Sağ üst hariç)
                    segments.push_back({right_pt(), top_pt()});
                    break;
                case 14: // 1110 (Sol üst hariç)
                    segments.push_back({top_pt(), left_pt()});
                    break;
            }
        }
    }

    if (segments.empty()) return contours;

    // Doğru parçalarını kapalı zincirlere bağla
    std::vector<bool> used(segments.size(), false);
    constexpr float match_dist_sq = 0.04f; // 0.2 piksel tolerans

    for (size_t i = 0; i < segments.size(); ++i) {
        if (used[i]) continue;

        std::vector<Point2f> poly;
        poly.push_back(segments[i].p1);
        poly.push_back(segments[i].p2);
        used[i] = true;

        bool extended = true;
        while (extended) {
            extended = false;
            Point2f cur_end = poly.back();

            for (size_t j = 0; j < segments.size(); ++j) {
                if (used[j]) continue;

                float d1_sq = (segments[j].p1.x - cur_end.x) * (segments[j].p1.x - cur_end.x) +
                              (segments[j].p1.y - cur_end.y) * (segments[j].p1.y - cur_end.y);
                if (d1_sq < match_dist_sq) {
                    poly.push_back(segments[j].p2);
                    used[j] = true;
                    extended = true;
                    break;
                }

                float d2_sq = (segments[j].p2.x - cur_end.x) * (segments[j].p2.x - cur_end.x) +
                              (segments[j].p2.y - cur_end.y) * (segments[j].p2.y - cur_end.y);
                if (d2_sq < match_dist_sq) {
                    poly.push_back(segments[j].p1);
                    used[j] = true;
                    extended = true;
                    break;
                }
            }

            // Kapalı poligon kontrolü
            if (poly.size() >= 3) {
                float close_dist_sq = (poly.back().x - poly.front().x) * (poly.back().x - poly.front().x) +
                                     (poly.back().y - poly.front().y) * (poly.back().y - poly.front().y);
                if (close_dist_sq < match_dist_sq) {
                    break;
                }
            }
        }

        if (poly.size() >= 3) {
            contours.push_back(std::move(poly));
        }
    }

    return contours;
}

std::vector<Point2f> simplify_polygon_rdp(
    const std::vector<Point2f>& points,
    float epsilon
) {
    const size_t n = points.size();
    if (n < 4) return points;

    const float eps_sq = epsilon * epsilon;
    std::vector<uint8_t> keep(n, 0);
    keep.front() = 1;
    keep.back()  = 1;

    std::vector<std::pair<size_t, size_t>> stack;
    stack.reserve(64);
    stack.emplace_back(0, n - 1);

    while (!stack.empty()) {
        auto [start_idx, end_idx] = stack.back();
        stack.pop_back();

        if (end_idx <= start_idx + 1) continue;

        const Point2f& a = points[start_idx];
        const Point2f& b = points[end_idx];
        const float dx = b.x - a.x;
        const float dy = b.y - a.y;
        const float len_sq = dx * dx + dy * dy;
        const float c_ab = b.x * a.y - b.y * a.x;

        float max_dist_num_sq = -1.0f;
        size_t farthest_idx = start_idx;

        if (len_sq < 1e-8f) {
            for (size_t i = start_idx + 1; i < end_idx; ++i) {
                const float px = points[i].x - a.x;
                const float py = points[i].y - a.y;
                const float d_sq = px * px + py * py;
                if (d_sq > max_dist_num_sq) {
                    max_dist_num_sq = d_sq;
                    farthest_idx = i;
                }
            }
            if (max_dist_num_sq > eps_sq) {
                keep[farthest_idx] = 1;
                stack.emplace_back(start_idx, farthest_idx);
                stack.emplace_back(farthest_idx, end_idx);
            }
        } else {
            const float threshold_scaled = eps_sq * len_sq;
            for (size_t i = start_idx + 1; i < end_idx; ++i) {
                const float cross = dy * points[i].x - dx * points[i].y + c_ab;
                const float num_sq = cross * cross;
                if (num_sq > max_dist_num_sq) {
                    max_dist_num_sq = num_sq;
                    farthest_idx = i;
                }
            }
            if (max_dist_num_sq > threshold_scaled) {
                keep[farthest_idx] = 1;
                stack.emplace_back(start_idx, farthest_idx);
                stack.emplace_back(farthest_idx, end_idx);
            }
        }
    }

    std::vector<Point2f> simplified;
    simplified.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        if (keep[i]) simplified.push_back(points[i]);
    }
    return simplified;
}

float compute_polygon_area(const std::vector<Point2f>& poly) noexcept {
    const size_t n = poly.size();
    if (n < 3) return 0.0f;
    float area_sum = 0.0f;
    size_t j = n - 1;
    for (size_t i = 0; i < n; j = i++) {
        area_sum += (poly[j].x * poly[i].y) - (poly[i].x * poly[j].y);
    }
    return 0.5f * std::abs(area_sum);
}

} // namespace stv::imaging::geom
