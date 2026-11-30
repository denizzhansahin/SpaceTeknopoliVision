#include "stv/cv/fast_corner_detector.hpp"
#include <algorithm>
#include <cmath>
#include <vector>

namespace stv::cv {

namespace {

// 16 Bresenham circle coordinate offsets (radius 3) relative to center pixel (x, y)
constexpr int32_t kCircleOffsets[16][2] = {
    { 0, -3}, // 0: Top
    { 1, -3}, // 1
    { 2, -2}, // 2
    { 3, -1}, // 3
    { 3,  0}, // 4: Right
    { 3,  1}, // 5
    { 2,  2}, // 6
    { 1,  3}, // 7
    { 0,  3}, // 8: Bottom
    {-1,  3}, // 9
    {-2,  2}, // 10
    {-3,  1}, // 11
    {-3,  0}, // 12: Left
    {-3, -1}, // 13
    {-2, -2}, // 14
    {-1, -3}  // 15
};

// Evaluates the maximum corner response V(p) over all valid contiguous arcs of length n
inline float compute_fast_corner_score(
    const uint8_t* ext_circle,
    int32_t ip,
    int32_t arc_length
) noexcept {
    int32_t max_bright_score = 0;
    int32_t max_dark_score = 0;

    for (int32_t s = 0; s < 16; ++s) {
        int32_t min_bright_diff = 255;
        bool bright_arc = true;

        int32_t min_dark_diff = 255;
        bool dark_arc = true;

        for (int32_t k = 0; k < arc_length; ++k) {
            const int32_t val = ext_circle[s + k];
            const int32_t diff_bright = val - ip;
            const int32_t diff_dark = ip - val;

            if (diff_bright > 0) {
                if (diff_bright < min_bright_diff) min_bright_diff = diff_bright;
            } else {
                bright_arc = false;
            }

            if (diff_dark > 0) {
                if (diff_dark < min_dark_diff) min_dark_diff = diff_dark;
            } else {
                dark_arc = false;
            }

            if (!bright_arc && !dark_arc) break;
        }

        if (bright_arc && min_bright_diff > max_bright_score) {
            max_bright_score = min_bright_diff;
        }
        if (dark_arc && min_dark_diff > max_dark_score) {
            max_dark_score = min_dark_diff;
        }
    }

    return static_cast<float>(std::max(max_bright_score, max_dark_score));
}

} // anonymous namespace

std::vector<KeyPoint> detect_fast(
    const ImageView<const uint8_t>& gray,
    const FastParams& params,
    ScratchArena* scratch
) {
    if (gray.empty() || gray.width < 7 || gray.height < 7) {
        return {};
    }

    const int32_t width = gray.width;
    const int32_t height = gray.height;
    const int32_t stride = gray.stride_bytes;
    const int32_t threshold = std::max(1, params.threshold);
    const int32_t arc_length = std::clamp(params.arc_length, 9, 16);

    // Precalculate byte offset deltas from pixel (x, y) to the 16 circle positions
    int32_t circle_deltas[16];
    for (int32_t i = 0; i < 16; ++i) {
        circle_deltas[i] = (kCircleOffsets[i][1] * stride) + kCircleOffsets[i][0];
    }

    // Allocate score map if non-maximum suppression is active
    float* score_map = nullptr;
    std::vector<float> fallback_score_map;
    if (params.nonmax_suppression) {
        const size_t map_bytes = static_cast<size_t>(width) * static_cast<size_t>(height) * sizeof(float);
        if (scratch && scratch->remaining_bytes() >= map_bytes) {
            score_map = scratch->allocate_array<float>(static_cast<size_t>(width) * static_cast<size_t>(height));
        }
        if (!score_map) {
            fallback_score_map.assign(static_cast<size_t>(width) * static_cast<size_t>(height), 0.0f);
            score_map = fallback_score_map.data();
        } else {
            std::fill_n(score_map, static_cast<size_t>(width) * static_cast<size_t>(height), 0.0f);
        }
    }

    struct Candidate {
        int32_t x;
        int32_t y;
        float score;
    };
    std::vector<Candidate> candidates;
    candidates.reserve(1024);

    // Scan interior region [3, width - 4] x [3, height - 4]
    for (int32_t y = 3; y < height - 3; ++y) {
        const uint8_t* row_ptr = gray.row_ptr(y);

        for (int32_t x = 3; x < width - 3; ++x) {
            const uint8_t* p = row_ptr + x;
            const int32_t ip = static_cast<int32_t>(*p);

            // Step 1: 4-compass-point accelerated early rejection (pixels 0, 4, 8, 12)
            if (arc_length >= 9) {
                const int32_t p0  = static_cast<int32_t>(p[circle_deltas[0]]);
                const int32_t p4  = static_cast<int32_t>(p[circle_deltas[4]]);
                const int32_t p8  = static_cast<int32_t>(p[circle_deltas[8]]);
                const int32_t p12 = static_cast<int32_t>(p[circle_deltas[12]]);

                int32_t bright_count = 0;
                int32_t dark_count = 0;

                if (p0 > ip + threshold) ++bright_count;
                else if (p0 < ip - threshold) ++dark_count;

                if (p4 > ip + threshold) ++bright_count;
                else if (p4 < ip - threshold) ++dark_count;

                if (p8 > ip + threshold) ++bright_count;
                else if (p8 < ip - threshold) ++dark_count;

                if (p12 > ip + threshold) ++bright_count;
                else if (p12 < ip - threshold) ++dark_count;

                // For FAST-9, any 9-arc on 16 circle intersects at least 2 compass points
                if (bright_count < 2 && dark_count < 2) {
                    continue;
                }
            }

            // Step 2: Read all 16 circle pixels and build duplicate wraparound buffer
            uint8_t ext_circle[32];
            for (int32_t i = 0; i < 16; ++i) {
                const uint8_t val = p[circle_deltas[i]];
                ext_circle[i] = val;
                ext_circle[i + 16] = val;
            }

            // Step 3: Full AST-n contiguous segment test
            bool is_corner = false;
            for (int32_t s = 0; s < 16; ++s) {
                bool bright_arc = true;
                bool dark_arc = true;

                for (int32_t k = 0; k < arc_length; ++k) {
                    const int32_t val = ext_circle[s + k];
                    if (val <= ip + threshold) bright_arc = false;
                    if (val >= ip - threshold) dark_arc = false;
                    if (!bright_arc && !dark_arc) break;
                }

                if (bright_arc || dark_arc) {
                    is_corner = true;
                    break;
                }
            }

            if (!is_corner) continue;

            // Step 4: Compute exact corner response score
            const float score = compute_fast_corner_score(ext_circle, ip, arc_length);
            if (score < static_cast<float>(threshold)) continue;

            if (params.nonmax_suppression) {
                score_map[y * width + x] = score;
                candidates.push_back({x, y, score});
            } else {
                candidates.push_back({x, y, score});
            }
        }
    }

    std::vector<KeyPoint> keypoints;
    keypoints.reserve(candidates.size());

    // Step 5: 3x3 Non-Maximum Suppression with deterministic coordinate tie-breaking
    if (params.nonmax_suppression) {
        for (const auto& cand : candidates) {
            const int32_t cx = cand.x;
            const int32_t cy = cand.y;
            const float c_score = cand.score;

            bool is_local_max = true;
            for (int32_t dy = -1; dy <= 1 && is_local_max; ++dy) {
                for (int32_t dx = -1; dx <= 1; ++dx) {
                    if (dx == 0 && dy == 0) continue;
                    const int32_t nx = cx + dx;
                    const int32_t ny = cy + dy;
                    const float n_score = score_map[ny * width + nx];

                    if (n_score > c_score) {
                        is_local_max = false;
                        break;
                    }
                    if (n_score == c_score) {
                        // Deterministic raster tie-breaker: earlier pixel wins
                        if (ny < cy || (ny == cy && nx < cx)) {
                            is_local_max = false;
                            break;
                        }
                    }
                }
            }

            if (is_local_max) {
                keypoints.emplace_back(
                    static_cast<float>(cx),
                    static_cast<float>(cy),
                    7.0f,   // Feature diameter (Bresenham circle diameter = 7)
                    -1.0f,  // Unoriented
                    c_score,
                    0,      // Octave 0
                    -1
                );
            }
        }
    } else {
        for (const auto& cand : candidates) {
            keypoints.emplace_back(
                static_cast<float>(cand.x),
                static_cast<float>(cand.y),
                7.0f,
                -1.0f,
                cand.score,
                0,
                -1
            );
        }
    }

    // Step 6: Top-K sorting and capping by response score
    if (params.max_keypoints > 0 && keypoints.size() > static_cast<size_t>(params.max_keypoints)) {
        std::partial_sort(
            keypoints.begin(),
            keypoints.begin() + params.max_keypoints,
            keypoints.end(),
            [](const KeyPoint& a, const KeyPoint& b) noexcept {
                if (a.response != b.response) return a.response > b.response;
                if (a.y != b.y) return a.y < b.y;
                return a.x < b.x;
            }
        );
        keypoints.resize(params.max_keypoints);
    }

    return keypoints;
}

std::vector<KeyPoint> detect_fast(
    const uint8_t* gray,
    int32_t width,
    int32_t height,
    int32_t stride_bytes,
    const FastParams& params,
    ScratchArena* scratch
) {
    if (!gray || width <= 0 || height <= 0) return {};
    const int32_t stride = (stride_bytes <= 0) ? width : stride_bytes;
    ImageView<const uint8_t> view(gray, width, height, stride, 1, PixelFormat::GRAY8, ColorSpace::LINEAR);
    return detect_fast(view, params, scratch);
}

} // namespace stv::cv
