#include "stv/cv/orb_feature_engine.hpp"
#include "stv/cv/fast_corner_detector.hpp"
#include <algorithm>
#include <cmath>
#include <vector>

namespace stv::cv {

namespace {

// 256 canonical point pairs for BRIEF in a 31x31 patch [-15..+15]
struct PointPair {
    int8_t x1, y1;
    int8_t x2, y2;
};

constexpr PointPair kOrbPattern256[256] = {
    {  1, -2,   2,  4 }, { -3,  5,   1, -4 }, {  0,  6,  -2, -1 }, {  4, -3,  -1,  2 },
    { -4, -4,   3,  1 }, {  2,  5,  -5, -2 }, { -1, -6,   2,  0 }, {  5,  2,  -3, -4 },
    {  0, -5,   4, -1 }, { -2,  3,   1,  5 }, {  3, -4,  -4,  3 }, { -5,  1,   0, -2 },
    {  2, -1,  -2,  6 }, { -1,  4,   5, -3 }, {  4,  0,  -3, -5 }, { -3, -2,   2,  3 },
    {  1,  6,  -4,  1 }, { -4,  2,   3, -5 }, {  0, -4,  -1,  5 }, {  5, -1,  -2, -3 },
    { -2, -5,   4,  2 }, {  3,  3,  -5,  0 }, { -5, -1,   1,  4 }, {  2, -4,  -3,  2 },
    { -1,  5,   0, -6 }, {  4, -2,  -4, -1 }, { -3,  4,   5,  1 }, {  1, -3,  -2, -4 },
    { -4, -1,   3,  5 }, {  0,  3,  -5, -3 }, {  5, -4,   2, -2 }, { -2,  2,   4,  4 },
    {  3, -5,  -1, -1 }, { -5,  3,   2, -5 }, {  1,  4,  -3,  6 }, { -3, -4,   0,  1 },
    {  4,  2,  -4, -2 }, { -2, -6,   5,  0 }, {  0,  2,  -1, -5 }, {  5, -3,  -5,  4 },
    { -4,  5,   3, -1 }, {  2, -2,  -2,  3 }, { -1, -3,   4, -4 }, {  3,  6,  -4,  0 },
    { -5, -2,   1,  1 }, {  1, -6,  -3, -3 }, { -3,  1,   2,  6 }, {  4, -1,  -1, -4 },
    {  0, -2,   5,  3 }, { -2,  4,  -5, -5 }, {  3,  1,  -2,  5 }, { -4, -3,   4, -2 },
    {  2,  4,  -1,  3 }, { -1, -5,   0,  4 }, {  5,  0,  -3,  2 }, { -3,  6,   3, -3 },
    {  1, -1,  -4, -4 }, { -5,  4,   2,  1 }, {  4, -4,  -2, -2 }, { -2, -1,   5, -1 },
    {  0,  5,  -5,  2 }, {  3, -2,  -1,  6 }, { -4,  0,   4,  5 }, {  2,  3,  -4, -5 },
    { -1,  2,   3, -6 }, {  5, -5,  -3,  0 }, { -3, -3,   1, -5 }, {  1,  5,  -5,  3 },
    { -5,  0,   2, -3 }, {  4,  1,  -2,  4 }, { -2, -4,   0, -1 }, {  3, -3,  -4,  2 },
    {  0,  4,   5, -2 }, { -4,  3,  -1,  1 }, {  2, -5,   3,  4 }, { -1, -1,  -3, -6 },
    {  5,  3,  -5, -4 }, { -3,  2,   4, -1 }, {  1, -4,  -2,  5 }, { -5, -5,   0,  3 },
    {  4, -2,  -3, -1 }, { -2,  6,   1, -2 }, {  3,  2,  -4,  4 }, { -4, -4,   5,  2 },
    {  0, -3,  -2, -5 }, {  2,  6,  -1,  0 }, { -1,  3,   4,  3 }, {  5, -1,  -5,  5 },
    { -3,  5,   3, -4 }, {  1, -2,  -4, -3 }, { -5,  2,   2,  5 }, {  4, -5,  -1, -2 },
    { -2, -2,   0,  5 }, {  3,  4,  -3,  1 }, { -4,  1,   5, -4 }, {  2, -6,  -2,  2 },
    {  0,  1,  -4,  6 }, {  5,  4,  -5, -1 }, { -3, -5,   2, -4 }, {  1,  3,  -1, -3 },
    { -5, -3,   4,  0 }, {  4, -3,  -3,  5 }, { -2,  5,   3, -2 }, {  3, -1,  -4, -5 },
    { -1, -4,   0,  2 }, {  2,  2,  -2, -1 }, { -4,  4,   5, -3 }, {  0, -6,   1,  6 },
    {  5, -2,  -5,  1 }, { -3,  3,  -1,  4 }, {  1, -5,   4, -5 }, { -5,  5,  -3, -2 },
    {  4,  3,   2, -1 }, { -2, -3,  -4,  3 }, {  3, -4,   0, -4 }, { -4, -2,   5,  4 },
    {  0,  6,  -2,  1 }, {  2, -1,  -5,  6 }, { -1,  1,   3,  5 }, {  5, -4,  -1, -6 },
    { -3,  0,   4,  2 }, {  1,  6,  -4, -1 }, { -5, -4,   2,  3 }, {  4, -1,  -3, -4 },
    { -2,  2,   0, -5 }, {  3,  5,  -5,  0 }, { -4, -5,   1, -3 }, {  2, -3,  -2,  4 },
    {  0, -1,   5, -5 }, { -1,  4,  -4,  2 }, {  5,  1,  -1,  3 }, { -3, -6,   3, -1 },
    {  4, -4,  -5, -3 }, { -5,  2,   0,  6 }, {  2,  5,  -3,  4 }, { -2, -5,   4, -2 },
    {  3,  0,  -2, -3 }, { -4,  3,   1,  5 }, {  1, -3,  -4,  0 }, { -1, -2,   5,  2 },
    {  5, -3,  -5, -2 }, { -3,  4,   2, -6 }, {  4,  2,  -1,  5 }, { -2,  1,   3, -5 },
    {  0,  5,  -4, -4 }, {  3, -5,  -3,  3 }, { -5, -1,   4,  4 }, {  2, -2,   0, -3 },
    { -4,  6,  -2,  2 }, {  1,  2,   5, -4 }, { -1, -6,  -5,  3 }, {  5,  0,  -3, -5 },
    { -3,  1,   2,  4 }, {  4, -5,  -4,  5 }, { -2,  3,   1, -4 }, {  3,  4,  -1, -1 },
    { -5,  4,   0,  1 }, {  0, -4,  -5, -6 }, {  2, -4,   4,  1 }, { -4, -1,  -2, -2 },
    {  1,  5,   3, -3 }, { -1,  0,  -4, -5 }, {  5, -2,   2, -5 }, { -3, -2,   5,  5 },
    {  4,  4,  -5,  1 }, { -5, -5,   0,  4 }, {  3, -1,  -2,  6 }, { -2,  4,  -3,  0 },
    {  0,  2,   4, -4 }, { -4, -3,   1,  3 }, {  2, -6,  -1,  2 }, { -1,  5,   3,  2 },
    {  5,  3,  -4,  3 }, { -3,  6,  -5, -4 }, {  4, -3,   2,  0 }, { -2, -4,   0, -6 },
    {  1, -1,  -3,  5 }, { -5,  0,   5, -1 }, {  3,  3,  -2, -4 }, { -4,  2,   4,  6 },
    {  0, -5,  -1, -3 }, {  2,  1,  -5,  5 }, { -1, -4,   3, -2 }, {  5, -5,  -4, -2 },
    { -3,  3,   1, -6 }, {  4,  0,  -3,  1 }, { -2,  5,   0,  3 }, {  3, -2,  -5, -1 },
    { -5, -2,   2,  6 }, {  1,  4,  -4,  4 }, { -4, -6,   5,  0 }, {  0,  6,  -2, -3 },
    {  2, -3,   4,  3 }, { -1,  2,  -5,  2 }, {  5,  1,  -3, -4 }, { -3, -5,   1,  1 },
    {  4, -4,   0, -2 }, { -5,  3,  -2,  5 }, {  3,  5,   5, -3 }, { -2, -1,  -4, -1 },
    {  0, -2,   2, -4 }, { -4,  4,  -1,  6 }, {  1, -4,   3, -5 }, { -1, -5,  -3,  4 },
    {  5, -1,   4,  2 }, { -3,  0,  -5, -5 }, {  2,  4,  -2,  1 }, { -5, -3,   0,  5 },
    {  4,  2,   1, -5 }, { -2,  6,  -4,  0 }, {  3, -6,   5, -4 }, { -4, -4,  -1,  4 },
    {  0,  3,  -3, -3 }, {  1,  1,   2,  5 }, { -1,  6,  -5,  4 }, {  5,  5,  -2, -2 },
    { -3, -1,   4, -1 }, {  2, -5,  -4,  3 }, { -5,  1,   3,  6 }, {  4, -2,   0, -5 },
    { -2,  3,  -5, -2 }, {  3,  2,  -1, -4 }, { -4,  5,   2, -1 }, {  0, -6,   5,  3 },
    {  1, -3,  -3,  6 }, { -1, -1,   4,  4 }, {  5, -4,  -2,  4 }, { -3,  4,  -5,  0 },
    {  4,  1,   1,  6 }, { -5, -4,  -4, -3 }, {  2,  6,   3, -4 }, { -2, -6,   0,  2 },
    {  0,  4,  -1,  1 }, { -4,  1,   5, -2 }, {  3, -3,  -3, -5 }, { -1,  3,   2, -6 },
    {  5,  2,  -5,  3 }, { -3, -4,   4,  0 }, {  2, -1,  -2,  5 }, { -5,  5,  -1, -5 },
    {  4, -5,   3,  1 }, { -2,  2,  -4,  2 }, {  1,  5,   5, -5 }, { -4, -2,   0, -1 },
    {  0, -4,   2,  4 }, {  3,  6,  -5, -6 }, { -1, -3,  -2,  0 }, {  5,  0,   4,  5 },
    { -3,  2,  -3,  3 }, {  2, -2,   1, -4 }, { -5,  0,  -4, -6 }, {  4,  3,   3, -2 },
    { -2,  5,  -1,  6 }, {  0,  1,   5,  4 }, { -4, -5,  -3,  1 }, {  1, -5,   2, -3 }
};

// Bilinear image downscaling
void resize_bilinear(
    const uint8_t* src, int32_t sw, int32_t sh, int32_t s_stride,
    uint8_t* dst, int32_t dw, int32_t dh, int32_t d_stride
) {
    const float sx = static_cast<float>(sw) / static_cast<float>(dw);
    const float sy = static_cast<float>(sh) / static_cast<float>(dh);

    for (int32_t dy = 0; dy < dh; ++dy) {
        const float src_y = (dy + 0.5f) * sy - 0.5f;
        const int32_t y0 = std::clamp(static_cast<int32_t>(std::floor(src_y)), 0, sh - 1);
        const int32_t y1 = std::min(sh - 1, y0 + 1);
        const float fy = src_y - y0;
        const float ify = 1.0f - fy;

        const uint8_t* r0 = src + (y0 * s_stride);
        const uint8_t* r1 = src + (y1 * s_stride);
        uint8_t* d_row = dst + (dy * d_stride);

        for (int32_t dx = 0; dx < dw; ++dx) {
            const float src_x = (dx + 0.5f) * sx - 0.5f;
            const int32_t x0 = std::clamp(static_cast<int32_t>(std::floor(src_x)), 0, sw - 1);
            const int32_t x1 = std::min(sw - 1, x0 + 1);
            const float fx = src_x - x0;
            const float ifx = 1.0f - fx;

            const float val = (r0[x0] * ifx + r0[x1] * fx) * ify +
                              (r1[x0] * ifx + r1[x1] * fx) * fy;
            d_row[dx] = static_cast<uint8_t>(std::clamp(std::round(val), 0.0f, 255.0f));
        }
    }
}

// 5x5 separable Gaussian blur [1, 4, 6, 4, 1] / 16
void gaussian_blur_5x5(const uint8_t* src, int32_t w, int32_t h, uint8_t* dst) {
    std::vector<uint16_t> tmp(static_cast<size_t>(w) * static_cast<size_t>(h));

    for (int32_t y = 0; y < h; ++y) {
        const uint8_t* s_row = src + (y * w);
        uint16_t* t_row = tmp.data() + (y * w);

        for (int32_t x = 0; x < w; ++x) {
            const int32_t xm2 = std::max(0, x - 2);
            const int32_t xm1 = std::max(0, x - 1);
            const int32_t xp1 = std::min(w - 1, x + 1);
            const int32_t xp2 = std::min(w - 1, x + 2);

            const uint32_t sum = static_cast<uint32_t>(s_row[xm2]) +
                                 4 * static_cast<uint32_t>(s_row[xm1]) +
                                 6 * static_cast<uint32_t>(s_row[x]) +
                                 4 * static_cast<uint32_t>(s_row[xp1]) +
                                 static_cast<uint32_t>(s_row[xp2]);
            t_row[x] = static_cast<uint16_t>(sum);
        }
    }

    for (int32_t y = 0; y < h; ++y) {
        const int32_t ym2 = std::max(0, y - 2);
        const int32_t ym1 = std::max(0, y - 1);
        const int32_t yp1 = std::min(h - 1, y + 1);
        const int32_t yp2 = std::min(h - 1, y + 2);

        const uint16_t* r_m2 = tmp.data() + (ym2 * w);
        const uint16_t* r_m1 = tmp.data() + (ym1 * w);
        const uint16_t* r_0  = tmp.data() + (y * w);
        const uint16_t* r_p1 = tmp.data() + (yp1 * w);
        const uint16_t* r_p2 = tmp.data() + (yp2 * w);
        uint8_t* d_row = dst + (y * w);

        for (int32_t x = 0; x < w; ++x) {
            const uint32_t sum = static_cast<uint32_t>(r_m2[x]) +
                                 4 * static_cast<uint32_t>(r_m1[x]) +
                                 6 * static_cast<uint32_t>(r_0[x]) +
                                 4 * static_cast<uint32_t>(r_p1[x]) +
                                 static_cast<uint32_t>(r_p2[x]);
            d_row[x] = static_cast<uint8_t>((sum + 128) >> 8);
        }
    }
}

// Intensity Centroid orientation within radius R = 15
float compute_intensity_centroid_angle(
    const uint8_t* img, int32_t w, int32_t h, int32_t px, int32_t py, int32_t radius = 15, int32_t stride = 0
) noexcept {
    if (stride <= 0) stride = w;
    int64_t m10 = 0;
    int64_t m01 = 0;
    const int32_t r2 = radius * radius;

    for (int32_t dy = -radius; dy <= radius; ++dy) {
        const int32_t y = py + dy;
        if (y < 0 || y >= h) continue;
        const uint8_t* row = img + (y * stride);

        for (int32_t dx = -radius; dx <= radius; ++dx) {
            if (dx * dx + dy * dy > r2) continue;
            const int32_t x = px + dx;
            if (x < 0 || x >= w) continue;

            const int64_t intensity = static_cast<int64_t>(row[x]);
            m10 += dx * intensity;
            m01 += dy * intensity;
        }
    }

    if (std::abs(m10) + std::abs(m01) == 0) {
        return 0.0f;
    }
    // Angle in degrees in [-180, 180]
    return static_cast<float>(std::atan2(static_cast<double>(m01), static_cast<double>(m10)) * 180.0 / M_PI);
}

} // anonymous namespace

float compute_intensity_centroid(
    const uint8_t* patch,
    int32_t patch_size,
    int32_t stride_bytes
) noexcept {
    if (!patch || patch_size < 3) return 0.0f;
    const int32_t radius = patch_size / 2;
    return compute_intensity_centroid_angle(patch, patch_size, patch_size, radius, radius, radius, stride_bytes);
}

OrbResult detect_and_compute_orb(
    const ImageView<const uint8_t>& gray,
    const OrbParams& params,
    ScratchArena* scratch
) {
    if (gray.empty() || gray.width < 16 || gray.height < 16) {
        return {};
    }

    const int32_t base_w = gray.width;
    const int32_t base_h = gray.height;
    const int32_t nlevels = std::clamp(params.nlevels, 1, 12);
    const float scale_factor = std::max(1.05f, params.scale_factor);
    const int32_t patch_r = params.patch_size / 2;

    struct PyramidLevel {
        std::vector<uint8_t> img;
        std::vector<uint8_t> smooth;
        int32_t w;
        int32_t h;
        float scale;
    };

    std::vector<PyramidLevel> pyramid(nlevels);
    float current_scale = 1.0f;

    for (int32_t s = 0; s < nlevels; ++s) {
        const int32_t lw = std::max(16, static_cast<int32_t>(std::round(base_w / current_scale)));
        const int32_t lh = std::max(16, static_cast<int32_t>(std::round(base_h / current_scale)));

        pyramid[s].w = lw;
        pyramid[s].h = lh;
        pyramid[s].scale = current_scale;
        pyramid[s].img.resize(static_cast<size_t>(lw) * static_cast<size_t>(lh));
        pyramid[s].smooth.resize(static_cast<size_t>(lw) * static_cast<size_t>(lh));

        if (s == 0) {
            for (int32_t y = 0; y < base_h; ++y) {
                std::copy_n(gray.row_ptr(y), base_w, pyramid[0].img.data() + (y * base_w));
            }
        } else {
            resize_bilinear(
                pyramid[0].img.data(), base_w, base_h, base_w,
                pyramid[s].img.data(), lw, lh, lw
            );
        }

        gaussian_blur_5x5(pyramid[s].img.data(), lw, lh, pyramid[s].smooth.data());
        current_scale *= scale_factor;
    }

    struct LevelCandidate {
        KeyPoint kp;
        int32_t level;
    };
    std::vector<LevelCandidate> all_candidates;

    FastParams fast_p;
    fast_p.threshold = params.fast_threshold;
    fast_p.arc_length = 9;
    fast_p.nonmax_suppression = true;
    fast_p.max_keypoints = 0; // unlimited per level initially

    for (int32_t s = 0; s < nlevels; ++s) {
        const auto& lvl = pyramid[s];
        auto raw_kps = detect_fast(lvl.img.data(), lvl.w, lvl.h, lvl.w, fast_p, scratch);

        for (const auto& rk : raw_kps) {
            const int32_t px = static_cast<int32_t>(std::round(rk.x));
            const int32_t py = static_cast<int32_t>(std::round(rk.y));

            // Sınır güvenliği (patch_r)
            if (px < patch_r || py < patch_r || px >= lvl.w - patch_r || py >= lvl.h - patch_r) {
                continue;
            }

            // Orientation via intensity centroid
            const float angle = compute_intensity_centroid_angle(lvl.smooth.data(), lvl.w, lvl.h, px, py, patch_r);

            // Base octave coordinate scaling
            KeyPoint base_kp;
            base_kp.x = rk.x * lvl.scale;
            base_kp.y = rk.y * lvl.scale;
            base_kp.size = static_cast<float>(params.patch_size) * lvl.scale;
            base_kp.angle = angle;
            base_kp.response = rk.response;
            base_kp.octave = s;
            base_kp.class_id = -1;

            all_candidates.push_back({base_kp, s});
        }
    }

    // Top-N features sorting across entire pyramid
    if (params.nfeatures > 0 && all_candidates.size() > static_cast<size_t>(params.nfeatures)) {
        std::partial_sort(
            all_candidates.begin(),
            all_candidates.begin() + params.nfeatures,
            all_candidates.end(),
            [](const LevelCandidate& a, const LevelCandidate& b) noexcept {
                if (a.kp.response != b.kp.response) return a.kp.response > b.kp.response;
                if (a.kp.y != b.kp.y) return a.kp.y < b.kp.y;
                return a.kp.x < b.kp.x;
            }
        );
        all_candidates.resize(params.nfeatures);
    }

    const int32_t num_kps = static_cast<int32_t>(all_candidates.size());
    OrbResult result;
    result.keypoints.reserve(num_kps);
    result.descriptors.allocate_binary(num_kps, 32, DescriptorMetric::HAMMING);

    // Compute rBRIEF descriptors
    for (int32_t i = 0; i < num_kps; ++i) {
        const auto& cand = all_candidates[i];
        result.keypoints.push_back(cand.kp);

        const int32_t s = cand.level;
        const auto& lvl = pyramid[s];
        const float rad = cand.kp.angle * static_cast<float>(M_PI) / 180.0f;
        const float cos_t = std::cos(rad);
        const float sin_t = std::sin(rad);

        const int32_t px = static_cast<int32_t>(std::round(cand.kp.x / lvl.scale));
        const int32_t py = static_cast<int32_t>(std::round(cand.kp.y / lvl.scale));

        uint8_t* desc_row = result.descriptors.row_u8(i);

        for (int32_t b = 0; b < 32; ++b) {
            uint8_t byte_val = 0;
            const int32_t bit_base = b * 8;

            for (int32_t bit = 0; bit < 8; ++bit) {
                const auto& pair = kOrbPattern256[bit_base + bit];

                // Rotate pair coordinates by theta
                const int32_t rx1 = static_cast<int32_t>(std::round(pair.x1 * cos_t - pair.y1 * sin_t));
                const int32_t ry1 = static_cast<int32_t>(std::round(pair.x1 * sin_t + pair.y1 * cos_t));
                const int32_t rx2 = static_cast<int32_t>(std::round(pair.x2 * cos_t - pair.y2 * sin_t));
                const int32_t ry2 = static_cast<int32_t>(std::round(pair.x2 * sin_t + pair.y2 * cos_t));

                const int32_t x1 = std::clamp(px + rx1, 0, lvl.w - 1);
                const int32_t y1 = std::clamp(py + ry1, 0, lvl.h - 1);
                const int32_t x2 = std::clamp(px + rx2, 0, lvl.w - 1);
                const int32_t y2 = std::clamp(py + ry2, 0, lvl.h - 1);

                const uint8_t val1 = lvl.smooth[y1 * lvl.w + x1];
                const uint8_t val2 = lvl.smooth[y2 * lvl.w + x2];

                if (val1 < val2) {
                    byte_val |= static_cast<uint8_t>(1u << bit);
                }
            }
            desc_row[b] = byte_val;
        }
    }

    return result;
}

OrbResult detect_and_compute_orb(
    const uint8_t* gray,
    int32_t width,
    int32_t height,
    int32_t stride_bytes,
    const OrbParams& params,
    ScratchArena* scratch
) {
    if (!gray || width <= 0 || height <= 0) return {};
    const int32_t stride = (stride_bytes <= 0) ? width : stride_bytes;
    ImageView<const uint8_t> view(gray, width, height, stride, 1, PixelFormat::GRAY8, ColorSpace::LINEAR);
    return detect_and_compute_orb(view, params, scratch);
}

} // namespace stv::cv
