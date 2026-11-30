#include "stv/cv/clahe_radiometry.hpp"
#include <vector>
#include <cmath>
#include <algorithm>
#include <cstring>

namespace stv::cv {

void apply_clahe_u8(const uint8_t* src, uint8_t* dst,
                    int32_t w, int32_t h,
                    int32_t tiles_x, int32_t tiles_y,
                    float clip_limit) noexcept {
    if (!src || !dst || w <= 0 || h <= 0) return;

    tiles_x = std::clamp(tiles_x, 1, w);
    tiles_y = std::clamp(tiles_y, 1, h);

    const int32_t tile_w = (w + tiles_x - 1) / tiles_x;
    const int32_t tile_h = (h + tiles_y - 1) / tiles_y;

    // Allocate CDF storage for all tiles: tiles_y * tiles_x * 256
    std::vector<uint8_t> cdf_lut(tiles_y * tiles_x * 256);

    for (int32_t ty = 0; ty < tiles_y; ++ty) {
        const int32_t y_start = ty * tile_h;
        const int32_t y_end = std::min(h, (ty + 1) * tile_h);

        for (int32_t tx = 0; tx < tiles_x; ++tx) {
            const int32_t x_start = tx * tile_w;
            const int32_t x_end = std::min(w, (tx + 1) * tile_w);
            const int32_t tile_pixels = (y_end - y_start) * (x_end - x_start);

            if (tile_pixels <= 0) continue;

            uint32_t hist[256];
            std::memset(hist, 0, sizeof(hist));

            for (int32_t y = y_start; y < y_end; ++y) {
                const uint8_t* row = src + y * w;
                for (int32_t x = x_start; x < x_end; ++x) {
                    hist[row[x]]++;
                }
            }

            // Clip histogram
            const uint32_t clip_thresh = std::max(1u, static_cast<uint32_t>(clip_limit * static_cast<float>(tile_pixels) / 256.0f));
            uint32_t excess = 0;
            for (int32_t i = 0; i < 256; ++i) {
                if (hist[i] > clip_thresh) {
                    excess += (hist[i] - clip_thresh);
                    hist[i] = clip_thresh;
                }
            }

            // Evenly redistribute excess
            const uint32_t bonus = excess / 256;
            const uint32_t remainder = excess % 256;
            for (int32_t i = 0; i < 256; ++i) {
                hist[i] += bonus + (i < static_cast<int32_t>(remainder) ? 1 : 0);
            }

            // Compute normalized CDF
            uint8_t* current_cdf = cdf_lut.data() + (ty * tiles_x + tx) * 256;
            uint32_t cum = 0;
            const float scale = 255.0f / static_cast<float>(tile_pixels);

            for (int32_t i = 0; i < 256; ++i) {
                cum += hist[i];
                current_cdf[i] = static_cast<uint8_t>(std::clamp(std::round(static_cast<float>(cum) * scale), 0.0f, 255.0f));
            }
        }
    }

    // Bilinear interpolation across tile centers
    for (int32_t y = 0; y < h; ++y) {
        const float ty_f = (static_cast<float>(y) + 0.5f) / static_cast<float>(tile_h) - 0.5f;
        const int32_t ty0 = std::clamp(static_cast<int32_t>(std::floor(ty_f)), 0, tiles_y - 1);
        const int32_t ty1 = std::clamp(ty0 + 1, 0, tiles_y - 1);
        const float vy = std::clamp(ty_f - static_cast<float>(ty0), 0.0f, 1.0f);

        for (int32_t x = 0; x < w; ++x) {
            const float tx_f = (static_cast<float>(x) + 0.5f) / static_cast<float>(tile_w) - 0.5f;
            const int32_t tx0 = std::clamp(static_cast<int32_t>(std::floor(tx_f)), 0, tiles_x - 1);
            const int32_t tx1 = std::clamp(tx0 + 1, 0, tiles_x - 1);
            const float vx = std::clamp(tx_f - static_cast<float>(tx0), 0.0f, 1.0f);

            const uint8_t val = src[y * w + x];

            const float v00 = static_cast<float>(cdf_lut[(ty0 * tiles_x + tx0) * 256 + val]);
            const float v10 = static_cast<float>(cdf_lut[(ty0 * tiles_x + tx1) * 256 + val]);
            const float v01 = static_cast<float>(cdf_lut[(ty1 * tiles_x + tx0) * 256 + val]);
            const float v11 = static_cast<float>(cdf_lut[(ty1 * tiles_x + tx1) * 256 + val]);

            const float top = (1.0f - vx) * v00 + vx * v10;
            const float bottom = (1.0f - vx) * v01 + vx * v11;
            const float final_val = (1.0f - vy) * top + vy * bottom;

            dst[y * w + x] = static_cast<uint8_t>(std::clamp(std::round(final_val), 0.0f, 255.0f));
        }
    }
}

} // namespace stv::cv
