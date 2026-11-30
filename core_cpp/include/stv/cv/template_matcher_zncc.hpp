#pragma once

#include <cstdint>
#include <vector>

namespace stv::cv {

struct MatchResult {
    float min_val{1.0f};
    float max_val{-1.0f};
    int32_t min_loc_x{0};
    int32_t min_loc_y{0};
    int32_t max_loc_x{0};
    int32_t max_loc_y{0};
};

/**
 * Fast Zero-Normalized Cross-Correlation (ZNCC) Template Matching:
 * Evaluates:
 *   Z(x, y) = sum_{u,v} [ (I(x+u, y+v) - mu_I) * (T(u,v) - mu_T) ] / ( sigma_I * sigma_T )
 *
 * Accelerations:
 * 1. Pre-normalized template: T_norm = (T - mu_T) / sqrt(sum(T - mu_T)^2), so sum(T_norm) = 0, sum(T_norm^2) = 1.
 * 2. Local window mean mu_I and variance sigma_I are evaluated in O(1) time using S1 and S2 Integral Tensors.
 * 3. Dot product sum I * T_norm evaluated with cache-friendly loop ordering.
 *
 * img: (w x h) uint8 source image.
 * templ: (tw x th) uint8 template image (tw <= w, th <= h).
 * result: output float array of size (w - tw + 1) * (h - th + 1). Values in [-1.0f, 1.0f].
 * match_info: optional pointer to receive global min/max scores and coordinates.
 */
void match_template_zncc(
    const uint8_t* img, int32_t w, int32_t h,
    const uint8_t* templ, int32_t tw, int32_t th,
    float* result, MatchResult* match_info = nullptr
);

} // namespace stv::cv
