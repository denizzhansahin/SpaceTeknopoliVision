#include "stv/cv/template_matcher_zncc.hpp"
#include "stv/cv/integral_tensor.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace stv::cv {

void match_template_zncc(
    const uint8_t* img, int32_t w, int32_t h,
    const uint8_t* templ, int32_t tw, int32_t th,
    float* result, MatchResult* match_info
) {
    if (!img || !templ || !result || w < tw || h < th || tw <= 0 || th <= 0) {
        return;
    }

    const int32_t out_w = w - tw + 1;
    const int32_t out_h = h - th + 1;
    const int32_t num_t = tw * th;

    // 1. Analyze template statistics and pre-normalize
    double sum_t = 0.0;
    double sum_t2 = 0.0;
    for (int32_t i = 0; i < num_t; ++i) {
        const double val = static_cast<double>(templ[i]);
        sum_t += val;
        sum_t2 += val * val;
    }

    const double mean_t = sum_t / static_cast<double>(num_t);
    const double var_t = sum_t2 - (sum_t * sum_t / static_cast<double>(num_t));

    // Handle degenerate template (constant patch)
    if (var_t <= 1e-7) {
        std::fill(result, result + (static_cast<size_t>(out_w) * out_h), 0.0f);
        if (match_info) {
            match_info->min_val = 0.0f;
            match_info->max_val = 0.0f;
            match_info->min_loc_x = 0;
            match_info->min_loc_y = 0;
            match_info->max_loc_x = 0;
            match_info->max_loc_y = 0;
        }
        return;
    }

    const double inv_sigma_t = 1.0 / std::sqrt(var_t);
    std::vector<float> norm_templ(num_t);
    for (int32_t i = 0; i < num_t; ++i) {
        norm_templ[i] = static_cast<float>((static_cast<double>(templ[i]) - mean_t) * inv_sigma_t);
    }

    // 2. Compute Integral Images for O(1) query of local image variance
    const int32_t int_w = w + 1;
    const int32_t int_h = h + 1;
    std::vector<int64_t> s1(static_cast<size_t>(int_w) * int_h, 0);
    std::vector<int64_t> s2(static_cast<size_t>(int_w) * int_h, 0);
    compute_integral_s1_s2(img, w, h, w, s1.data(), s2.data());

    float min_val = 1.0f;
    float max_val = -1.0f;
    int32_t min_x = 0, min_y = 0;
    int32_t max_x = 0, max_y = 0;

    // 3. Compute ZNCC map
    for (int32_t y = 0; y < out_h; ++y) {
        for (int32_t x = 0; x < out_w; ++x) {
            float mean_i = 0.0f;
            float var_i = 0.0f;
            query_box_moments(s1.data(), s2.data(), int_w, x, y, x + tw - 1, y + th - 1, mean_i, var_i);

            const double total_energy_i = static_cast<double>(var_i) * static_cast<double>(num_t);
            if (total_energy_i <= 1e-7) {
                result[y * out_w + x] = 0.0f;
                continue;
            }

            const float inv_sigma_i = static_cast<float>(1.0 / std::sqrt(total_energy_i));

            // Dot product between image patch and zero-mean normalized template
            float dot_prod = 0.0f;
            for (int32_t ty = 0; ty < th; ++ty) {
                const uint8_t* img_row = &img[(y + ty) * w + x];
                const float* t_row = &norm_templ[ty * tw];
                for (int32_t tx = 0; tx < tw; ++tx) {
                    dot_prod += static_cast<float>(img_row[tx]) * t_row[tx];
                }
            }

            float score = dot_prod * inv_sigma_i;
            score = std::clamp(score, -1.0f, 1.0f);
            result[y * out_w + x] = score;

            if (score < min_val) {
                min_val = score;
                min_x = x;
                min_y = y;
            }
            if (score > max_val) {
                max_val = score;
                max_x = x;
                max_y = y;
            }
        }
    }

    if (match_info) {
        match_info->min_val = min_val;
        match_info->max_val = max_val;
        match_info->min_loc_x = min_x;
        match_info->min_loc_y = min_y;
        match_info->max_loc_x = max_x;
        match_info->max_loc_y = max_y;
    }
}

} // namespace stv::cv
