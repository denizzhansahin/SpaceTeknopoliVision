#include "stv/cv/integral_tensor.hpp"
#include <cstring>

namespace stv::cv {

void compute_integral_s1_s2(const uint8_t* src, int32_t w, int32_t h, int32_t stride,
                            int64_t* s1, int64_t* s2) noexcept {
    if (!src || !s1 || !s2 || w <= 0 || h <= 0) return;

    const int32_t int_w = w + 1;

    // Zero out first row
    std::memset(s1, 0, int_w * sizeof(int64_t));
    std::memset(s2, 0, int_w * sizeof(int64_t));

    for (int32_t y = 0; y < h; ++y) {
        const uint8_t* row_src = src + y * stride;
        int64_t* row_s1 = s1 + (y + 1) * int_w;
        int64_t* prev_s1 = s1 + y * int_w;
        int64_t* row_s2 = s2 + (y + 1) * int_w;
        int64_t* prev_s2 = s2 + y * int_w;

        // Zero out first column
        row_s1[0] = 0;
        row_s2[0] = 0;

        int64_t running_sum1 = 0;
        int64_t running_sum2 = 0;

        for (int32_t x = 0; x < w; ++x) {
            const int64_t val = static_cast<int64_t>(row_src[x]);
            running_sum1 += val;
            running_sum2 += (val * val);

            row_s1[x + 1] = prev_s1[x + 1] + running_sum1;
            row_s2[x + 1] = prev_s2[x + 1] + running_sum2;
        }
    }
}

void compute_integral_f32(const float* src, int32_t w, int32_t h, int32_t stride,
                          double* s1, double* s2) noexcept {
    if (!src || !s1 || !s2 || w <= 0 || h <= 0) return;

    const int32_t int_w = w + 1;

    // Zero out first row
    std::memset(s1, 0, int_w * sizeof(double));
    std::memset(s2, 0, int_w * sizeof(double));

    for (int32_t y = 0; y < h; ++y) {
        const float* row_src = src + y * stride;
        double* row_s1 = s1 + (y + 1) * int_w;
        double* prev_s1 = s1 + y * int_w;
        double* row_s2 = s2 + (y + 1) * int_w;
        double* prev_s2 = s2 + y * int_w;

        row_s1[0] = 0.0;
        row_s2[0] = 0.0;

        double running_sum1 = 0.0;
        double running_sum2 = 0.0;

        for (int32_t x = 0; x < w; ++x) {
            const double val = static_cast<double>(row_src[x]);
            running_sum1 += val;
            running_sum2 += (val * val);

            row_s1[x + 1] = prev_s1[x + 1] + running_sum1;
            row_s2[x + 1] = prev_s2[x + 1] + running_sum2;
        }
    }
}

} // namespace stv::cv
