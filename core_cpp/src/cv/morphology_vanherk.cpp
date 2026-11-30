#include "stv/cv/morphology_vanherk.hpp"
#include <vector>
#include <algorithm>
#include <cstring>

namespace stv::cv {

namespace {

// 1D Van Herk min / max filter
template <bool IsMax>
void van_herk_1d(const uint8_t* in, uint8_t* out, int32_t len, int32_t ksize) {
    if (len <= 0 || ksize <= 1) {
        std::memcpy(out, in, len);
        return;
    }

    const int32_t r = ksize / 2;
    std::vector<uint8_t> g(len + ksize);
    std::vector<uint8_t> h(len + ksize);

    for (int32_t block_start = 0; block_start < len; block_start += ksize) {
        const int32_t block_end = std::min(len, block_start + ksize);

        // Forward prefix g
        uint8_t acc = in[block_start];
        g[block_start] = acc;
        for (int32_t i = block_start + 1; i < block_end; ++i) {
            if constexpr (IsMax) {
                acc = std::max(acc, in[i]);
            } else {
                acc = std::min(acc, in[i]);
            }
            g[i] = acc;
        }

        // Backward suffix h
        acc = in[block_end - 1];
        h[block_end - 1] = acc;
        for (int32_t i = block_end - 2; i >= block_start; --i) {
            if constexpr (IsMax) {
                acc = std::max(acc, in[i]);
            } else {
                acc = std::min(acc, in[i]);
            }
            h[i] = acc;
        }
    }

    for (int32_t i = 0; i < len; ++i) {
        const int32_t right = std::min(len - 1, i + r);
        const int32_t left = std::max(0, i - r);

        const uint8_t val_right = g[right];
        const uint8_t val_left = h[left];

        if constexpr (IsMax) {
            out[i] = std::max(val_right, val_left);
        } else {
            out[i] = std::min(val_right, val_left);
        }
    }
}

template <bool IsMax>
void van_herk_2d(const uint8_t* src, uint8_t* dst, int32_t w, int32_t h, int32_t kw, int32_t kh) {
    if (w <= 0 || h <= 0) return;
    const size_t uw = static_cast<size_t>(w);
    const size_t uh = static_cast<size_t>(h);
    std::vector<uint8_t> temp(uw * uh);

    // Horizontal pass
    std::vector<uint8_t> row_in(uw);
    std::vector<uint8_t> row_out(uw);
    for (int32_t y = 0; y < h; ++y) {
        std::memcpy(row_in.data(), src + y * w, uw);
        van_herk_1d<IsMax>(row_in.data(), row_out.data(), w, kw);
        std::memcpy(temp.data() + y * w, row_out.data(), uw);
    }

    // Vertical pass
    std::vector<uint8_t> col_in(uh);
    std::vector<uint8_t> col_out(uh);
    for (int32_t x = 0; x < w; ++x) {
        for (int32_t y = 0; y < h; ++y) {
            col_in[y] = temp[y * w + x];
        }
        van_herk_1d<IsMax>(col_in.data(), col_out.data(), h, kh);
        for (int32_t y = 0; y < h; ++y) {
            dst[y * w + x] = col_out[y];
        }
    }
}

} // anonymous namespace

void morphology_ex_vanherk_o1(const uint8_t* src, uint8_t* dst,
                              int32_t w, int32_t h,
                              int32_t ksize_w, int32_t ksize_h,
                              VanHerkMorphOp op) noexcept {
    if (!src || !dst || w <= 0 || h <= 0) return;

    const int32_t total = w * h;

    switch (op) {
        case VanHerkMorphOp::Erosion: {
            van_herk_2d<false>(src, dst, w, h, ksize_w, ksize_h);
            break;
        }
        case VanHerkMorphOp::Dilation: {
            van_herk_2d<true>(src, dst, w, h, ksize_w, ksize_h);
            break;
        }
        case VanHerkMorphOp::Opening: {
            std::vector<uint8_t> eroded(total);
            van_herk_2d<false>(src, eroded.data(), w, h, ksize_w, ksize_h);
            van_herk_2d<true>(eroded.data(), dst, w, h, ksize_w, ksize_h);
            break;
        }
        case VanHerkMorphOp::Closing: {
            std::vector<uint8_t> dilated(total);
            van_herk_2d<true>(src, dilated.data(), w, h, ksize_w, ksize_h);
            van_herk_2d<false>(dilated.data(), dst, w, h, ksize_w, ksize_h);
            break;
        }
        case VanHerkMorphOp::Gradient: {
            std::vector<uint8_t> dilated(total);
            std::vector<uint8_t> eroded(total);
            van_herk_2d<true>(src, dilated.data(), w, h, ksize_w, ksize_h);
            van_herk_2d<false>(src, eroded.data(), w, h, ksize_w, ksize_h);
            for (int32_t i = 0; i < total; ++i) {
                dst[i] = static_cast<uint8_t>(dilated[i] - eroded[i]);
            }
            break;
        }
        case VanHerkMorphOp::TopHat: {
            std::vector<uint8_t> opened(total);
            morphology_ex_vanherk_o1(src, opened.data(), w, h, ksize_w, ksize_h, VanHerkMorphOp::Opening);
            for (int32_t i = 0; i < total; ++i) {
                dst[i] = static_cast<uint8_t>(std::max(0, static_cast<int>(src[i]) - static_cast<int>(opened[i])));
            }
            break;
        }
        case VanHerkMorphOp::BlackHat: {
            std::vector<uint8_t> closed(total);
            morphology_ex_vanherk_o1(src, closed.data(), w, h, ksize_w, ksize_h, VanHerkMorphOp::Closing);
            for (int32_t i = 0; i < total; ++i) {
                dst[i] = static_cast<uint8_t>(std::max(0, static_cast<int>(closed[i]) - static_cast<int>(src[i])));
            }
            break;
        }
    }
}

} // namespace stv::cv
