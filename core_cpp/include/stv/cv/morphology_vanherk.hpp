#pragma once

#include <cstdint>
#include <cstddef>

namespace stv::cv {

enum class VanHerkMorphOp {
    Erosion,
    Dilation,
    Opening,
    Closing,
    Gradient,
    TopHat,
    BlackHat
};

/**
 * Van Herk / Gil-Werman O(1) Lattice Morphology.
 * Performs grayscale/binary morphology with only 2 comparisons per pixel,
 * completely independent of kernel size (ksize_w, ksize_h).
 */
void morphology_ex_vanherk_o1(const uint8_t* src, uint8_t* dst,
                              int32_t w, int32_t h,
                              int32_t ksize_w, int32_t ksize_h,
                              VanHerkMorphOp op) noexcept;

} // namespace stv::cv
