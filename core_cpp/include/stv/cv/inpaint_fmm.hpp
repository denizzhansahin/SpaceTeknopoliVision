#pragma once

#include "stv/cv/types.hpp"
#include <cstdint>
#include <cstddef>

namespace stv::cv {

struct FmmInpaintParams {
    float inpaint_radius{3.0f};
    bool use_level_set_weight{true};
};

class FmmInpainter {
public:
    /**
     * Fast Marching Method (FMM) based Image Inpainting.
     * Solves the Eikonal equation |grad T| = 1 to propagate boundary values into the mask hole
     * using Telea's direction, distance, and level-set weighted color reconstruction.
     *
     * @param src Source image view (1-channel or 3-channel uint8).
     * @param mask Binary mask view (1-channel uint8: >0 indicates damaged hole to be inpainted).
     * @param dst Destination image view (same dimensions and channel count as src).
     * @param params Inpainting tuning parameters.
     * @return true on success, false if dimensions mismatch or invalid views.
     */
    static bool inpaint(
        ImageView<const uint8_t> src,
        ImageView<const uint8_t> mask,
        ImageView<uint8_t> dst,
        const FmmInpaintParams& params = FmmInpaintParams{}
    );
};

} // namespace stv::cv
