#pragma once

#include "stv/cv/types.hpp"
#include <vector>
#include <cstdint>

namespace stv::cv {

/**
 * 4-class pixel mask semantics for GrabCut interactive segmentation.
 */
enum class GrabCutMaskClass : uint8_t {
    DEFINITE_BG = 0,    // Hard background (cannot be changed by min-cut)
    DEFINITE_FG = 1,    // Hard foreground (cannot be changed by min-cut)
    PROBABLE_BG = 2,    // Soft/initial background (optimizable)
    PROBABLE_FG = 3     // Soft/initial foreground (optimizable)
};

/**
 * Configuration parameters for GrabCut energy minimization.
 */
struct GrabCutParams {
    int32_t num_gmm_components{5};     // Number of Gaussians in FG and BG GMMs (default 5)
    float lambda{50.0f};               // Pairwise smoothness weight
    int32_t iterations{3};             // Number of alternating optimization steps
    float margin_eps{1e-4f};           // Covariance regularization epsilon
};

/**
 * Bounding box region of interest.
 */
struct RectROI {
    int32_t x{0};
    int32_t y{0};
    int32_t width{0};
    int32_t height{0};
};

/**
 * Encapsulates the GrabCut output segmentation mask.
 */
struct GrabCutResult {
    std::vector<uint8_t> mask;         // (H x W) uint8 containing GrabCutMaskClass values (0, 1, 2, 3)
    int32_t width{0};
    int32_t height{0};
};

/**
 * Performs foreground/background segmentation using iterative GMM color modeling
 * and exact Min-Cut / Max-Flow graph energy minimization.
 *
 * Parameters:
 *   rgb: Interleaved (H x W x 3) uint8 RGB image buffer.
 *   width: Image width in pixels.
 *   height: Image height in pixels.
 *   roi: Bounding box enclosing the foreground object.
 *   params: Iteration counts and energy weights.
 *   initial_mask: Optional pre-existing mask (allows brush stroke refinement).
 *   scratch: Optional linear scratch arena.
 *
 * Returns:
 *   GrabCutResult with refined 4-class segmentation mask.
 */
GrabCutResult segment_grabcut(
    const uint8_t* rgb,
    int32_t width,
    int32_t height,
    const RectROI& roi,
    const GrabCutParams& params = {},
    const uint8_t* initial_mask = nullptr,
    ScratchArena* scratch = nullptr
);

} // namespace stv::cv
