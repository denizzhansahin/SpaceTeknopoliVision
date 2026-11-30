#pragma once

#include "stv/cv/types.hpp"
#include <cstdint>
#include <cstddef>

namespace stv::cv {

struct NavierStokesInpaintParams {
    float inpaint_radius{3.0f};
    int32_t iterations{10};
    float dt{0.1f};
    float nu{0.1f};
    int32_t sor_iterations{20};
    float sor_omega{1.5f};
};

class NavierStokesInpainter {
public:
    /**
     * Navier-Stokes inspired PDE Image Inpainting.
     * Transports image vorticity w = Delta I along isophote lines v = grad^perp I
     * and inverts the Laplacian using Red-Black SOR inside the inpainting domain.
     *
     * @param src Source image view (1-channel or 3-channel uint8).
     * @param mask Binary mask view (1-channel uint8: >0 indicates damaged hole to be inpainted).
     * @param dst Destination image view (same dimensions and channel count as src).
     * @param params PDE parameters and solver controls.
     * @return true on success, false on invalid arguments.
     */
    static bool inpaint(
        ImageView<const uint8_t> src,
        ImageView<const uint8_t> mask,
        ImageView<uint8_t> dst,
        const NavierStokesInpaintParams& params = NavierStokesInpaintParams{}
    );
};

} // namespace stv::cv
