#pragma once

#include "stv/cv/types.hpp"
#include <vector>
#include <cstdint>
#include <cstddef>

namespace stv::cv {

struct ActiveContourParams {
    float alpha{0.01f};       // Elasticity / membrane energy (length penalty)
    float beta{0.05f};        // Rigidity / bending stiffness (curvature penalty)
    float gamma{1.0f};        // Viscosity damping / time step
    int32_t max_iterations{100};
    float convergence_eps{0.01f};
    bool closed{true};
};

class ActiveContourEngine {
public:
    /**
     * Active Contour (Snakes) energy minimization.
     * Deforms an initial contour towards high-gradient image edges using
     * semi-implicit Euler-Lagrange cyclic pentadiagonal matrix solver.
     *
     * @param image Input image (1-channel uint8 grayscale, or 3-channel BGR/RGB).
     * @param initial_contour Pointer to initial contour points.
     * @param count Number of vertices in initial contour (N >= 3).
     * @param params Elasticity, rigidity, damping, and iteration parameters.
     * @return Evolved contour points.
     */
    static std::vector<Point2f> evolve(
        ImageView<const uint8_t> image,
        const Point2f* initial_contour,
        size_t count,
        const ActiveContourParams& params = ActiveContourParams{}
    );
};

} // namespace stv::cv
