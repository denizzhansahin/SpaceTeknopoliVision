#pragma once

#include "stv/cv/types.hpp"
#include <vector>
#include <cstdint>
#include <cstddef>

namespace stv::cv {

/**
 * Configuration parameters for the Integral Histogram engine.
 */
struct IntegralHistogramParams {
    int32_t num_bins{16};          // Number of quantized histogram bins (default 16, typically 8..64)
};

/**
 * High-performance 2D Integral Histogram engine.
 * Enables arbitrary rectangular region histogram queries in O(B) time,
 * completely independent of the spatial bounding box area.
 */
class IntegralHistogram {
public:
    IntegralHistogram() = default;
    ~IntegralHistogram() = default;

    // Disallow accidental heavy copies; allow move
    IntegralHistogram(const IntegralHistogram&) = delete;
    IntegralHistogram& operator=(const IntegralHistogram&) = delete;
    IntegralHistogram(IntegralHistogram&&) noexcept = default;
    IntegralHistogram& operator=(IntegralHistogram&&) noexcept = default;

    /**
     * Builds the integral histogram from an 8-bit grayscale image.
     * Uniformly quantizes pixel intensities in [0, 255] into num_bins discrete intervals.
     */
    void build_from_gray(
        const uint8_t* gray,
        int32_t width,
        int32_t height,
        int32_t num_bins = 16
    );

    /**
     * Builds the integral histogram from a pre-quantized bin map (values in [0, num_bins - 1]).
     */
    void build_from_bins(
        const uint8_t* bin_map,
        int32_t width,
        int32_t height,
        int32_t num_bins
    );

    /**
     * Queries the raw histogram counts for an arbitrary rectangular ROI [x1, x2] x [y1, y2] (inclusive).
     * Computational complexity: O(B), independent of box size.
     */
    [[nodiscard]] std::vector<uint32_t> query_counts(
        int32_t x1,
        int32_t y1,
        int32_t x2,
        int32_t y2
    ) const;

    /**
     * Queries the L1-normalized probability histogram for an arbitrary rectangular ROI (sums to 1.0).
     */
    [[nodiscard]] std::vector<float> query_normalized(
        int32_t x1,
        int32_t y1,
        int32_t x2,
        int32_t y2
    ) const;

    /**
     * O(1) single-bin frequency query in rectangular ROI [x1, x2] x [y1, y2].
     */
    [[nodiscard]] uint32_t query_bin(
        int32_t bin_idx,
        int32_t x1,
        int32_t y1,
        int32_t x2,
        int32_t y2
    ) const;

    /**
     * Resets and frees internal cumulative table buffers.
     */
    void reset() noexcept;

    [[nodiscard]] size_t memory_bytes() const noexcept;
    [[nodiscard]] bool is_built() const noexcept { return built_; }
    [[nodiscard]] int32_t width() const noexcept { return width_; }
    [[nodiscard]] int32_t height() const noexcept { return height_; }
    [[nodiscard]] int32_t num_bins() const noexcept { return num_bins_; }

private:
    int32_t width_{0};
    int32_t height_{0};
    int32_t num_bins_{0};
    bool built_{false};

    // Stored as num_bins planes, each of size (height + 1) * (width + 1)
    // Index: (k * (height + 1) + y) * (width + 1) + x
    std::vector<uint32_t> table_;
};

} // namespace stv::cv
