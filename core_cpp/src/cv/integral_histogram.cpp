#include "stv/cv/integral_histogram.hpp"
#include <algorithm>
#include <cstring>

namespace stv::cv {

void IntegralHistogram::reset() noexcept {
    width_ = 0;
    height_ = 0;
    num_bins_ = 0;
    built_ = false;
    table_.clear();
    table_.shrink_to_fit();
}

size_t IntegralHistogram::memory_bytes() const noexcept {
    return sizeof(*this) + (table_.capacity() * sizeof(uint32_t));
}

void IntegralHistogram::build_from_bins(
    const uint8_t* bin_map,
    int32_t width,
    int32_t height,
    int32_t num_bins
) {
    if (!bin_map || width <= 0 || height <= 0 || num_bins <= 0) {
        reset();
        return;
    }

    width_ = width;
    height_ = height;
    num_bins_ = num_bins;

    const size_t plane_w = static_cast<size_t>(width) + 1;
    const size_t plane_h = static_cast<size_t>(height) + 1;
    const size_t plane_size = plane_w * plane_h;
    const size_t total_elements = plane_size * static_cast<size_t>(num_bins);

    table_.assign(total_elements, 0);

    // Step 1: Mark indicators in table
    for (int32_t y = 0; y < height; ++y) {
        for (int32_t x = 0; x < width; ++x) {
            const uint8_t b = std::min(static_cast<uint8_t>(num_bins - 1), bin_map[y * width + x]);
            const size_t offset = (static_cast<size_t>(b) * plane_size) +
                                  (static_cast<size_t>(y + 1) * plane_w) + (x + 1);
            table_[offset] = 1;
        }
    }

    // Step 2: Compute 2D prefix sums for each bin plane independently
    for (int32_t k = 0; k < num_bins; ++k) {
        uint32_t* plane = table_.data() + (static_cast<size_t>(k) * plane_size);

        for (int32_t y = 1; y <= height; ++y) {
            uint32_t row_acc = 0;
            const size_t row_curr = static_cast<size_t>(y) * plane_w;
            const size_t row_prev = static_cast<size_t>(y - 1) * plane_w;

            for (int32_t x = 1; x <= width; ++x) {
                row_acc += plane[row_curr + x];
                plane[row_curr + x] = plane[row_prev + x] + row_acc;
            }
        }
    }

    built_ = true;
}

void IntegralHistogram::build_from_gray(
    const uint8_t* gray,
    int32_t width,
    int32_t height,
    int32_t num_bins
) {
    if (!gray || width <= 0 || height <= 0 || num_bins <= 0) {
        reset();
        return;
    }

    const size_t total_pix = static_cast<size_t>(width) * height;
    std::vector<uint8_t> quantized_bins(total_pix);

    for (size_t i = 0; i < total_pix; ++i) {
        const int32_t b = (static_cast<int32_t>(gray[i]) * num_bins) / 256;
        quantized_bins[i] = static_cast<uint8_t>(std::clamp(b, 0, num_bins - 1));
    }

    build_from_bins(quantized_bins.data(), width, height, num_bins);
}

uint32_t IntegralHistogram::query_bin(
    int32_t bin_idx,
    int32_t x1,
    int32_t y1,
    int32_t x2,
    int32_t y2
) const {
    if (!built_ || bin_idx < 0 || bin_idx >= num_bins_) return 0;

    const int32_t rx1 = std::max(0, std::min(x1, x2));
    const int32_t rx2 = std::min(width_ - 1, std::max(x1, x2));
    const int32_t ry1 = std::max(0, std::min(y1, y2));
    const int32_t ry2 = std::min(height_ - 1, std::max(y1, y2));

    if (rx1 > rx2 || ry1 > ry2) return 0;

    const size_t plane_w = static_cast<size_t>(width_) + 1;
    const size_t plane_h = static_cast<size_t>(height_) + 1;
    const size_t plane_size = plane_w * plane_h;
    const uint32_t* plane = table_.data() + (static_cast<size_t>(bin_idx) * plane_size);

    const size_t tl = static_cast<size_t>(ry1) * plane_w + rx1;
    const size_t tr = static_cast<size_t>(ry1) * plane_w + (rx2 + 1);
    const size_t bl = static_cast<size_t>(ry2 + 1) * plane_w + rx1;
    const size_t br = static_cast<size_t>(ry2 + 1) * plane_w + (rx2 + 1);

    return (plane[br] - plane[tr] - plane[bl] + plane[tl]);
}

std::vector<uint32_t> IntegralHistogram::query_counts(
    int32_t x1,
    int32_t y1,
    int32_t x2,
    int32_t y2
) const {
    if (!built_) return {};

    std::vector<uint32_t> counts(num_bins_, 0);
    const int32_t rx1 = std::max(0, std::min(x1, x2));
    const int32_t rx2 = std::min(width_ - 1, std::max(x1, x2));
    const int32_t ry1 = std::max(0, std::min(y1, y2));
    const int32_t ry2 = std::min(height_ - 1, std::max(y1, y2));

    if (rx1 > rx2 || ry1 > ry2) return counts;

    const size_t plane_w = static_cast<size_t>(width_) + 1;
    const size_t plane_h = static_cast<size_t>(height_) + 1;
    const size_t plane_size = plane_w * plane_h;

    const size_t tl = static_cast<size_t>(ry1) * plane_w + rx1;
    const size_t tr = static_cast<size_t>(ry1) * plane_w + (rx2 + 1);
    const size_t bl = static_cast<size_t>(ry2 + 1) * plane_w + rx1;
    const size_t br = static_cast<size_t>(ry2 + 1) * plane_w + (rx2 + 1);

    for (int32_t k = 0; k < num_bins_; ++k) {
        const uint32_t* plane = table_.data() + (static_cast<size_t>(k) * plane_size);
        counts[k] = plane[br] - plane[tr] - plane[bl] + plane[tl];
    }

    return counts;
}

std::vector<float> IntegralHistogram::query_normalized(
    int32_t x1,
    int32_t y1,
    int32_t x2,
    int32_t y2
) const {
    const std::vector<uint32_t> counts = query_counts(x1, y1, x2, y2);
    if (counts.empty()) return {};

    uint64_t total = 0;
    for (uint32_t c : counts) total += c;

    std::vector<float> norm(counts.size(), 0.0f);
    if (total == 0) return norm;

    const float inv_total = 1.0f / static_cast<float>(total);
    for (size_t k = 0; k < counts.size(); ++k) {
        norm[k] = static_cast<float>(counts[k]) * inv_total;
    }
    return norm;
}

} // namespace stv::cv
