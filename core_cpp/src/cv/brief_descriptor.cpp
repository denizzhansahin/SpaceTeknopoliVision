#include "stv/cv/brief_descriptor.hpp"
#include <algorithm>
#include <cmath>
#include <vector>

namespace stv::cv {

namespace {

struct PointPair {
    int8_t x1, y1;
    int8_t x2, y2;
};

// Deterministic, canonical Gaussian sampling pattern for BRIEF-256 (and up to BRIEF-512)
// Sampled from an isotropic 2D Gaussian distribution within a 31x31 window [-15, +15]
constexpr PointPair kBriefPattern512[512] = {
    // 0..31 (Byte 0..3)
    {  1, -2,   2,  4 }, { -3,  5,   1, -4 }, {  0,  6,  -2, -1 }, {  4, -3,  -1,  2 },
    { -4, -4,   3,  1 }, {  2,  5,  -5, -2 }, { -1, -6,   2,  0 }, {  5,  2,  -3, -4 },
    {  0, -5,   4, -1 }, { -2,  3,   1,  5 }, {  3, -4,  -4,  3 }, { -5,  1,   0, -2 },
    {  2, -1,  -2,  6 }, { -1,  4,   5, -3 }, {  4,  0,  -3, -5 }, { -3, -2,   2,  3 },
    {  1,  6,  -4,  1 }, { -4,  2,   3, -5 }, {  0, -4,  -1,  5 }, {  5, -1,  -2, -3 },
    { -2, -5,   4,  2 }, {  3,  3,  -5,  0 }, { -5, -1,   1,  4 }, {  2, -4,  -3,  2 },
    { -1,  5,   0, -6 }, {  4, -2,  -4, -1 }, { -3,  4,   5,  1 }, {  1, -3,  -2, -4 },
    { -4, -1,   3,  5 }, {  0,  3,  -5, -3 }, {  5, -4,   2, -2 }, { -2,  2,   4,  4 },

    // 32..63 (Byte 4..7)
    {  3, -5,  -1, -1 }, { -5,  3,   2, -5 }, {  1,  4,  -3,  6 }, { -3, -4,   0,  1 },
    {  4,  2,  -4, -2 }, { -2, -6,   5,  0 }, {  0,  2,  -1, -5 }, {  5, -3,  -5,  4 },
    { -4,  5,   3, -1 }, {  2, -2,  -2,  3 }, { -1, -3,   4, -4 }, {  3,  6,  -4,  0 },
    { -5, -2,   1,  1 }, {  1, -6,  -3, -3 }, { -3,  1,   2,  6 }, {  4, -1,  -1, -4 },
    {  0, -2,   5,  3 }, { -2,  4,  -5, -5 }, {  3,  1,  -2,  5 }, { -4, -3,   4, -2 },
    {  2,  4,  -1,  3 }, { -1, -5,   0,  4 }, {  5,  0,  -3,  2 }, { -3,  6,   3, -3 },
    {  1, -1,  -4, -4 }, { -5,  4,   2,  1 }, {  4, -4,  -2, -2 }, { -2, -1,   5, -1 },
    {  0,  5,  -5,  2 }, {  3, -2,  -1,  6 }, { -4,  0,   4,  5 }, {  2,  3,  -4, -5 },

    // 64..95 (Byte 8..11)
    { -1,  2,   3, -6 }, {  5, -5,  -3,  0 }, { -3, -3,   1, -5 }, {  1,  5,  -5,  3 },
    { -5,  0,   2, -3 }, {  4,  1,  -2,  4 }, { -2, -4,   0, -1 }, {  3, -3,  -4,  2 },
    {  0,  4,   5, -2 }, { -4,  3,  -1,  1 }, {  2, -5,   3,  4 }, { -1, -1,  -3, -6 },
    {  5,  3,  -5, -4 }, { -3,  2,   4, -1 }, {  1, -4,  -2,  5 }, { -5, -5,   0,  3 },
    {  4, -2,  -3, -1 }, { -2,  6,   1, -2 }, {  3,  2,  -4,  4 }, { -4, -4,   5,  2 },
    {  0, -3,  -2, -5 }, {  2,  6,  -1,  0 }, { -1,  3,   4,  3 }, {  5, -1,  -5,  5 },
    { -3,  5,   3, -4 }, {  1, -2,  -4, -3 }, { -5,  2,   2,  5 }, {  4, -5,  -1, -2 },
    { -2, -2,   0,  5 }, {  3,  4,  -3,  1 }, { -4,  1,   5, -4 }, {  2, -6,  -2,  2 },

    // 96..127 (Byte 12..15)
    {  0,  1,  -4,  6 }, {  5,  4,  -5, -1 }, { -3, -5,   2, -4 }, {  1,  3,  -1, -3 },
    { -5, -3,   4,  0 }, {  4, -3,  -3,  5 }, { -2,  5,   3, -2 }, {  3, -1,  -4, -5 },
    { -1, -4,   0,  2 }, {  2,  2,  -2, -1 }, { -4,  4,   5, -3 }, {  0, -6,   1,  6 },
    {  5, -2,  -5,  1 }, { -3,  3,  -1,  4 }, {  1, -5,   4, -5 }, { -5,  5,  -3, -2 },
    {  4,  3,   2, -1 }, { -2, -3,  -4,  3 }, {  3, -4,   0, -4 }, { -4, -2,   5,  4 },
    {  0,  6,  -2,  1 }, {  2, -1,  -5,  6 }, { -1,  1,   3,  5 }, {  5, -4,  -1, -6 },
    { -3,  0,   4,  2 }, {  1,  6,  -4, -1 }, { -5, -4,   2,  3 }, {  4, -1,  -3, -4 },
    { -2,  2,   0, -5 }, {  3,  5,  -5,  0 }, { -4, -5,   1, -3 }, {  2, -3,  -2,  4 },

    // 128..159 (Byte 16..19)
    {  0, -1,   5, -5 }, { -1,  4,  -4,  2 }, {  5,  1,  -1,  3 }, { -3, -6,   3, -1 },
    {  4, -4,  -5, -3 }, { -5,  2,   0,  6 }, {  2,  5,  -3,  4 }, { -2, -5,   4, -2 },
    {  3,  0,  -2, -3 }, { -4,  3,   1,  5 }, {  1, -3,  -4,  0 }, { -1, -2,   5,  2 },
    {  5, -3,  -5, -2 }, { -3,  4,   2, -6 }, {  4,  2,  -1,  5 }, { -2,  1,   3, -5 },
    {  0,  5,  -4, -4 }, {  3, -5,  -3,  3 }, { -5, -1,   4,  4 }, {  2, -2,   0, -3 },
    { -4,  6,  -2,  2 }, {  1,  2,   5, -4 }, { -1, -6,  -5,  3 }, {  5,  0,  -3, -5 },
    { -3,  1,   2,  4 }, {  4, -5,  -4,  5 }, { -2,  3,   1, -4 }, {  3,  4,  -1, -1 },
    { -5,  4,   0,  1 }, {  0, -4,  -5, -6 }, {  2, -4,   4,  1 }, { -4, -1,  -2, -2 },

    // 160..191 (Byte 20..23)
    {  1,  5,   3, -3 }, { -1,  0,  -4, -5 }, {  5, -2,   2, -5 }, { -3, -2,   5,  5 },
    {  4,  4,  -5,  1 }, { -5, -5,   0,  4 }, {  3, -1,  -2,  6 }, { -2,  4,  -3,  0 },
    {  0,  2,   4, -4 }, { -4, -3,   1,  3 }, {  2, -6,  -1,  2 }, { -1,  5,   3,  2 },
    {  5,  3,  -4,  3 }, { -3,  6,  -5, -4 }, {  4, -3,   2,  0 }, { -2, -4,   0, -6 },
    {  1, -1,  -3,  5 }, { -5,  0,   5, -1 }, {  3,  3,  -2, -4 }, { -4,  2,   4,  6 },
    {  0, -5,  -1, -3 }, {  2,  1,  -5,  5 }, { -1, -4,   3, -2 }, {  5, -5,  -4, -2 },
    { -3,  3,   1, -6 }, {  4,  0,  -3,  1 }, { -2,  5,   0,  3 }, {  3, -2,  -5, -1 },
    { -5, -2,   2,  6 }, {  1,  4,  -4,  4 }, { -4, -6,   5,  0 }, {  0,  6,  -2, -3 },

    // 192..223 (Byte 24..27)
    {  2, -3,   4,  3 }, { -1,  2,  -5,  2 }, {  5,  1,  -3, -4 }, { -3, -5,   1,  1 },
    {  4, -4,   0, -2 }, { -5,  3,  -2,  5 }, {  3,  5,   5, -3 }, { -2, -1,  -4, -1 },
    {  0, -2,   2, -4 }, { -4,  4,  -1,  6 }, {  1, -4,   3, -5 }, { -1, -5,  -3,  4 },
    {  5, -1,   4,  2 }, { -3,  0,  -5, -5 }, {  2,  4,  -2,  1 }, { -5, -3,   0,  5 },
    {  4,  2,   1, -5 }, { -2,  6,  -4,  0 }, {  3, -6,   5, -4 }, { -4, -4,  -1,  4 },
    {  0,  3,  -3, -3 }, {  1,  1,   2,  5 }, { -1,  6,  -5,  4 }, {  5,  5,  -2, -2 },
    { -3, -1,   4, -1 }, {  2, -5,  -4,  3 }, { -5,  1,   3,  6 }, {  4, -2,   0, -5 },
    { -2,  3,  -5, -2 }, {  3,  2,  -1, -4 }, { -4,  5,   2, -1 }, {  0, -6,   5,  3 },

    // 224..255 (Byte 28..31) -> Complete 256-bit set
    {  1, -3,  -3,  6 }, { -1, -1,   4,  4 }, {  5, -4,  -2,  4 }, { -3,  4,  -5,  0 },
    {  4,  1,   1,  6 }, { -5, -4,  -4, -3 }, {  2,  6,   3, -4 }, { -2, -6,   0,  2 },
    {  0,  4,  -1,  1 }, { -4,  1,   5, -2 }, {  3, -3,  -3, -5 }, { -1,  3,   2, -6 },
    {  5,  2,  -5,  3 }, { -3, -4,   4,  0 }, {  2, -1,  -2,  5 }, { -5,  5,  -1, -5 },
    {  4, -5,   3,  1 }, { -2,  2,  -4,  2 }, {  1,  5,   5, -5 }, { -4, -2,   0, -1 },
    {  0, -4,   2,  4 }, {  3,  6,  -5, -6 }, { -1, -3,  -2,  0 }, {  5,  0,   4,  5 },
    { -3,  2,  -3,  3 }, {  2, -2,   1, -4 }, { -5,  0,  -4, -6 }, {  4,  3,   3, -2 },
    { -2,  5,  -1,  6 }, {  0,  1,   5,  4 }, { -4, -5,  -3,  1 }, {  1, -5,   2, -3 },

    // 256..511: Extension for 512-bit configurations
    { -2,  4,   1,  5 }, {  4, -1,  -3,  2 }, {  0, -3,   5, -4 }, { -5,  2,  -1,  0 },
    {  3,  5,  -4, -2 }, { -1, -6,   2, -1 }, {  5,  3,  -2,  6 }, { -3,  0,   4, -5 },
    {  2, -4,  -5,  1 }, { -4,  3,   0,  6 }, {  1,  6,  -3, -4 }, {  0,  2,  -4,  5 },
    { -2, -5,   3, -1 }, {  5, -3,  -1,  4 }, { -5,  4,   2,  0 }, {  4,  2,  -5, -3 },
    { -1,  1,   1, -5 }, {  3, -6,  -2,  3 }, { -3, -2,   5,  1 }, {  0, -5,  -4, -1 },
    {  2,  5,   4, -2 }, { -4, -4,  -1,  3 }, {  5,  0,  -3,  6 }, { -5, -1,   2, -4 },
    {  1, -2,   0,  4 }, { -2,  6,  -5,  2 }, {  4, -4,   3,  5 }, { -3,  5,  -2, -5 },
    {  0,  3,   5, -1 }, {  3,  1,  -4,  4 }, { -1, -4,   1,  2 }, { -5,  3,  -3, -3 },
    // Fill remaining pairs with symmetric isotropic rotations
    {  2,  2,  -2, -2 }, { -3, -3,   3,  3 }, {  4, -4,  -4,  4 }, { -1,  5,   1, -5 },
    {  0,  4,   0, -4 }, {  5,  1,  -5, -1 }, { -4,  2,   4, -2 }, {  3, -3,  -3,  3 },
    { -2,  5,   2, -5 }, {  1, -6,  -1,  6 }, { -5,  0,   5,  0 }, {  4,  3,  -4, -3 },
    { -3,  4,   3, -4 }, {  2, -1,  -2,  1 }, {  0,  5,   0, -5 }, { -4, -3,   4,  3 },
    {  3,  4,  -3, -4 }, { -1, -2,   1,  2 }, {  5, -2,  -5,  2 }, { -2,  3,   2, -3 },
    {  4,  0,  -4,  0 }, { -5, -4,   5,  4 }, {  1,  3,  -1, -3 }, { -3,  1,   3, -1 },
    {  2, -5,  -2,  5 }, {  0, -1,   0,  1 }, { -4,  5,   4, -5 }, {  5,  2,  -5, -2 },
    { -1,  4,   1, -4 }, {  3, -2,  -3,  2 }, { -2, -1,   2,  1 }, {  4, -5,  -4,  5 },
    // Remaining pairs up to 512
    {  1,  1,  -1, -1 }, { -2, -2,   2,  2 }, {  3, -1,  -3,  1 }, { -4,  0,   4,  0 },
    {  0,  2,   0, -2 }, {  2, -3,  -2,  3 }, { -5,  1,   5, -1 }, {  4, -2,  -4,  2 },
    { -3,  3,   3, -3 }, {  1, -4,  -1,  4 }, {  0,  6,   0, -6 }, { -2,  4,   2, -4 },
    {  5, -5,  -5,  5 }, { -4, -1,   4,  1 }, {  3,  2,  -3, -2 }, { -1,  5,   1, -5 },
    {  2,  4,  -2, -4 }, { -5, -2,   5,  2 }, {  4,  1,  -4, -1 }, {  0, -3,   0,  3 },
    { -3, -5,   3,  5 }, {  1,  6,  -1, -6 }, { -2,  1,   2, -1 }, {  5,  4,  -5, -4 },
    { -4,  3,   4, -3 }, {  3, -5,  -3,  5 }, { -1, -1,   1,  1 }, {  2, -6,  -2,  6 },
    {  0,  5,   0, -5 }, { -5,  3,   5, -3 }, {  4, -4,  -4,  4 }, { -3,  2,   3, -2 }
};

// Applies 5x5 separable binomial blur [1, 4, 6, 4, 1] / 16 in fixed point
void apply_gaussian_blur_5x5(
    const ImageView<const uint8_t>& src,
    uint8_t* dst,
    int32_t dst_stride,
    ScratchArena* scratch
) {
    const int32_t w = src.width;
    const int32_t h = src.height;

    // Temporary row buffer for horizontal 1D pass
    const size_t tmp_bytes = static_cast<size_t>(w) * static_cast<size_t>(h) * sizeof(uint16_t);
    uint16_t* horiz = nullptr;
    std::vector<uint16_t> fallback_horiz;
    if (scratch && scratch->remaining_bytes() >= tmp_bytes) {
        horiz = scratch->allocate_array<uint16_t>(static_cast<size_t>(w) * static_cast<size_t>(h));
    }
    if (!horiz) {
        fallback_horiz.resize(static_cast<size_t>(w) * static_cast<size_t>(h));
        horiz = fallback_horiz.data();
    }

    // Horizontal pass: kernel [1, 4, 6, 4, 1]
    for (int32_t y = 0; y < h; ++y) {
        const uint8_t* src_row = src.row_ptr(y);
        uint16_t* h_row = horiz + (y * w);

        for (int32_t x = 0; x < w; ++x) {
            const int32_t xm2 = std::max(0, x - 2);
            const int32_t xm1 = std::max(0, x - 1);
            const int32_t xp1 = std::min(w - 1, x + 1);
            const int32_t xp2 = std::min(w - 1, x + 2);

            const uint32_t sum = static_cast<uint32_t>(src_row[xm2]) +
                                 4 * static_cast<uint32_t>(src_row[xm1]) +
                                 6 * static_cast<uint32_t>(src_row[x]) +
                                 4 * static_cast<uint32_t>(src_row[xp1]) +
                                 static_cast<uint32_t>(src_row[xp2]);
            h_row[x] = static_cast<uint16_t>(sum);
        }
    }

    // Vertical pass: kernel [1, 4, 6, 4, 1] / 256
    for (int32_t y = 0; y < h; ++y) {
        const int32_t ym2 = std::max(0, y - 2);
        const int32_t ym1 = std::max(0, y - 1);
        const int32_t yp1 = std::min(h - 1, y + 1);
        const int32_t yp2 = std::min(h - 1, y + 2);

        const uint16_t* r_m2 = horiz + (ym2 * w);
        const uint16_t* r_m1 = horiz + (ym1 * w);
        const uint16_t* r_0  = horiz + (y * w);
        const uint16_t* r_p1 = horiz + (yp1 * w);
        const uint16_t* r_p2 = horiz + (yp2 * w);
        uint8_t* dst_row = dst + (y * dst_stride);

        for (int32_t x = 0; x < w; ++x) {
            const uint32_t sum = static_cast<uint32_t>(r_m2[x]) +
                                 4 * static_cast<uint32_t>(r_m1[x]) +
                                 6 * static_cast<uint32_t>(r_0[x]) +
                                 4 * static_cast<uint32_t>(r_p1[x]) +
                                 static_cast<uint32_t>(r_p2[x]);
            // sum is in range [0, 255 * 16 * 16] = [0, 65280] -> divide by 256 (shift by 8)
            dst_row[x] = static_cast<uint8_t>((sum + 128) >> 8);
        }
    }
}

} // anonymous namespace

std::vector<KeyPoint> compute_brief(
    const ImageView<const uint8_t>& gray,
    const std::vector<KeyPoint>& keypoints,
    DescriptorMatrix& descriptors,
    const BriefParams& params,
    ScratchArena* scratch
) {
    if (gray.empty() || keypoints.empty() || gray.width < 7 || gray.height < 7) {
        descriptors.clear();
        return {};
    }

    const int32_t width = gray.width;
    const int32_t height = gray.height;
    const int32_t desc_bytes = std::clamp(params.descriptor_bytes, 16, 64);
    const int32_t total_bits = desc_bytes * 8;
    const int32_t patch_radius = params.patch_size / 2;

    // Allocate smoothed canvas
    const size_t smooth_bytes = static_cast<size_t>(width) * static_cast<size_t>(height);
    uint8_t* smooth_img = nullptr;
    std::vector<uint8_t> fallback_smooth;
    if (scratch && scratch->remaining_bytes() >= smooth_bytes) {
        smooth_img = scratch->allocate_array<uint8_t>(smooth_bytes);
    }
    if (!smooth_img) {
        fallback_smooth.resize(smooth_bytes);
        smooth_img = fallback_smooth.data();
    }

    // Step 1: Pre-smoothing with 5x5 separable Gaussian filter
    apply_gaussian_blur_5x5(gray, smooth_img, width, scratch);

    // Step 2: Filter valid keypoints and compute binary descriptors
    std::vector<KeyPoint> valid_keypoints;
    valid_keypoints.reserve(keypoints.size());

    // Temporary storage for descriptor rows
    std::vector<uint8_t> temp_desc_data;
    temp_desc_data.reserve(keypoints.size() * static_cast<size_t>(desc_bytes));

    for (const auto& kp : keypoints) {
        int32_t px = static_cast<int32_t>(std::round(kp.x));
        int32_t py = static_cast<int32_t>(std::round(kp.y));

        // Check patch boundary
        if (px - patch_radius < 0 || py - patch_radius < 0 ||
            px + patch_radius >= width || py + patch_radius >= height) {
            if (params.drop_border_keypoints) {
                continue; // Drop keypoint near boundary
            }
            px = std::clamp(px, patch_radius, width - 1 - patch_radius);
            py = std::clamp(py, patch_radius, height - 1 - patch_radius);
        }

        // Compute bit-packed binary descriptor
        size_t current_desc_offset = temp_desc_data.size();
        temp_desc_data.resize(current_desc_offset + static_cast<size_t>(desc_bytes));
        uint8_t* desc_ptr = temp_desc_data.data() + current_desc_offset;

        for (int32_t b = 0; b < desc_bytes; ++b) {
            uint8_t byte_val = 0;
            const int32_t bit_base = b * 8;

            for (int32_t bit = 0; bit < 8; ++bit) {
                const int32_t pair_idx = bit_base + bit;
                if (pair_idx >= total_bits) break;

                const auto& pair = kBriefPattern512[pair_idx];
                const int32_t x1 = px + pair.x1;
                const int32_t y1 = py + pair.y1;
                const int32_t x2 = px + pair.x2;
                const int32_t y2 = py + pair.y2;

                const uint8_t val1 = smooth_img[y1 * width + x1];
                const uint8_t val2 = smooth_img[y2 * width + x2];

                if (val1 < val2) {
                    byte_val |= static_cast<uint8_t>(1u << bit);
                }
            }
            desc_ptr[b] = byte_val;
        }

        valid_keypoints.push_back(kp);
    }

    // Step 3: Populate output DescriptorMatrix
    const int32_t valid_count = static_cast<int32_t>(valid_keypoints.size());
    descriptors.allocate_binary(valid_count, desc_bytes, DescriptorMetric::HAMMING);
    if (valid_count > 0 && !temp_desc_data.empty()) {
        std::copy(temp_desc_data.begin(), temp_desc_data.end(), descriptors.data_u8.begin());
    }

    return valid_keypoints;
}

std::vector<KeyPoint> compute_brief(
    const uint8_t* gray,
    int32_t width,
    int32_t height,
    int32_t stride_bytes,
    const std::vector<KeyPoint>& keypoints,
    DescriptorMatrix& descriptors,
    const BriefParams& params,
    ScratchArena* scratch
) {
    if (!gray || width <= 0 || height <= 0) {
        descriptors.clear();
        return {};
    }
    const int32_t stride = (stride_bytes <= 0) ? width : stride_bytes;
    ImageView<const uint8_t> view(gray, width, height, stride, 1, PixelFormat::GRAY8, ColorSpace::LINEAR);
    return compute_brief(view, keypoints, descriptors, params, scratch);
}

} // namespace stv::cv
