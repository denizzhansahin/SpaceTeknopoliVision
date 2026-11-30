#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include "stv/core/status.hpp"
#include "stv/core/allocator.hpp"

namespace stv::security {

#pragma pack(push, 1)
struct STVBinaryPacketHeader {
    uint32_t magic{0x5354564D};   // 'STVM'
    uint16_t version_major{1};
    uint16_t version_minor{0};
    uint32_t flags{0};
    uint64_t payload_size{0};
    uint64_t timestamp_ns{0};
    uint32_t checksum_crc32{0};
};
#pragma pack(pop)

static_assert(sizeof(STVBinaryPacketHeader) == 32, "STVBinaryPacketHeader must be exactly 32 bytes");

enum class MutationType {
    BIT_FLIP,
    TRUNCATION,
    OVERSIZED_LENGTH,
    CORRUPTED_MAGIC,
    UNSUPPORTED_VERSION,
    NAN_INF_FLOATS
};

class ParserFuzzer {
public:
    static constexpr uint32_t EXPECTED_MAGIC = 0x5354564D;
    static constexpr uint64_t MAX_ALLOWED_PAYLOAD = 1024ULL * 1024ULL * 1024ULL; // 1 GB ceiling

    /**
     * @brief Strictly parses and validates binary packet header.
     * Guaranteed zero-crash on arbitrary untrusted buffer data.
     */
    static core::STVStatus validate_packet_header(const uint8_t* buffer, size_t buffer_len) noexcept {
        if (buffer == nullptr) {
            return core::STVStatus::InvalidArgument("Null buffer provided");
        }

        if (buffer_len < sizeof(STVBinaryPacketHeader)) {
            return core::STVStatus(core::StatusCode::kIoError, "Truncated buffer: smaller than header size");
        }

        STVBinaryPacketHeader hdr;
        std::memcpy(&hdr, buffer, sizeof(STVBinaryPacketHeader));

        if (hdr.magic != EXPECTED_MAGIC) {
            return core::STVStatus::InvalidArgument("Invalid magic bytes: rejected untrusted format");
        }

        if (hdr.version_major != 1) {
            return core::STVStatus(core::StatusCode::kUnsupportedOperation, "Unsupported format version");
        }

        if (hdr.payload_size > MAX_ALLOWED_PAYLOAD) {
            return core::STVStatus::InvalidArgument("Payload length field exceeds safe memory ceiling");
        }

        if (buffer_len < sizeof(STVBinaryPacketHeader) + hdr.payload_size) {
            return core::STVStatus(core::StatusCode::kIoError, "Buffer smaller than declared payload size");
        }

        return core::STVStatus::Ok();
    }

    /**
     * @brief Strictly validates tensor descriptor for rank, dimension extents and overflow.
     */
    static core::STVStatus validate_tensor_descriptor(
        const std::vector<int64_t>& shape,
        const std::vector<int64_t>& strides = {},
        size_t dtype_size = 4
    ) noexcept {
        if (shape.size() > 8) {
            return core::STVStatus(core::StatusCode::kInvalidArgument, "Rank exceeds maximum allowed (8)");
        }
        int64_t numel = 1;
        for (size_t i = 0; i < shape.size(); ++i) {
            if (shape[i] < 0) {
                return core::STVStatus(core::StatusCode::kInvalidArgument, "Negative dimension extent rejected");
            }
            if (shape[i] == 0) {
                numel = 0;
            } else if (numel > 0) {
                if (numel > std::numeric_limits<int64_t>::max() / shape[i]) {
                    return core::STVStatus(core::StatusCode::kInvalidArgument, "Tensor element count overflows int64");
                }
                numel *= shape[i];
            }
        }
        if (numel > 0 && dtype_size > 0) {
            if (static_cast<uint64_t>(numel) > core::STVAllocator::kMaxSafeAllocation / dtype_size) {
                return core::STVStatus(core::StatusCode::kOutOfMemory, "Tensor byte size exceeds memory ceiling");
            }
        }
        if (!strides.empty() && strides.size() != shape.size()) {
            return core::STVStatus(core::StatusCode::kShapeMismatch, "Stride rank mismatch");
        }
        return core::STVStatus::Ok();
    }

    /**
     * @brief Strictly validates ImageView descriptor against negative extents and overlapping strides.
     */
    static core::STVStatus validate_image_descriptor(
        int32_t width,
        int32_t height,
        int32_t stride_bytes,
        int32_t channels,
        size_t elem_size = 1
    ) noexcept {
        if (width < 0 || height < 0) {
            return core::STVStatus(core::StatusCode::kInvalidArgument, "Negative image dimensions rejected");
        }
        if (channels <= 0 || channels > 1024) {
            return core::STVStatus(core::StatusCode::kInvalidArgument, "Invalid channel count");
        }
        if (width == 0 || height == 0) {
            return core::STVStatus::Ok(); // Safe empty image
        }
        int64_t min_row_bytes = static_cast<int64_t>(width) * channels * static_cast<int64_t>(elem_size);
        if (static_cast<int64_t>(stride_bytes) < min_row_bytes) {
            return core::STVStatus(core::StatusCode::kInvalidArgument, "Stride is smaller than row width (overlapping)");
        }
        if (static_cast<int64_t>(height - 1) * stride_bytes < 0) {
            return core::STVStatus(core::StatusCode::kInvalidArgument, "Stride height product overflow");
        }
        return core::STVStatus::Ok();
    }

    /**
     * @brief Generates mutated test buffer for fuzz testing.
     */
    static std::vector<uint8_t> mutate(const std::vector<uint8_t>& base, MutationType type, uint32_t seed = 42) {
        std::vector<uint8_t> out = base;
        if (out.size() < sizeof(STVBinaryPacketHeader)) {
            out.resize(sizeof(STVBinaryPacketHeader), 0);
        }

        switch (type) {
            case MutationType::TRUNCATION:
                out.resize(sizeof(STVBinaryPacketHeader) / 2);
                break;

            case MutationType::CORRUPTED_MAGIC:
                out[0] = 0xDE;
                out[1] = 0xAD;
                out[2] = 0xBE;
                out[3] = 0xEF;
                break;

            case MutationType::UNSUPPORTED_VERSION: {
                uint16_t bad_ver = 999;
                std::memcpy(&out[4], &bad_ver, 2);
                break;
            }

            case MutationType::OVERSIZED_LENGTH: {
                uint64_t huge_len = 0xFFFFFFFFFFFFFFFFULL;
                std::memcpy(&out[8], &huge_len, 8);
                break;
            }

            case MutationType::BIT_FLIP: {
                size_t offset = seed % out.size();
                out[offset] ^= (1 << (seed % 8));
                break;
            }

            case MutationType::NAN_INF_FLOATS: {
                // Fill payload section with NaN/Inf bit patterns (0x7F800000 / 0x7FC00000)
                uint32_t nan_val = 0x7FC00000;
                for (size_t i = sizeof(STVBinaryPacketHeader); i + 4 <= out.size(); i += 4) {
                    std::memcpy(&out[i], &nan_val, 4);
                }
                break;
            }
        }
        return out;
    }
};

} // namespace stv::security
