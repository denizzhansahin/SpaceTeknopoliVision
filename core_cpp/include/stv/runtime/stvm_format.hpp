// core_cpp/include/stv/runtime/stvm_format.hpp
#pragma once

#include <cstdint>
#include <array>
#include <vector>
#include <string>

namespace stv::runtime {

#pragma pack(push, 1)
struct STVMHeader {
    uint32_t magic_number   = 0x5354564D; // "STVM" in ASCII
    uint16_t version_major  = 1;
    uint16_t version_minor  = 0;

    uint32_t task_flag      = 3; // 1: Detection, 2: Segmentation, 3: Dual
    uint32_t precision_flag = 1; // 0: FP32, 1: FP16, 2: INT8
    uint32_t is_encrypted   = 0; // 0: Plain, 1: AES-256-GCM

    uint64_t metadata_offset = 128; // Start of JSON metadata block
    uint64_t metadata_size   = 0;

    uint64_t graph_offset    = 0;   // Start of topological graph block
    uint64_t graph_size      = 0;

    uint64_t weights_offset  = 0;   // Start of 64-byte aligned weight blob
    uint64_t weights_size    = 0;

    std::array<uint8_t, 12> gcm_iv  = {0}; // AES-256-GCM IV
    std::array<uint8_t, 16> gcm_tag = {0}; // AES-256-GCM Tag

    std::array<uint8_t, 32> reserved = {0}; // 64-byte alignment padding (total 128 bytes)
};
#pragma pack(pop)

static_assert(sizeof(STVMHeader) == 128, "STVMHeader size must be exactly 128 bytes (2 cache lines)!");

struct LayerNode {
    std::string name;
    std::string op_type; // e.g., "Conv2D", "RMSNorm", "LinearAttention", "DeformableAttn", "DualHeads"
    std::vector<int64_t> input_shapes;
    std::vector<int64_t> output_shapes;
    uint64_t weight_offset_in_blob = 0;
    uint64_t weight_size_bytes     = 0;
};

} // namespace stv::runtime
