#pragma once

#include <cstdint>
#include <cstddef>
#include <vector>
#include <string_view>
#include <numeric>
#include <limits>
#include "stv/core/tensor.hpp"
#include "stv/vision/contracts/status.hpp"

namespace stv::vision {

enum class DataType : uint8_t {
    Float32 = 0,
    Float64,
    Float16,
    BFloat16,
    UInt8,
    Int8,
    Int16,
    Int32,
    Int64,
    Bool
};

enum class DataLayout : uint8_t {
    NCHW = 0,
    NHWC,
    CHW,
    HWC,
    NC4HW4,
    CustomStrided
};

enum class DeviceType : uint8_t {
    CPU = 0,
    CUDA,
    Metal,
    Vulkan,
    DSP,
    NPU,
    Unknown
};

enum class MemoryKind : uint8_t {
    HostPageable = 0,
    PinnedShared,
    DeviceLocal,
    DLPackManaged
};

enum class Ownership : uint8_t {
    Owning = 0,
    Borrowed,
    Shared
};

[[nodiscard]] constexpr size_t element_size(DataType dt) noexcept {
    switch (dt) {
        case DataType::Float32: return 4;
        case DataType::Float64: return 8;
        case DataType::Float16:
        case DataType::BFloat16:
        case DataType::Int16:   return 2;
        case DataType::UInt8:
        case DataType::Int8:
        case DataType::Bool:    return 1;
        case DataType::Int32:   return 4;
        case DataType::Int64:   return 8;
        default:                return 1;
    }
}

[[nodiscard]] constexpr std::string_view datatype_name(DataType dt) noexcept {
    switch (dt) {
        case DataType::Float32:  return "Float32";
        case DataType::Float64:  return "Float64";
        case DataType::Float16:  return "Float16";
        case DataType::BFloat16: return "BFloat16";
        case DataType::UInt8:    return "UInt8";
        case DataType::Int8:     return "Int8";
        case DataType::Int16:    return "Int16";
        case DataType::Int32:    return "Int32";
        case DataType::Int64:    return "Int64";
        case DataType::Bool:     return "Bool";
        default:                 return "Unknown";
    }
}

[[nodiscard]] constexpr std::string_view layout_name(DataLayout l) noexcept {
    switch (l) {
        case DataLayout::NCHW:          return "NCHW";
        case DataLayout::NHWC:          return "NHWC";
        case DataLayout::CHW:           return "CHW";
        case DataLayout::HWC:           return "HWC";
        case DataLayout::NC4HW4:        return "NC4HW4";
        case DataLayout::CustomStrided: return "CustomStrided";
        default:                        return "Unknown";
    }
}

[[nodiscard]] constexpr std::string_view device_name(DeviceType d) noexcept {
    switch (d) {
        case DeviceType::CPU:     return "CPU";
        case DeviceType::CUDA:    return "CUDA";
        case DeviceType::Metal:   return "Metal";
        case DeviceType::Vulkan:  return "Vulkan";
        case DeviceType::DSP:     return "DSP";
        case DeviceType::NPU:     return "NPU";
        default:                  return "Unknown";
    }
}

[[nodiscard]] constexpr std::string_view memory_kind_name(MemoryKind m) noexcept {
    switch (m) {
        case MemoryKind::HostPageable: return "HostPageable";
        case MemoryKind::PinnedShared: return "PinnedShared";
        case MemoryKind::DeviceLocal:  return "DeviceLocal";
        case MemoryKind::DLPackManaged: return "DLPackManaged";
        default:                       return "Unknown";
    }
}

// Interop with stv::core::DataType
[[nodiscard]] constexpr DataType from_core_datatype(stv::core::DataType dt) noexcept {
    switch (dt) {
        case stv::core::DataType::kFloat32: return DataType::Float32;
        case stv::core::DataType::kFloat16: return DataType::Float16;
        case stv::core::DataType::kUInt8:   return DataType::UInt8;
        case stv::core::DataType::kInt32:   return DataType::Int32;
        case stv::core::DataType::kInt8:    return DataType::Int8;
        default:                            return DataType::Float32;
    }
}

[[nodiscard]] constexpr stv::core::DataType to_core_datatype(DataType dt) noexcept {
    switch (dt) {
        case DataType::Float32:  return stv::core::DataType::kFloat32;
        case DataType::Float16:
        case DataType::BFloat16: return stv::core::DataType::kFloat16;
        case DataType::UInt8:    return stv::core::DataType::kUInt8;
        case DataType::Int32:    return stv::core::DataType::kInt32;
        case DataType::Int8:     return stv::core::DataType::kInt8;
        default:                 return stv::core::DataType::kFloat32;
    }
}

// Interop with stv::core::MemoryLayout
[[nodiscard]] constexpr DataLayout from_core_layout(stv::core::MemoryLayout ml) noexcept {
    switch (ml) {
        case stv::core::MemoryLayout::kNCHW: return DataLayout::NCHW;
        case stv::core::MemoryLayout::kNHWC: return DataLayout::NHWC;
        case stv::core::MemoryLayout::kNC4HW4: return DataLayout::NC4HW4;
        default: return DataLayout::NCHW;
    }
}

[[nodiscard]] constexpr stv::core::MemoryLayout to_core_layout(DataLayout dl) noexcept {
    switch (dl) {
        case DataLayout::NCHW: return stv::core::MemoryLayout::kNCHW;
        case DataLayout::NHWC: return stv::core::MemoryLayout::kNHWC;
        case DataLayout::NC4HW4: return stv::core::MemoryLayout::kNC4HW4;
        default: return stv::core::MemoryLayout::kNCHW;
    }
}

struct QuantizationSpec {
    float scale{1.0f};
    int32_t zero_point{0};
    int32_t axis{-1}; // -1 for per-tensor, >= 0 for per-channel
    bool is_quantized{false};
};

/**
 * Complete multi-dimensional tensor contract.
 */
struct TensorSpec {
    std::vector<int64_t> shape;
    std::vector<int64_t> strides;
    DataType dtype{DataType::Float32};
    DataLayout layout{DataLayout::NCHW};
    DeviceType device{DeviceType::CPU};
    MemoryKind memory_kind{MemoryKind::HostPageable};
    Ownership ownership{Ownership::Owning};
    QuantizationSpec quantization;
    bool is_read_only{false};
    bool gradient_intent{false};

    [[nodiscard]] bool empty() const noexcept {
        return shape.empty();
    }

    [[nodiscard]] size_t rank() const noexcept {
        return shape.size();
    }

    [[nodiscard]] Status validate() const noexcept {
        if (shape.empty()) {
            return Status::InvalidArgument("TensorSpec shape cannot be empty");
        }
        for (size_t i = 0; i < shape.size(); ++i) {
            if (shape[i] <= 0) {
                return Status::InvalidArgument("TensorSpec shape dimensions must be strictly positive");
            }
        }
        if (!strides.empty() && strides.size() != shape.size()) {
            return Status::InvalidArgument("TensorSpec strides rank must match shape rank");
        }

        // Integer overflow safety for total bytes
        int64_t elements = 1;
        for (int64_t dim : shape) {
            if (elements > std::numeric_limits<int64_t>::max() / dim) {
                return Status::NumericFailure("TensorSpec shape elements overflow int64_t");
            }
            elements *= dim;
        }
        size_t elem_sz = element_size(dtype);
        if (static_cast<uint64_t>(elements) > std::numeric_limits<uint64_t>::max() / elem_sz) {
            return Status::NumericFailure("TensorSpec total bytes overflow uint64_t");
        }
        return Status::Ok();
    }

    [[nodiscard]] int64_t total_elements() const noexcept {
        if (shape.empty()) return 0;
        int64_t count = 1;
        for (int64_t dim : shape) {
            count *= dim;
        }
        return count;
    }

    [[nodiscard]] size_t total_bytes() const noexcept {
        return static_cast<size_t>(total_elements()) * element_size(dtype);
    }

    [[nodiscard]] bool is_contiguous() const noexcept {
        if (shape.empty()) return true;
        if (strides.empty()) return true;
        int64_t expected_stride = 1;
        for (int i = static_cast<int>(shape.size()) - 1; i >= 0; --i) {
            if (strides[static_cast<size_t>(i)] != expected_stride) {
                return false;
            }
            expected_stride *= shape[static_cast<size_t>(i)];
        }
        return true;
    }

    // Factory for dense standard C-order tensor
    static TensorSpec dense(
        const std::vector<int64_t>& shape_vec,
        DataType dt = DataType::Float32,
        DataLayout lay = DataLayout::NCHW,
        DeviceType dev = DeviceType::CPU
    ) {
        TensorSpec spec;
        spec.shape = shape_vec;
        spec.dtype = dt;
        spec.layout = lay;
        spec.device = dev;
        spec.memory_kind = (dev == DeviceType::CPU) ? MemoryKind::HostPageable : MemoryKind::DeviceLocal;
        spec.ownership = Ownership::Owning;

        // Compute C-contiguous strides
        if (!shape_vec.empty()) {
            spec.strides.resize(shape_vec.size());
            int64_t stride = 1;
            for (int i = static_cast<int>(shape_vec.size()) - 1; i >= 0; --i) {
                spec.strides[static_cast<size_t>(i)] = stride;
                stride *= shape_vec[static_cast<size_t>(i)];
            }
        }
        return spec;
    }

    // Interop with stv::core::STVTensor
    static TensorSpec from_core_tensor(const stv::core::STVTensor& t) {
        TensorSpec spec;
        const auto& c_shape = t.shape();
        spec.shape.assign(c_shape.begin(), c_shape.end());
        const auto& c_strides = t.strides();
        spec.strides.assign(c_strides.begin(), c_strides.end());
        spec.dtype = from_core_datatype(t.dtype());
        spec.layout = from_core_layout(t.layout());
        spec.device = DeviceType::CPU;
        spec.memory_kind = MemoryKind::HostPageable;
        spec.ownership = Ownership::Owning;
        return spec;
    }
};

} // namespace stv::vision
