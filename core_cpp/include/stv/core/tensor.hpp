// core_cpp/include/stv/core/tensor.hpp
#pragma once

#include <vector>
#include <string>
#include <memory>
#include <cstdint>
#include <cstddef>
#include <numeric>
#include <functional>
#include "stv/core/allocator.hpp"
#include "stv/core/status.hpp"

namespace stv::core {

enum class DataType {
    kFloat32 = 0,
    kFloat16,
    kUInt8,
    kInt32,
    kInt8
};

enum class MemoryLayout {
    kNCHW = 0,
    kNHWC,
    kNC4HW4,
    kNCHW16c
};

inline size_t data_type_size(DataType dtype) noexcept {
    switch (dtype) {
        case DataType::kFloat32: return 4;
        case DataType::kFloat16: return 2;
        case DataType::kUInt8:   return 1;
        case DataType::kInt32:   return 4;
        case DataType::kInt8:    return 1;
        default:                 return 1;
    }
}

inline std::string data_type_to_string(DataType dtype) {
    switch (dtype) {
        case DataType::kFloat32: return "Float32";
        case DataType::kFloat16: return "Float16";
        case DataType::kUInt8:   return "UInt8";
        case DataType::kInt32:   return "Int32";
        case DataType::kInt8:    return "Int8";
        default:                 return "Unknown";
    }
}

// 64-Byte Hizalı Paylaşımlı Bellek Bloğu
class TensorStorage {
public:
    TensorStorage(
        size_t size_bytes,
        bool own_memory = true,
        void* external_ptr = nullptr,
        std::function<void(void*)> custom_deleter = nullptr
    );
    ~TensorStorage();

    // Kopyalama engelle, referans sayımı ile paylaşılır
    TensorStorage(const TensorStorage&) = delete;
    TensorStorage& operator=(const TensorStorage&) = delete;

    void* data() noexcept { return data_; }
    const void* data() const noexcept { return data_; }
    size_t size_bytes() const noexcept { return size_bytes_; }
    bool owns_memory() const noexcept { return own_memory_; }

private:
    void* data_ = nullptr;
    size_t size_bytes_ = 0;
    bool own_memory_ = true;
    std::function<void(void*)> custom_deleter_ = nullptr;
};

class STVTensor {
public:
    STVTensor() = default;

    // Şekil, veri tipi ve yerleşim ile yeni 64-byte hizalı tensör oluşturur
    STVTensor(
        const std::vector<int64_t>& shape,
        DataType dtype = DataType::kFloat32,
        MemoryLayout layout = MemoryLayout::kNCHW
    );

    // Dışarıdan bellek sarmalama (Zero-Copy Blob)
    static STVTensor from_blob(
        void* data,
        const std::vector<int64_t>& shape,
        DataType dtype = DataType::kFloat32,
        MemoryLayout layout = MemoryLayout::kNCHW,
        const std::vector<int64_t>& strides = {},
        std::function<void(void*)> custom_deleter = nullptr
    );

    // Arena havuzundan tensör oluşturma
    static STVTensor from_arena(
        STVArenaPool& pool,
        const std::vector<int64_t>& shape,
        DataType dtype = DataType::kFloat32,
        MemoryLayout layout = MemoryLayout::kNCHW
    );

    static constexpr int64_t kMaxTensorRank = 8;

    // Boyut ve Şekil Metrikleri
    const std::vector<int64_t>& shape() const noexcept { return shape_; }
    const std::vector<int64_t>& strides() const noexcept { return strides_; }
    int64_t dim() const noexcept { return static_cast<int64_t>(shape_.size()); }
    int64_t size(int64_t d) const;
    int64_t stride(int64_t d) const;
    int64_t numel() const noexcept { return numel_; }
    size_t total_bytes() const noexcept { return static_cast<size_t>(numel_) * data_type_size(dtype_); }
    bool empty() const noexcept { return numel_ == 0 || !storage_ || raw_data() == nullptr; }

    DataType dtype() const noexcept { return dtype_; }
    MemoryLayout layout() const noexcept { return layout_; }
    size_t itemsize() const noexcept { return data_type_size(dtype_); }

    // Bellek Erişimi
    void* raw_data() noexcept;
    const void* raw_data() const noexcept;

    template <typename T>
    T* data() noexcept {
        return static_cast<T*>(raw_data());
    }

    template <typename T>
    const T* data() const noexcept {
        return static_cast<const T*>(raw_data());
    }

    // Sınır kontrollü eleman erişimi
    template <typename T>
    T* at_checked(const std::vector<int64_t>& indices) noexcept {
        if (indices.size() != shape_.size() || empty()) return nullptr;
        int64_t offset = 0;
        for (size_t i = 0; i < indices.size(); ++i) {
            if (indices[i] < 0 || indices[i] >= shape_[i]) return nullptr;
            offset += indices[i] * strides_[i];
        }
        T* base = data<T>();
        if (!base) return nullptr;
        return base + offset;
    }

    // Tensör İşlemleri
    bool is_contiguous() const noexcept;
    STVTensor clone() const;
    STVTensor view(const std::vector<int64_t>& new_shape) const;
    STVTensor contiguous() const;
    STVTensor reshape(const std::vector<int64_t>& new_shape) const;
    void zero_() noexcept;
    void fill_(float value) noexcept;

    // Şekil ve eleman sayısı tamsayı taşma kontrolü
    static bool safe_compute_numel(const std::vector<int64_t>& shape, int64_t& out_numel) noexcept;

private:
    std::vector<int64_t> shape_;
    std::vector<int64_t> strides_;
    int64_t numel_ = 0;
    int64_t byte_offset_ = 0;
    DataType dtype_ = DataType::kFloat32;
    MemoryLayout layout_ = MemoryLayout::kNCHW;

    std::shared_ptr<TensorStorage> storage_;

    static std::vector<int64_t> compute_default_strides(const std::vector<int64_t>& shape);
};

} // namespace stv::core
