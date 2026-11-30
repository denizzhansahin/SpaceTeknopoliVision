// core_cpp/src/core/tensor.cpp
#include "stv/core/tensor.hpp"
#include <cstring>
#include <stdexcept>
#include <algorithm>

namespace stv::core {

TensorStorage::TensorStorage(
    size_t size_bytes,
    bool own_memory,
    void* external_ptr,
    std::function<void(void*)> custom_deleter
) : size_bytes_(size_bytes),
    own_memory_(own_memory),
    custom_deleter_(std::move(custom_deleter)) {
    if (own_memory_) {
        data_ = STVAllocator::allocate_aligned(size_bytes_, 64);
    } else {
        data_ = external_ptr;
    }
}

TensorStorage::~TensorStorage() {
    if (custom_deleter_) {
        custom_deleter_(data_);
        data_ = nullptr;
    } else if (own_memory_ && data_) {
        STVAllocator::free_aligned(data_);
        data_ = nullptr;
    }
}

bool STVTensor::safe_compute_numel(const std::vector<int64_t>& shape, int64_t& out_numel) noexcept {
    if (shape.size() > static_cast<size_t>(kMaxTensorRank)) {
        return false;
    }
    if (shape.empty()) {
        out_numel = 1;
        return true;
    }
    int64_t n = 1;
    for (int64_t s : shape) {
        if (s < 0) return false;
        if (s == 0) {
            out_numel = 0;
            return true;
        }
        if (n > std::numeric_limits<int64_t>::max() / s) {
            return false;
        }
        n *= s;
    }
    out_numel = n;
    return true;
}

std::vector<int64_t> STVTensor::compute_default_strides(const std::vector<int64_t>& shape) {
    if (shape.empty()) return {};
    std::vector<int64_t> strides(shape.size());
    int64_t running_stride = 1;
    for (int64_t i = static_cast<int64_t>(shape.size()) - 1; i >= 0; --i) {
        strides[i] = running_stride;
        running_stride *= (shape[i] > 0 ? shape[i] : 1);
    }
    return strides;
}

STVTensor::STVTensor(
    const std::vector<int64_t>& shape,
    DataType dtype,
    MemoryLayout layout
) : shape_(shape),
    dtype_(dtype),
    layout_(layout) {
    
    if (!safe_compute_numel(shape_, numel_)) {
        shape_.clear();
        numel_ = 0;
        strides_.clear();
        storage_ = nullptr;
        return;
    }

    strides_ = compute_default_strides(shape_);
    size_t bytes = total_bytes();
    if (bytes > 0 && bytes <= STVAllocator::kMaxSafeAllocation) {
        storage_ = std::make_shared<TensorStorage>(bytes, /*own_memory=*/true);
        if (storage_->data() == nullptr) {
            storage_ = nullptr;
            numel_ = 0;
            shape_.clear();
            strides_.clear();
        }
    } else {
        storage_ = nullptr;
        if (bytes > STVAllocator::kMaxSafeAllocation) {
            numel_ = 0;
            shape_.clear();
            strides_.clear();
        }
    }
}

STVTensor STVTensor::from_blob(
    void* data,
    const std::vector<int64_t>& shape,
    DataType dtype,
    MemoryLayout layout,
    const std::vector<int64_t>& strides,
    std::function<void(void*)> custom_deleter
) {
    STVTensor t;
    if (!safe_compute_numel(shape, t.numel_)) {
        return STVTensor();
    }
    t.shape_ = shape;
    t.dtype_ = dtype;
    t.layout_ = layout;

    if (strides.empty()) {
        t.strides_ = compute_default_strides(shape);
    } else {
        t.strides_ = strides;
    }

    size_t bytes = t.total_bytes();
    if (bytes > 0 && data != nullptr) {
        t.storage_ = std::make_shared<TensorStorage>(bytes, /*own_memory=*/false, data, std::move(custom_deleter));
    }
    return t;
}

STVTensor STVTensor::from_arena(
    STVArenaPool& pool,
    const std::vector<int64_t>& shape,
    DataType dtype,
    MemoryLayout layout
) {
    int64_t total_elements = 0;
    if (!safe_compute_numel(shape, total_elements)) {
        return STVTensor();
    }
    if (total_elements == 0) {
        return STVTensor(shape, dtype, layout);
    }

    size_t req_bytes = static_cast<size_t>(total_elements) * data_type_size(dtype);
    void* arena_mem = pool.allocate(req_bytes);
    if (!arena_mem) {
        return STVTensor(); // Kapasite aşıldı
    }

    return from_blob(arena_mem, shape, dtype, layout);
}

int64_t STVTensor::size(int64_t d) const {
    if (shape_.empty()) return 0;
    if (d < 0) d += static_cast<int64_t>(shape_.size());
    if (d < 0 || d >= static_cast<int64_t>(shape_.size())) {
        return 0;
    }
    return shape_[d];
}

int64_t STVTensor::stride(int64_t d) const {
    if (strides_.empty()) return 0;
    if (d < 0) d += static_cast<int64_t>(strides_.size());
    if (d < 0 || d >= static_cast<int64_t>(strides_.size())) {
        return 0;
    }
    return strides_[d];
}

void* STVTensor::raw_data() noexcept {
    if (!storage_ || !storage_->data()) return nullptr;
    return static_cast<uint8_t*>(storage_->data()) + byte_offset_;
}

const void* STVTensor::raw_data() const noexcept {
    if (!storage_ || !storage_->data()) return nullptr;
    return static_cast<const uint8_t*>(storage_->data()) + byte_offset_;
}

bool STVTensor::is_contiguous() const noexcept {
    if (empty()) return true;
    auto expected = compute_default_strides(shape_);
    return strides_ == expected;
}

STVTensor STVTensor::clone() const {
    if (empty()) {
        return STVTensor(shape_, dtype_, layout_);
    }
    STVTensor copy(shape_, dtype_, layout_);
    if (raw_data() && copy.raw_data()) {
        std::memcpy(copy.raw_data(), raw_data(), total_bytes());
    }
    return copy;
}

STVTensor STVTensor::view(const std::vector<int64_t>& new_shape) const {
    if (!is_contiguous()) {
        return STVTensor(); // View requires contiguous memory layout
    }
    int64_t new_numel = 0;
    if (!safe_compute_numel(new_shape, new_numel)) {
        return STVTensor();
    }
    if (new_numel != numel_) {
        return STVTensor(); // Eleman sayısı eşleşmiyor
    }

    STVTensor v;
    v.shape_ = new_shape;
    v.strides_ = compute_default_strides(new_shape);
    v.numel_ = new_numel;
    v.dtype_ = dtype_;
    v.layout_ = layout_;
    v.byte_offset_ = byte_offset_;
    v.storage_ = storage_; // Paylaşımlı bellek (Zero-Copy View)
    return v;
}

STVTensor STVTensor::contiguous() const {
    if (is_contiguous()) {
        return *this;
    }
    return clone();
}

STVTensor STVTensor::reshape(const std::vector<int64_t>& new_shape) const {
    if (is_contiguous()) {
        return view(new_shape);
    }
    return clone().view(new_shape);
}

void STVTensor::zero_() noexcept {
    if (raw_data() && numel_ > 0) {
        std::memset(raw_data(), 0, total_bytes());
    }
}

void STVTensor::fill_(float value) noexcept {
    if (!raw_data() || numel_ <= 0) return;

    if (dtype_ == DataType::kFloat32) {
        float* ptr = data<float>();
        std::fill_n(ptr, numel_, value);
    } else if (dtype_ == DataType::kUInt8) {
        uint8_t* ptr = data<uint8_t>();
        std::fill_n(ptr, numel_, static_cast<uint8_t>(value));
    } else if (dtype_ == DataType::kInt32) {
        int32_t* ptr = data<int32_t>();
        std::fill_n(ptr, numel_, static_cast<int32_t>(value));
    }
}

} // namespace stv::core
