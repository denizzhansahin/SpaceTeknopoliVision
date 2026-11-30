// core_cpp/src/core/allocator.cpp
#include "stv/core/allocator.hpp"
#include <cstdlib>
#include <new>

#if defined(_WIN32)
#include <malloc.h>
#endif

namespace stv::core {

void* STVAllocator::allocate_aligned(size_t size_bytes, size_t alignment) noexcept {
    if (size_bytes == 0 || size_bytes > kMaxSafeAllocation) return nullptr;

    // Boyutu hizalamanın katına yuvarla (overflow korumalı)
    size_t aligned_size = align_up(size_bytes, alignment);
    if (aligned_size == 0) return nullptr;

#if defined(_WIN32)
    return _aligned_malloc(aligned_size, alignment);
#else
    void* ptr = nullptr;
    if (posix_memalign(&ptr, alignment, aligned_size) != 0) {
        return nullptr;
    }
    return ptr;
#endif
}

void STVAllocator::free_aligned(void* ptr) noexcept {
    if (!ptr) return;

#if defined(_WIN32)
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

STVArenaPool::STVArenaPool(size_t total_capacity_bytes, size_t alignment)
    : capacity_(STVAllocator::align_up(total_capacity_bytes, alignment)),
      offset_(0),
      peak_offset_(0),
      alignment_(alignment) {
    if (capacity_ > 0) {
        buffer_ = STVAllocator::allocate_aligned(capacity_, alignment_);
    }
}

STVArenaPool::~STVArenaPool() {
    if (buffer_) {
        STVAllocator::free_aligned(buffer_);
        buffer_ = nullptr;
    }
}

STVArenaPool::STVArenaPool(STVArenaPool&& other) noexcept {
    std::lock_guard<std::mutex> lock(other.mutex_);
    buffer_ = other.buffer_;
    capacity_ = other.capacity_;
    offset_ = other.offset_;
    peak_offset_ = other.peak_offset_;
    alignment_ = other.alignment_;

    other.buffer_ = nullptr;
    other.capacity_ = 0;
    other.offset_ = 0;
    other.peak_offset_ = 0;
}

STVArenaPool& STVArenaPool::operator=(STVArenaPool&& other) noexcept {
    if (this != &other) {
        std::scoped_lock lock(mutex_, other.mutex_);
        if (buffer_) {
            STVAllocator::free_aligned(buffer_);
        }
        buffer_ = other.buffer_;
        capacity_ = other.capacity_;
        offset_ = other.offset_;
        peak_offset_ = other.peak_offset_;
        alignment_ = other.alignment_;

        other.buffer_ = nullptr;
        other.capacity_ = 0;
        other.offset_ = 0;
        other.peak_offset_ = 0;
    }
    return *this;
}

void* STVArenaPool::allocate(size_t size_bytes) noexcept {
    if (size_bytes == 0 || !buffer_) return nullptr;

    std::lock_guard<std::mutex> lock(mutex_);
    size_t aligned_size = STVAllocator::align_up(size_bytes, alignment_);
    if (aligned_size == 0) return nullptr;

    if (offset_ > capacity_ || aligned_size > (capacity_ - offset_)) {
        return nullptr; // Havuz kapasitesi aşıldı
    }

    uint8_t* ptr = static_cast<uint8_t*>(buffer_) + offset_;
    offset_ += aligned_size;
    if (offset_ > peak_offset_) {
        peak_offset_ = offset_;
    }
    return ptr;
}

void STVArenaPool::reset() noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    offset_ = 0;
}

void STVArenaPool::restore_offset(size_t mark) noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    if (mark <= capacity_) {
        offset_ = mark;
    }
}

} // namespace stv::core
