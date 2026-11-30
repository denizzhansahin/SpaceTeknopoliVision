// core_cpp/include/stv/core/allocator.hpp
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>
#include <mutex>
#include <limits>
#include "stv/core/status.hpp"

namespace stv::core {

class STVAllocator {
public:
    static constexpr size_t kDefaultAlignment = 64;
    static constexpr size_t kMaxSafeAllocation = 16ULL * 1024ULL * 1024ULL * 1024ULL; // 16 GB ceiling

    // 64-byte hizalama operatörü: A_64(b) = (b + 63) & (~63) ile overflow koruması
    static constexpr size_t align_up(size_t size, size_t alignment = kDefaultAlignment) noexcept {
        if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
            return 0; // Geçersiz veya non-power-of-2 hizalama
        }
        if (size > (std::numeric_limits<size_t>::max() - alignment + 1)) {
            return 0; // Integer overflow koruması
        }
        return (size + alignment - 1) & ~(alignment - 1);
    }

    // Göstericinin hizalı olup olmadığını denetler
    static inline bool is_aligned(const void* ptr, size_t alignment = kDefaultAlignment) noexcept {
        if (alignment == 0 || (alignment & (alignment - 1)) != 0) return false;
        return (reinterpret_cast<uintptr_t>(ptr) & (alignment - 1)) == 0;
    }

    // 4K Aliasing / Cache Set Associativity önleyici satır adımı hesabı
    static constexpr size_t compute_pitch(size_t width, size_t element_size) noexcept {
        size_t row_bytes = width * element_size;
        size_t aligned_row = align_up(row_bytes, kDefaultAlignment);
        if (aligned_row > 0 && (aligned_row % 4096 == 0)) {
            aligned_row += kDefaultAlignment; // 4096'nın katıysa 64 byte dolgu ekle
        }
        return aligned_row;
    }

    // 64-byte sınırında hizalı bellek ayırır
    static void* allocate_aligned(size_t size_bytes, size_t alignment = kDefaultAlignment) noexcept;

    // Hizalı belleği serbest bırakır
    static void free_aligned(void* ptr) noexcept;
};

// Döngüsel kareler ve kamera tamponları için O(1) Arena / Havuz Bellek Ayırıcısı
class STVArenaPool {
public:
    explicit STVArenaPool(size_t total_capacity_bytes, size_t alignment = STVAllocator::kDefaultAlignment);
    ~STVArenaPool();

    // Kopyalama engelle (RAII)
    STVArenaPool(const STVArenaPool&) = delete;
    STVArenaPool& operator=(const STVArenaPool&) = delete;

    // Taşıma desteği
    STVArenaPool(STVArenaPool&& other) noexcept;
    STVArenaPool& operator=(STVArenaPool&& other) noexcept;

    // Havuzdan bellek tahsis et (O(1))
    void* allocate(size_t size_bytes) noexcept;

    // Havuzun göstericisini başa sar (O(1))
    void reset() noexcept;

    // Belirli bir işarete (watermark) geri al
    void restore_offset(size_t mark) noexcept;

    size_t capacity() const noexcept { return capacity_; }
    size_t used_bytes() const noexcept { return offset_; }
    size_t peak_used_bytes() const noexcept { return peak_offset_; }
    size_t remaining_bytes() const noexcept { return capacity_ > offset_ ? capacity_ - offset_ : 0; }
    void* raw_buffer() const noexcept { return buffer_; }

private:
    void* buffer_ = nullptr;
    size_t capacity_ = 0;
    size_t offset_ = 0;
    size_t peak_offset_ = 0;
    size_t alignment_ = STVAllocator::kDefaultAlignment;
    std::mutex mutex_;
};

// RAII tabanlı Arena Rollback yöneticisi
class STVArenaScope {
public:
    explicit STVArenaScope(STVArenaPool& pool) noexcept
        : pool_(pool), mark_(pool.used_bytes()) {}

    ~STVArenaScope() {
        pool_.restore_offset(mark_);
    }

    STVArenaScope(const STVArenaScope&) = delete;
    STVArenaScope& operator=(const STVArenaScope&) = delete;

    size_t watermark() const noexcept { return mark_; }

private:
    STVArenaPool& pool_;
    size_t mark_;
};

} // namespace stv::core
