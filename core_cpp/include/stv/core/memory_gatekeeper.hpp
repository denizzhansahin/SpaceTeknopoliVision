// core_cpp/include/stv/core/memory_gatekeeper.hpp
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <mutex>
#include "stv/core/status.hpp"

namespace stv::core {

/**
 * @brief Hardware & Kernel-Level Memory Gatekeeper.
 * Tracks true real-time live physical RSS (Resident Set Size), historical high-water mark peak RSS,
 * and enforces strict hard ceilings (memory budgets) by proactively purging Darwin/Linux allocators.
 */
class MemoryGatekeeper {
public:
    static MemoryGatekeeper& instance() noexcept;

    // Mutlak süreç bellek tavanı belirle (Bayt cinsinden, örn: 2.10 * 1024^3)
    void set_budget_bytes(size_t budget_bytes) noexcept;
    size_t get_budget_bytes() const noexcept { return budget_bytes_; }

    // Gerçek zamanlı canlı fiziksel RSS oku (Bayt)
    size_t get_live_rss_bytes() const noexcept;

    // Gerçek zamanlı fiziksel ayak izi oku (macOS task_vm_info.phys_footprint) (Bayt)
    size_t get_phys_footprint_bytes() const noexcept;

    // Süreç başlangıcından bu yana görülen en yüksek tepe RSS oku (Bayt)
    size_t get_peak_rss_bytes() const noexcept;

    // Megabayt cinsinden metrikler
    double get_live_rss_mb() const noexcept {
        return static_cast<double>(get_live_rss_bytes()) / (1024.0 * 1024.0);
    }
    double get_phys_footprint_mb() const noexcept {
        return static_cast<double>(get_phys_footprint_bytes()) / (1024.0 * 1024.0);
    }
    double get_peak_rss_mb() const noexcept {
        return static_cast<double>(get_peak_rss_bytes()) / (1024.0 * 1024.0);
    }

    // Bütçe sınırını kontrol et; yaklaşılıyorsa işletim sistemi bellek tahliyesini tetikle
    bool enforce_budget() noexcept;

    // İşletim sistemi ve C arena tamponlarını derhal tahliye et
    void purge_system() noexcept;

private:
    MemoryGatekeeper() = default;
    ~MemoryGatekeeper() = default;
    MemoryGatekeeper(const MemoryGatekeeper&) = delete;
    MemoryGatekeeper& operator=(const MemoryGatekeeper&) = delete;

    size_t budget_bytes_ = 0; // 0 = Sınırsız
    mutable std::mutex mutex_;
};

} // namespace stv::core

// C-ABI Dışa Aktarımları (Python ctypes ve köprü çağrıları için)
extern "C" {
    double stv_memory_get_live_rss_mb();
    double stv_memory_get_phys_footprint_mb();
    double stv_memory_get_peak_rss_mb();
    void stv_memory_set_budget_mb(double mb);
    int stv_memory_enforce_budget();
    void stv_memory_purge();
}
